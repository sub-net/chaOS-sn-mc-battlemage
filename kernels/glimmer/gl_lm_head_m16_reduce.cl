/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 16-Lane Parallel Batched LM Head Reduce & Exact Top-64 Sampler.
 *
 * Modes (`desc[4] >> 32`):
 *   - mode 0: fast greedy argmax over `part_vals[B, grid_x]`
 *   - mode 1: DFlash-2 top-16 sorted descending over `part_vals[B, grid_x, 16]`
 *   - mode 2: exact global top-64 merge + scale/softcap + optional presence/frequency penalties
 *             + top_k + softmax(1/T) + min_p + top_p + deterministic Gumbel-max over surviving
 *             candidates (`base_seed ^ ((base_pos + s) * 0x517CC1B727220A95ul)` -> bit-exact DFlash-2!)
 *
 * Launch grid: groups_x = B (1..16), groups_y = 1, groups_z = 1, local = (16, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 5 or 12 x u64):
 *   desc[0]: out_vals_ptr      (mode 0/2: float [B] or 0; mode 1: float [B, 16] sorted descending)
 *   desc[1]: out_ids_ptr       (mode 0/2: uint  [B];      mode 1: uint  [B, 16] sorted descending)
 *   desc[2]: part_vals_ptr     (mode 0: float [B, grid_x]; mode 1/2: float [B, grid_x, 16])
 *   desc[3]: part_ids_ptr      (mode 0: uint  [B, grid_x]; mode 1/2: uint  [B, grid_x, 16])
 *   desc[4]: (ulong)grid_x | ((ulong)mode << 32)
 *   --- mode 2 only ---
 *   desc[5]: (ulong)as_uint(out_mult)     | ((ulong)as_uint(softcap) << 32)
 *   desc[6]: (ulong)as_uint(inv_temp)     | ((ulong)top_k << 32)
 *   desc[7]: (ulong)as_uint(top_p)        | ((ulong)as_uint(min_p) << 32)
 *   desc[8]: (ulong)as_uint(presence_pen) | ((ulong)as_uint(freq_pen) << 32)
 *   desc[9]: token_counts_ptr (__global const uchar *, 0 when both penalties == 0)
 *   desc[10]: base_seed
 *   desc[11]: base_pos
 */

static inline float gumbel_noise_r(ulong seed, uint idx) {
    ulong z = seed + (ulong)idx * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= (z >> 31);
    float u = fmax((float)(z >> 40) * (1.0f / 16777216.0f), 1.0e-7f);
    u = fmin(u, 1.0f - 1.0e-7f);
    return -log(-log(u));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gl_lm_head_m16_reduce(
    __global const ulong * restrict desc
) {
    __global float *out_vals        = (__global float *)desc[0];
    __global uint *out_ids          = (__global uint *)desc[1];
    __global const float *part_vals = (__global const float *)desc[2];
    __global const uint *part_ids   = (__global const uint *)desc[3];
    uint grid_x                     = (uint)(desc[4] & 0xFFFFFFFFul);
    uint mode_raw                   = (uint)(desc[4] >> 32);
    uint has_tree_depth             = (mode_raw >> 31) & 1u;
    uint mode                       = mode_raw & 0x7FFFFFFFu;

    uint s    = get_group_id(0);
    uint lane = get_sub_group_local_id();

    if (mode == 0u) {
        __global const float *pv = part_vals + (ulong)s * (ulong)grid_x;
        __global const uint  *pi = part_ids  + (ulong)s * (ulong)grid_x;
        float bv = -1.0e30f;
        uint  bi = 0u;
        __attribute__((opencl_unroll_hint(1)))
        for (uint i = lane; i < grid_x; i += 16u) {
            float v = pv[i];
            if (v > bv) {
                bv = v;
                bi = pi[i];
            }
        }
        float mx = sub_group_reduce_max(bv);
        uint  id = sub_group_reduce_min((bv == mx) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) {
            out_ids[s] = id;
            if (out_vals != 0) out_vals[s] = mx;
        }
        return;
    }

    if (mode == 1u) {
        // 16-lane parallel merge of `grid_x x 16` unsorted candidates -> global descending-sorted top-16!
        __global const float *pv = part_vals + (ulong)s * (ulong)grid_x * 16ul;
        __global const uint  *pi = part_ids  + (ulong)s * (ulong)grid_x * 16ul;
        float tv     = -1.0e30f;
        uint  ti     = 0u;
        float thresh = -1.0e30f;

        __attribute__((opencl_unroll_hint(1)))
        for (uint g = 0u; g < grid_x; ++g) {
            ulong idx = (ulong)g * 16ul + (ulong)lane;
            float v   = pv[idx];
            uint  id  = pi[idx];
            while (sub_group_any(v > thresh)) {
                float mx    = sub_group_reduce_max(v);
                uint  wlane = sub_group_reduce_min((v == mx) ? lane : 16u);
                uint  mid   = sub_group_broadcast(id, wlane);
                uint  ins   = sub_group_reduce_min((mx > tv) ? lane : 16u);
                float sh_v  = intel_sub_group_shuffle_up(tv, tv, 1);
                uint  sh_i  = intel_sub_group_shuffle_up(ti, ti, 1);
                if (lane > ins) {
                    tv = sh_v;
                    ti = sh_i;
                } else if (lane == ins) {
                    tv = mx;
                    ti = mid;
                }
                thresh = sub_group_broadcast(tv, 15u);
                if (lane == wlane) v = -1.0e30f;
            }
        }
        out_vals[(ulong)s * 16ul + (ulong)lane] = tv;
        out_ids[(ulong)s * 16ul + (ulong)lane]  = ti;
        return;
    }

    // mode == 2: exact global top-64 merge + scale/softcap + penalties + top_k/min_p/top_p + Gumbel-max!
    float out_mult     = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    float softcap      = as_float((uint)(desc[5] >> 32));
    float inv_temp     = as_float((uint)(desc[6] & 0xFFFFFFFFul));
    uint  top_k        = (uint)(desc[6] >> 32);
    float top_p        = as_float((uint)(desc[7] & 0xFFFFFFFFul));
    float min_p        = as_float((uint)(desc[7] >> 32));
    float presence_pen = as_float((uint)(desc[8] & 0xFFFFFFFFul));
    float freq_pen     = as_float((uint)(desc[8] >> 32));
    __global const uchar *tok_counts = (__global const uchar *)desc[9];
    ulong base_seed    = desc[10];
    ulong base_pos     = desc[11];

    uint k_eff = (top_k > 0u && top_k < 64u) ? top_k : 64u;
    bool use_pen = (tok_counts != 0) && (presence_pen != 0.0f || freq_pen != 0.0f);

    __local float s_v[64];
    __local uint  s_i[64];
    __local float s_p[64];
    s_v[lane]       = -1.0e30f;
    s_v[lane + 16u] = -1.0e30f;
    s_v[lane + 32u] = -1.0e30f;
    s_v[lane + 48u] = -1.0e30f;
    s_i[lane]       = 0u;
    s_i[lane + 16u] = 0u;
    s_i[lane + 32u] = 0u;
    s_i[lane + 48u] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float *pv = part_vals + (ulong)s * (ulong)grid_x * 16ul;
    __global const uint  *pi = part_ids  + (ulong)s * (ulong)grid_x * 16ul;
    float thresh = -1.0e30f;

    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < grid_x; ++g) {
        ulong idx = (ulong)g * 16ul + (ulong)lane;
        float v   = pv[idx];
        uint  id  = pi[idx];
        if (use_pen && v > -1.0e29f) {
            v *= out_mult;
            if (softcap > 0.0f) v = softcap * tanh(v / softcap);
            uint c = (uint)tok_counts[id];
            if (c > 0u) {
                v -= presence_pen + freq_pen * (float)c;
            }
        }
        while (sub_group_any(v > thresh)) {
            float mx    = sub_group_reduce_max(v);
            uint  wlane = sub_group_reduce_min((v == mx) ? lane : 16u);
            uint  mid   = sub_group_broadcast(id, wlane);
            if (lane == 0u) {
                uint pos = k_eff - 1u;
                while (pos > 0u && mx > s_v[pos - 1u]) {
                    s_v[pos] = s_v[pos - 1u];
                    s_i[pos] = s_i[pos - 1u];
                    --pos;
                }
                s_v[pos] = mx;
                s_i[pos] = mid;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            thresh = s_v[k_eff - 1u];
            if (lane == wlane) v = -1.0e30f;
        }
    }

    if (lane == 0u) {
        if (!use_pen) {
            for (uint i = 0u; i < k_eff; ++i) {
                float v = s_v[i];
                if (v > -1.0e29f) {
                    v *= out_mult;
                    if (softcap > 0.0f) v = softcap * tanh(v / softcap);
                    s_v[i] = v;
                }
            }
        }

        if (inv_temp <= 0.0f || k_eff == 1u) {
            out_ids[s] = s_i[0];
            if (out_vals != 0) out_vals[s] = s_v[0];
            return;
        }

        float max_l = s_v[0];
        float z_sum = 0.0f;
        for (uint i = 0u; i < k_eff; ++i) {
            float v = s_v[i];
            float p = (v > -1.0e29f) ? exp((v - max_l) * inv_temp) : 0.0f;
            s_p[i] = p;
            z_sum += p;
        }
        float inv_z = (z_sum > 0.0f) ? (1.0f / z_sum) : 1.0f;
        float p0 = s_p[0] * inv_z;
        float min_thresh = (min_p > 0.0f) ? (min_p * p0) : 0.0f;
        float top_p_eff  = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;

        ulong pos_off = (has_tree_depth != 0u) ? (ulong)((__global const uint *)desc[12])[s] : (ulong)s;
        ulong rseed = base_seed ^ ((base_pos + pos_off) * 0x517CC1B727220A95ul);
        float best_g = -1.0e30f;
        uint  best_i = s_i[0];
        float best_l = s_v[0];
        float cum_p  = 0.0f;

        for (uint i = 0u; i < k_eff; ++i) {
            if (s_v[i] <= -1.0e29f) break;
            float pi_norm = s_p[i] * inv_z;
            if (i > 0u) {
                if (pi_norm < min_thresh) break;
                if (cum_p >= top_p_eff) break;
            }
            cum_p += pi_norm;
            float g = s_v[i] * inv_temp + gumbel_noise_r(rseed, s_i[i]);
            if (g > best_g) {
                best_g = g;
                best_i = s_i[i];
                best_l = s_v[i];
            }
        }

        out_ids[s] = best_i;
        if (out_vals != 0) out_vals[s] = best_l;
    }
}
