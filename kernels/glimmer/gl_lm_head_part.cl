/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Full-Vocab NVFP4 LM Head + Softcap + Gumbel Part 1.
 *
 * Evaluates all `V = 202,048` rows of raw ModelOpt NVFP4 `lm_head` (`[202048, 6656]`) against the
 * final hidden row `x_f32[row_idx]`, applies Muse-Glimmer `output_multiplier = 0.19611614` +
 * `20.0 * tanh(x / 20.0)` softcap + optional Gumbel-Max sampling (`inv_temp > 0`), and emits one
 * `(best_val, best_id)` pair per workgroup for `gl_lm_head_reduce.cl`.
 *
 * Launch grid: groups_x = grid_x (e.g. 512), groups_y = 1, groups_z = 1, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 10 x u64):
 *   desc[0]: part_vals_ptr (float [grid_x])
 *   desc[1]: part_ids_ptr  (uint [grid_x])
 *   desc[2]: x_f32_ptr     (float [H], already pointed to target row)
 *   desc[3]: w_data_ptr    (uchar [V, H/2])
 *   desc[4]: w_scales_ptr  (uchar [V, H/16])
 *   desc[5]: (ulong)vocab_size | ((ulong)hidden_size << 32)
 *   desc[6]: (ulong)grid_x | ((ulong)as_uint(w_s2) << 32)
 *   desc[7]: (ulong)as_uint(out_mult) | ((ulong)as_uint(softcap) << 32)
 *   desc[8]: (ulong)as_uint(inv_temp)
 *   desc[9]: rng_seed (u64)
 */

static inline float e2m1_to_f32(uint nib) {
    uint mag = nib & 7u;
    uint bits = (mag >= 2u)
        ? ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22))
        : ((mag == 1u) ? 0x3F000000u : 0u);
    return as_float(bits | ((nib & 8u) << 28));
}

static inline float ue4m3_to_f32(uint b) {
    uint mag = b & 0x7Fu;
    if (mag == 0u || mag == 0x7Fu) return 0.0f;
    if (mag < 8u) return (float)mag * (1.0f / 512.0f);
    return as_float((((mag >> 3) + 120u) << 23) | ((mag & 7u) << 20));
}

static inline float dot_e2m1_u32_f4x2(uint packed, float4 x0, float4 x1) {
    float s = e2m1_to_f32(packed & 0xFu) * x0.s0;
    s = fma(e2m1_to_f32((packed >>  4) & 0xFu), x0.s1, s);
    s = fma(e2m1_to_f32((packed >>  8) & 0xFu), x0.s2, s);
    s = fma(e2m1_to_f32((packed >> 12) & 0xFu), x0.s3, s);
    s = fma(e2m1_to_f32((packed >> 16) & 0xFu), x1.s0, s);
    s = fma(e2m1_to_f32((packed >> 20) & 0xFu), x1.s1, s);
    s = fma(e2m1_to_f32((packed >> 24) & 0xFu), x1.s2, s);
    s = fma(e2m1_to_f32((packed >> 28) & 0xFu), x1.s3, s);
    return s;
}

static inline float gumbel_noise(ulong seed, uint idx) {
    ulong z = seed + (ulong)idx * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= (z >> 31);
    float u = fmax((float)(z >> 40) * (1.0f / 16777216.0f), 1.0e-7f);
    u = fmin(u, 1.0f - 1.0e-7f);
    return -log(-log(u));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_lm_head_part(
    __global const ulong * restrict desc
) {
    __global float *part_vals      = (__global float *)desc[0];
    __global uint *part_ids        = (__global uint *)desc[1];
    __global const float *xr       = (__global const float *)desc[2];
    __global const uint *w_data    = (__global const uint *)desc[3];
    __global const uchar *w_scales = (__global const uchar *)desc[4];
    uint vocab_size                = (uint)(desc[5] & 0xFFFFFFFFul);
    uint hidden_size               = (uint)(desc[5] >> 32);
    uint grid_x                    = (uint)(desc[6] & 0xFFFFFFFFul);
    float w_s2                     = as_float((uint)(desc[6] >> 32));
    float out_mult                 = as_float((uint)(desc[7] & 0xFFFFFFFFul));
    float softcap                  = as_float((uint)(desc[7] >> 32));
    float inv_temp                 = as_float((uint)(desc[8] & 0xFFFFFFFFul));
    ulong seed                     = desc[9];

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15

    uint n_blk16     = hidden_size >> 4;
    uint u32_stride  = hidden_size >> 3;
    uint row_stride  = grid_x * 8u;

    float best_v = -1.0e30f;
    uint best_id = 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint row = wg * 8u + sg; row < vocab_size; row += row_stride) {
        __global const uint *wr  = w_data + (ulong)row * (ulong)u32_stride;
        __global const uchar *sr = w_scales + (ulong)row * (ulong)n_blk16;
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint blk = lane; blk < n_blk16; blk += 16u) {
            uint2 w2 = vload2(blk, wr);
            float sc = ue4m3_to_f32((uint)sr[blk]);
            uint k4 = blk << 2;
            float4 x0 = vload4(k4 + 0u, xr);
            float4 x1 = vload4(k4 + 1u, xr);
            float4 x2 = vload4(k4 + 2u, xr);
            float4 x3 = vload4(k4 + 3u, xr);
            float bsum = dot_e2m1_u32_f4x2(w2.s0, x0, x1) + dot_e2m1_u32_f4x2(w2.s1, x2, x3);
            acc = fma(bsum, sc, acc);
        }
        float raw = sub_group_reduce_add(acc) * w_s2;
        if (lane == 0u) {
            float val = raw * out_mult;
            if (softcap > 0.0f) {
                val = softcap * tanh(val / softcap);
            }
            if (inv_temp > 0.0f) {
                val = val * inv_temp + gumbel_noise(seed, row);
            }
            if (val > best_v) {
                best_v = val;
                best_id = row;
            }
        }
    }

    __local float s_v[8];
    __local uint s_i[8];
    if (lane == 0u) {
        s_v[sg] = best_v;
        s_i[sg] = best_id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u && lane == 0u) {
        float bv = s_v[0];
        uint bi  = s_i[0];
        #pragma unroll
        for (uint k = 1u; k < 8u; ++k) {
            if (s_v[k] > bv) {
                bv = s_v[k];
                bi = s_i[k];
            }
        }
        part_vals[wg] = bv;
        part_ids[wg]  = bi;
    }
}
