/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 CandidateSelector Lattice Walk.
 *
 * Walks the `15 x 16 x 16` bilinear score lattice with exact Zero-Entropy coupled Gumbel-Max noise
 * (`base_seed ^ ((base_pos + e) * 0x517CC1B727220A95ul)`) + `top_k`/`min_p`/`top_p` nucleus masking
 * matching `gl_lm_head_m16_reduce.cl` and `gl_rco_lm_rescore_iq4xs.cl` bit-for-bit, and writes
 * `draft_ids[0..16]`: `draft_ids[0] = anchor_tok`, `draft_ids[1..15] = selected draft tokens`.
 *
 * Launch grid: groups_x = 1, groups_y = 1, groups_z = 1, local = (16, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 9 x u64):
 *   desc[0]: draft_ids_out_ptr (uint [16])
 *   desc[1]: scores_in_ptr     (float [15, 16, 16])
 *   desc[2]: cand_ids_ptr      (uint  [15, 16])
 *   desc[3]: (ulong)anchor_tok | ((ulong)num_slots << 32)
 *   desc[4]: (ulong)as_uint(out_mult) | ((ulong)as_uint(softcap) << 32)
 *   desc[5]: (ulong)as_uint(inv_temp) | ((ulong)top_k << 32)
 *   desc[6]: rng_seed (u64)
 *   desc[7]: base_pos (u64)
 *   desc[8]: (ulong)as_uint(top_p) | ((ulong)as_uint(min_p) << 32)
 */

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
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gl_df_select_walk(
    __global const ulong * restrict desc
) {
    __global uint *draft_ids     = (__global uint *)desc[0];
    __global const float *scores = (__global const float *)desc[1];
    __global const uint *cand_id = (__global const uint *)desc[2];
    uint anchor_tok              = (uint)(desc[3] & 0xFFFFFFFFul);
    uint num_slots               = (uint)(desc[3] >> 32);
    float out_mult               = as_float((uint)(desc[4] & 0xFFFFFFFFul));
    float softcap                = as_float((uint)(desc[4] >> 32));
    float inv_temp               = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    uint top_k                   = (uint)(desc[5] >> 32);
    ulong base_seed              = desc[6];
    ulong base_pos               = desc[7];
    float top_p                  = as_float((uint)(desc[8] & 0xFFFFFFFFul));
    float min_p                  = as_float((uint)(desc[8] >> 32));

    uint lane = get_sub_group_local_id(); // 0..15
    if (lane == 0u) {
        draft_ids[0] = anchor_tok;
    }

    __local float s_v[16];
    __local float s_p[16];
    __local uint  s_c[16];
    __local uint  s_t[16];
    __local uint  s_best;
    uint cur_p = 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint e = 0u; e < num_slots; ++e) {
        float val = scores[((ulong)e * 16ul + (ulong)cur_p) * 16ul + (ulong)lane];
        uint tok  = cand_id[(ulong)e * 16ul + (ulong)lane];

        if (inv_temp > 0.0f) {
            float sv = val * out_mult;
            if (softcap > 0.0f) sv = softcap * tanh(sv / softcap);
            s_v[lane] = sv;
        } else {
            s_v[lane] = val;
        }
        s_c[lane] = lane;
        s_t[lane] = tok;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lane == 0u) {
            uint best_c   = s_c[0];
            uint best_tok = s_t[0];

            if (inv_temp <= 0.0f) {
                float best_v = s_v[0];
                #pragma unroll
                for (uint k = 1u; k < 16u; ++k) {
                    if (s_v[k] > best_v) {
                        best_v   = s_v[k];
                        best_c   = s_c[k];
                        best_tok = s_t[k];
                    }
                }
            } else {
                // Sort 16 candidates descending by scaled/softcapped score for exact min_p + top_p nucleus.
                for (uint i = 1u; i < 16u; ++i) {
                    float kv = s_v[i];
                    uint  kc = s_c[i];
                    uint  kt = s_t[i];
                    int j = (int)i - 1;
                    while (j >= 0 && s_v[j] < kv) {
                        s_v[j + 1] = s_v[j];
                        s_c[j + 1] = s_c[j];
                        s_t[j + 1] = s_t[j];
                        --j;
                    }
                    s_v[j + 1] = kv;
                    s_c[j + 1] = kc;
                    s_t[j + 1] = kt;
                }

                uint k_eff = (top_k > 0u && top_k < 16u) ? top_k : 16u;
                best_c   = s_c[0];
                best_tok = s_t[0];

                if (k_eff > 1u) {
                    float max_l = s_v[0];
                    float z_sum = 0.0f;
                    for (uint i = 0u; i < k_eff; ++i) {
                        float p = exp((s_v[i] - max_l) * inv_temp);
                        s_p[i] = p;
                        z_sum += p;
                    }
                    float inv_z      = (z_sum > 0.0f) ? (1.0f / z_sum) : 1.0f;
                    float min_thresh = (min_p > 0.0f) ? (min_p * s_p[0] * inv_z) : 0.0f;
                    float top_p_eff  = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;

                    // Target verify slot `e` samples draft_ids[e + 1] using `(base_pos + e)` seed!
                    ulong sd = base_seed ^ ((base_pos + (ulong)e) * 0x517CC1B727220A95ul);
                    float best_g = -1.0e30f;
                    float cum_p  = 0.0f;
                    for (uint i = 0u; i < k_eff; ++i) {
                        float pi_norm = s_p[i] * inv_z;
                        if (i > 0u) {
                            if (pi_norm < min_thresh) break;
                            if (cum_p >= top_p_eff) break;
                        }
                        cum_p += pi_norm;
                        float g = s_v[i] * inv_temp + gumbel_noise(sd, s_t[i]);
                        if (g > best_g) {
                            best_g   = g;
                            best_c   = s_c[i];
                            best_tok = s_t[i];
                        }
                    }
                }
            }

            draft_ids[e + 1u] = best_tok;
            s_best = best_c;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        cur_p = s_best;
    }
}
