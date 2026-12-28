/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Verify-16 ZE + PASTree Draft Tree Builder.
 *
 * Implements training-free Verify-16 best-first speculative tree construction combining:
 *   - PASTree (`arxiv:2612.38485`): scores every candidate edge using DFlash-2 CandidateSelector's
 *     precomputed adjacent-token bilinear conditional scores (`DF_PAIR_SCORES[d, pred_cand, c]`).
 *   - Zero-Entropy Speculative Decoding (`arxiv:2612.25280`): at `T > 0`, ranks unused nucleus
 *     candidates at depth `d` by exact target-coupled Gumbel-Max (`base_seed ^ ((base_pos + d) * K)`).
 *
 * Output invariants (`n = 0..tree_size-1`, `tree_size <= 16`):
 *   - `tree_tok[0] = anchor_tok`, `tree_parent[0] = 0`, `tree_depth[0] = 0`, `tree_anc_mask[0] = 1`.
 *   - Topological order: `tree_parent[n] < n` ALWAYS; `tree_depth[n] in 1..=num_slots`.
 *   - `tree_anc_mask[n]` has bit `j` set iff node `j` is on the root-to-`n` path (including `0` and `n`).
 *
 * Launch grid: groups_x = 1, groups_y = 1, groups_z = 1, local = (16, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 12 x u64):
 *   desc[0]:  tree_tok_out      (uint [16], written to DF_DRAFT_IDS)
 *   desc[1]:  tree_parent_out   (uint [16], written to DF_TREE_PARENT)
 *   desc[2]:  tree_depth_out    (uint [16], written to DF_TREE_DEPTH)
 *   desc[3]:  tree_anc_mask_out (uint [16], written to DF_TREE_ANC_MASK)
 *   desc[4]:  scores_in         (float [15, 16, 16], DF_PAIR_SCORES)
 *   desc[5]:  cand_ids          (uint  [15, 16], DF_CAND_IDS)
 *   desc[6]:  (ulong)anchor_tok | ((ulong)num_slots << 32)
 *   desc[7]:  (ulong)tree_size  | ((ulong)as_uint(out_mult) << 32)
 *   desc[8]:  (ulong)as_uint(inv_temp) | ((ulong)top_k << 32)
 *   desc[9]:  base_seed (u64)
 *   desc[10]: base_pos  (u64)
 *   desc[11]: (ulong)as_uint(top_p) | ((ulong)as_uint(min_p) << 32)
 */

static inline float gumbel_noise_t(ulong seed, uint idx) {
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
__kernel void gl_df_tree_build(
    __global const ulong * restrict desc
) {
    __global uint *tree_tok       = (__global uint *)desc[0];
    __global uint *tree_parent    = (__global uint *)desc[1];
    __global uint *tree_depth     = (__global uint *)desc[2];
    __global uint *tree_anc_mask  = (__global uint *)desc[3];
    __global const float *scores  = (__global const float *)desc[4];
    __global const uint *cand_ids = (__global const uint *)desc[5];
    uint anchor_tok               = (uint)(desc[6] & 0xFFFFFFFFul);
    uint num_slots                = (uint)(desc[6] >> 32);
    uint tree_size_in             = (uint)(desc[7] & 0xFFFFFFFFul);
    float out_mult                = as_float((uint)(desc[7] >> 32));
    float inv_temp                = as_float((uint)(desc[8] & 0xFFFFFFFFul));
    uint top_k                    = (uint)(desc[8] >> 32);
    ulong base_seed               = desc[9];
    ulong base_pos                = desc[10];
    float top_p                   = as_float((uint)(desc[11] & 0xFFFFFFFFul));
    float min_p                   = as_float((uint)(desc[11] >> 32));

    uint max_nodes = (tree_size_in >= 2u && tree_size_in <= 16u) ? tree_size_in : 16u;
    uint lane = get_sub_group_local_id(); // 0..15 -> 1 lane per tree node!

    __local uint  s_depth[16];
    __local uint  s_cand[16];
    __local uint  s_anc[16];
    __local uint  s_used[16];
    __local float s_logp[16];
    __local float s_sc[16 * 16];
    __local float s_p[16 * 16];

    if (lane == 0u) {
        tree_tok[0]      = anchor_tok;
        tree_parent[0]   = 0u;
        tree_depth[0]    = 0u;
        tree_anc_mask[0] = 1u;
        s_depth[0]       = 0u;
        s_cand[0]        = 0u;
        s_anc[0]         = 1u;
        s_used[0]        = 0u;
        s_logp[0]        = 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __local float *my_sc = s_sc + lane * 16u;
    __local float *my_p  = s_p  + lane * 16u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint n = 1u; n < max_nodes; ++n) {
        float my_score  = -1.0e30f;
        uint my_best_c  = 0u;
        uint my_best_tk = 0u;

        if (lane < n) {
            uint d = s_depth[lane];
            if (d < num_slots) {
                uint p_idx = (d == 0u) ? 0u : s_cand[lane];
                uint used  = s_used[lane];
                __global const float *row_s = scores + ((ulong)d * 16ul + (ulong)p_idx) * 16ul;
                __global const uint *row_id = cand_ids + (ulong)d * 16ul;

                float delta_lp = -1.0e30f;
                uint bc = 0u;

                if (inv_temp <= 0.0f) {
                    // Calibrated PASTree greedy scoring: 0.7 * bilinear score + min(0.98, p) cap.
                    float mv = -1.0e30f;
                    for (uint c = 0u; c < 16u; ++c) {
                        float v = 0.7f * row_s[c];
                        my_sc[c] = v;
                        if (v > mv) mv = v;
                    }
                    float z = 0.0f;
                    for (uint c = 0u; c < 16u; ++c) {
                        float w = native_exp(my_sc[c] - mv);
                        my_p[c] = w;
                        z += w;
                    }
                    float inv_z = 1.0f / fmax(z, 1.0e-30f);
                    float best_u = -1.0e30f;
                    float best_p = 1.0e-12f;
                    for (uint c = 0u; c < 16u; ++c) {
                        if (((used >> c) & 1u) == 0u && my_sc[c] > best_u) {
                            best_u = my_sc[c];
                            best_p = fmin(0.98f, my_p[c] * inv_z);
                            bc = c;
                        }
                    }
                    if (best_u > -1.0e29f) {
                        delta_lp = native_log(fmax(best_p, 1.0e-12f));
                    }
                } else {
                    // Zero-Entropy coupled Gumbel-Max + PASTree nucleus ranking at exact depth `d`.
                    float scale = out_mult * inv_temp;
                    float mv = -1.0e30f;
                    uint argm = 0u;
                    for (uint c = 0u; c < 16u; ++c) {
                        float v = row_s[c] * scale;
                        my_sc[c] = v;
                        if (v > mv) {
                            mv = v;
                            argm = c;
                        }
                    }
                    float z = 0.0f;
                    for (uint c = 0u; c < 16u; ++c) {
                        float w = native_exp(my_sc[c] - mv);
                        my_p[c] = w;
                        z += w;
                    }
                    float inv_z = 1.0f / fmax(z, 1.0e-30f);
                    for (uint c = 0u; c < 16u; ++c) {
                        my_p[c] *= inv_z;
                    }

                    uint rem_mask = 0u;
                    float min_thresh = (min_p > 0.0f) ? (min_p * inv_z) : 0.0f;
                    for (uint c = 0u; c < 16u; ++c) {
                        if (min_p <= 0.0f || my_p[c] >= min_thresh) {
                            rem_mask |= (1u << c);
                        }
                    }
                    uint k_eff = (top_k > 0u && top_k < 16u) ? top_k : 16u;
                    uint keep_mask = 0u;
                    if ((top_p > 0.0f && top_p < 0.9999f) || k_eff < 16u) {
                        float cum = 0.0f;
                        for (uint it = 0u; it < k_eff && rem_mask != 0u; ++it) {
                            float pm = -1.0f;
                            uint win = 0u;
                            for (uint c = 0u; c < 16u; ++c) {
                                if (((rem_mask >> c) & 1u) != 0u && my_p[c] > pm) {
                                    pm = my_p[c];
                                    win = c;
                                }
                            }
                            if (pm < 0.0f) break;
                            keep_mask |= (1u << win);
                            rem_mask &= ~(1u << win);
                            cum += pm;
                            if (top_p > 0.0f && top_p < 0.9999f && cum >= top_p) break;
                        }
                    } else {
                        keep_mask = rem_mask;
                    }
                    if (keep_mask == 0u) keep_mask = (1u << argm);

                    float p_kept = 0.0f;
                    for (uint c = 0u; c < 16u; ++c) {
                        if (((keep_mask >> c) & 1u) != 0u) p_kept += my_p[c];
                    }
                    p_kept = fmax(p_kept, 1.0e-30f);

                    uint avail_kept = keep_mask & ~used;
                    if (avail_kept != 0u) {
                        ulong sd = base_seed ^ ((base_pos + (ulong)d) * 0x517CC1B727220A95ul);
                        float best_g = -1.0e30f;
                        float best_p = 1.0e-12f;
                        for (uint c = 0u; c < 16u; ++c) {
                            if (((avail_kept >> c) & 1u) != 0u) {
                                float gv = my_sc[c] + gumbel_noise_t(sd, row_id[c]);
                                if (gv > best_g) {
                                    best_g = gv;
                                    best_p = my_p[c];
                                    bc = c;
                                }
                            }
                        }
                        delta_lp = fmin(-0.0202027f, native_log(fmax(best_p / p_kept, 1.0e-12f)));
                    } else {
                        float best_u = -1.0e30f;
                        float best_p = 1.0e-12f;
                        for (uint c = 0u; c < 16u; ++c) {
                            if (((used >> c) & 1u) == 0u && my_sc[c] > best_u) {
                                best_u = my_sc[c];
                                best_p = my_p[c];
                                bc = c;
                            }
                        }
                        if (best_u > -1.0e29f) {
                            delta_lp = -15.0f + native_log(fmax(best_p, 1.0e-12f));
                        }
                    }
                }

                if (delta_lp > -1.0e29f) {
                    my_score   = s_logp[lane] + delta_lp;
                    my_best_c  = bc;
                    my_best_tk = row_id[bc];
                }
            }
        }

        // Subgroup-wide deterministic argmax over active parent nodes `0..n-1`.
        float max_s = sub_group_reduce_max(my_score);
        uint is_win = (lane < n && my_score == max_s) ? lane : 16u;
        uint bp     = sub_group_reduce_min(is_win);
        if (bp >= n) bp = 0u;
        uint bc_w   = sub_group_broadcast(my_best_c, bp);
        uint btok_w = sub_group_broadcast(my_best_tk, bp);

        if (lane == 0u) {
            uint nd  = s_depth[bp] + 1u;
            uint anc = s_anc[bp] | (1u << n);
            tree_tok[n]      = btok_w;
            tree_parent[n]   = bp;
            tree_depth[n]    = nd;
            tree_anc_mask[n] = anc;
            s_depth[n]       = nd;
            s_cand[n]        = bc_w;
            s_anc[n]         = anc;
            s_used[n]        = 0u;
            s_logp[n]        = max_s;
            s_used[bp]      |= (1u << bc_w);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
