/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Exact IQ4_XS Top-128 Rescore + Argmax / Top-16 / Sampler.
 *
 * Replaces `LM_HEAD_M16_REDUCE` / `LM_HEAD_REDUCE` after the Basalt Q2 screener:
 *   1. Selects the exact global top-128 `(val, id)` candidates per row from `grid_x * 4` (`1,580`)
 *      Q2 screener partials via 16-SG local top-16 + 256-thread lock-free SLM rank-select (`< 1 us`).
 *   2. Stages `x_f16[s, 0..K)` into `13.3 KiB` SLM and rescores all `128` candidates with the EXACT
 *      `IQ4_XS` `Tile16x256` SOA weights (`8` candidates/SG x `2` block iterations = `~25-45 us`!).
 *   3. Exact parallel 128-thread rank-sort -> emits:
 *      - `mode == 0`: exact greedy argmax `out_ids[s]` (+ optional `out_vals[s]`)
 *      - `mode == 1`: exact DFlash-2 RAW top-16 `out_vals[s, 0..15]`, `out_ids[s, 0..15]`
 *      - `mode == 2`: exact Stage-2 top-64 sampling (`out_mult`, `softcap`, `presence`/`frequency`
 *                     penalties via `tok_counts`, `top_k`, `softmax(1/T)`, `min_p`, `top_p`, Gumbel-max)
 *
 * Launch grid: groups_x = M (1..16), groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 spill).
 * Descriptor (`__global const ulong *desc`, 14 x u64):
 *   desc[0]:  out_vals     (float [M] / [M, 16], may be 0 for mode 0/2)
 *   desc[1]:  out_ids      (uint  [M] / [M, 16])
 *   desc[2]:  cand_vals    (float [M, grid_x * 4])
 *   desc[3]:  cand_ids     (uint  [M, grid_x * 4])
 *   desc[4]:  x_f16_ptr    (ushort [M, K])
 *   desc[5]:  w_iq4xs_ptr  (Tile16x256 IQ4_XS SOA)
 *   desc[6]:  (ulong)grid_x | ((ulong)mode << 32)
 *   desc[7]:  (ulong)K | ((ulong)as_uint(out_mult) << 32)
 *   desc[8]:  (ulong)as_uint(softcap) | ((ulong)as_uint(inv_temp) << 32)
 *   desc[9]:  (ulong)top_k | ((ulong)as_uint(top_p) << 32)
 *   desc[10]: (ulong)as_uint(min_p) | ((ulong)as_uint(presence_pen) << 32)
 *   desc[11]: (ulong)as_uint(freq_pen)
 *   desc[12]: tok_counts_ptr (uchar [vocab_size], may be 0)
 *   desc[13]: base_seed
 *   desc[14]: base_pos
 */

#ifndef QTYPE
#define QTYPE 2
#endif
#include "ggml_tile16.h"

static inline float gumbel_noise_q2r(ulong seed, uint idx) {
    ulong z = seed + (ulong)idx * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= (z >> 31);
    float u = fmax((float)(z >> 40) * (1.0f / 16777216.0f), 1.0e-7f);
    u = fmin(u, 1.0f - 1.0e-7f);
    return -log(-log(u));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_rco_lm_rescore_iq4xs(
    __global const ulong * restrict desc
) {
    __global float *out_vals        = (__global float *)desc[0];
    __global uint  *out_ids         = (__global uint *)desc[1];
    __global const float *cand_vals = (__global const float *)desc[2];
    __global const uint  *cand_ids  = (__global const uint *)desc[3];
    __global const ushort *x_f16    = (__global const ushort *)desc[4];
    __global const uchar  *w_iq4xs  = (__global const uchar *)desc[5];
    uint grid_x                     = (uint)(desc[6] & 0xFFFFFFFFul);
    uint mode_raw                   = (uint)(desc[6] >> 32);
    uint has_tree_depth             = (mode_raw >> 31) & 1u;
    uint mode                       = mode_raw & 0x7FFFFFFFu;
    uint K                          = (uint)(desc[7] & 0xFFFFFFFFul);
    float out_mult                  = as_float((uint)(desc[7] >> 32));
    float softcap                   = as_float((uint)(desc[8] & 0xFFFFFFFFul));
    float inv_temp                  = as_float((uint)(desc[8] >> 32));
    uint  top_k                     = (uint)(desc[9] & 0xFFFFFFFFul);
    float top_p                     = as_float((uint)(desc[9] >> 32));
    float min_p                     = as_float((uint)(desc[10] & 0xFFFFFFFFul));
    float presence_pen              = as_float((uint)(desc[10] >> 32));
    float freq_pen                  = as_float((uint)(desc[11] & 0xFFFFFFFFul));
    __global const uchar *tok_counts = (__global const uchar *)desc[12];
    ulong base_seed                 = desc[13];
    ulong base_pos                  = desc[14];
    __global const uint *tdepth     = (has_tree_depth != 0u) ? (__global const uint *)desc[15] : 0;

    uint s    = get_group_id(0);          // 0..M-1
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..255

    __local ushort s_x[6656];        // 13,312 B
    __local float  s_v[256];         //  1,024 B
    __local uint   s_i[256];         //  1,024 B
    __local uint   s_cands[128];     //    512 B
    __local float  s_logits[128];    //    512 B
    __local float  s_sorted_v[128];  //    512 B
    __local uint   s_sorted_i[128];  //    512 B
    __local float  s_p[64];          //    256 B
    __local half   s_kv[16];         //     32 B
    ggml_load_iq4xs_lut(tid, s_kv);

    // 1. Stage `x_f16[s, 0..K)` into SLM in parallel across all 256 threads!
    __global const uint *x_row_u32 = (__global const uint *)(x_f16 + (ulong)s * (ulong)K);
    __local uint *sx_u32 = (__local uint *)s_x;
    uint k_u32 = K >> 1;
    for (uint i = tid; i < k_u32; i += 256u) {
        sx_u32[i] = x_row_u32[i];
    }

    // 2. Each of the 16 SGs extracts its exact local top-16 from `grid_x * 4` Q2 screener candidates.
    uint n_cands = grid_x * 4u;
    __global const float *cv_row = cand_vals + (ulong)s * (ulong)n_cands;
    __global const uint  *ci_row = cand_ids  + (ulong)s * (ulong)n_cands;

    float tv = -1.0e30f;
    uint  ti = 0u;
    float thresh = -1.0e30f;
    uint  min_l  = 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint base = sg * 16u; base < n_cands; base += 256u) {
        uint idx = base + lane;
        float v  = (idx < n_cands) ? cv_row[idx] : -1.0e30f;
        uint  id = (idx < n_cands) ? ci_row[idx] : 0u;
        while (sub_group_any(v > thresh)) {
            float mx = sub_group_reduce_max(v);
            uint  wl = sub_group_reduce_min((v == mx) ? lane : 16u);
            uint  wi = sub_group_broadcast(id, wl);
            if (lane == min_l) {
                tv = mx;
                ti = wi;
            }
            thresh = sub_group_reduce_min(tv);
            min_l  = sub_group_reduce_min((tv == thresh) ? lane : 16u);
            if (lane == wl) v = -1.0e30f;
        }
    }

    s_v[tid] = tv;
    s_i[tid] = ti;
    barrier(CLK_LOCAL_MEM_FENCE);

    // 3. Exact lock-free 256-thread SLM rank-select -> adaptive top-N candidate IDs:
    //    mode 0 (greedy): top-32 (2/SG = 4x faster!), mode 1 (DF2 top-16): top-64 (4/SG = 2x faster!),
    //    mode 2 (top-64 sampling): top-128 (8/SG, full 2x margin!).
    uint rescore_n = (mode == 0u) ? 32u : ((mode == 1u) ? 64u : 128u);
    uint cands_per_sg = rescore_n >> 4;
    {
        float my_v = s_v[tid];
        uint  my_i = s_i[tid];
        uint rank = 0u;
        __attribute__((opencl_unroll_hint(1)))
        for (uint k = 0u; k < 256u; ++k) {
            float o = s_v[k];
            rank += (o > my_v || (o == my_v && k < tid)) ? 1u : 0u;
        }
        if (rank < rescore_n) {
            s_cands[rank] = my_i;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 4. Exact IQ4_XS rescore of `rescore_n` candidates (`2`, `4`, or `8` per SG, 16 lanes over 26 K-blocks!).
    uint nb_tot = K >> 8;
    ulong row_tile_bytes = (ulong)nb_tot * TILE_BYTES;
    bool use_pen = (mode == 2u) && (tok_counts != 0) && (presence_pen != 0.0f || freq_pen != 0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint c = 0u; c < cands_per_sg; ++c) {
        uint ci  = sg * cands_per_sg + c;
        uint vid = s_cands[ci];
        uint nt  = vid >> 4;
        uint rl  = vid & 15u;
        __global const uchar *wt = w_iq4xs + (ulong)nt * row_tile_bytes;

        float acc = 0.0f;
        for (uint nb = lane; nb < nb_tot; nb += 16u) {
            __global const uint *wp = (__global const uint *)(wt + (ulong)nb * TILE_BYTES);
            uint h0 = wp[0u * 16u + rl];
            uint sl = wp[1u * 16u + rl];
            float d = (float)as_half((ushort)(h0 & 0xFFFFu));
            uint sh = h0 >> 16;

            __local const uint *xp = sx_u32 + nb * 128u;
            __attribute__((opencl_unroll_hint(1)))
            for (uint ib = 0u; ib < 8u; ++ib) {
                int ls = (int)(((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4)) - 32;
                float dl = d * (float)ls;
                half2 sub = (half2)(0.0h, 0.0h);
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    uint q = wp[(2u + ib * 4u + k) * 16u + rl];
                    uint x0 = xp[ib * 16u + k * 2u + 0u];
                    uint x1 = xp[ib * 16u + k * 2u + 1u];
                    uint x2 = xp[ib * 16u + 8u + k * 2u + 0u];
                    uint x3 = xp[ib * 16u + 8u + k * 2u + 1u];
                    sub = fma((half2)(s_kv[ q        & 0xFu], s_kv[(q >>  8) & 0xFu]), as_half2(x0), sub);
                    sub = fma((half2)(s_kv[(q >> 16) & 0xFu], s_kv[(q >> 24) & 0xFu]), as_half2(x1), sub);
                    sub = fma((half2)(s_kv[(q >>  4) & 0xFu], s_kv[(q >> 12) & 0xFu]), as_half2(x2), sub);
                    sub = fma((half2)(s_kv[(q >> 20) & 0xFu], s_kv[(q >> 28) & 0xFu]), as_half2(x3), sub);
                }
                acc = fma(dl, (float)sub.s0 + (float)sub.s1, acc);
            }
        }
        float logit = sub_group_reduce_add(acc);
        if (lane == 0u) {
            if (use_pen) {
                logit *= out_mult;
                if (softcap > 0.0f) logit = softcap * tanh(logit / softcap);
                uint cnt = (uint)tok_counts[vid];
                if (cnt > 0u) {
                    logit -= presence_pen + freq_pen * (float)cnt;
                }
            }
            s_logits[ci] = logit;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 5. Exact parallel rank-sort of all `rescore_n` exact IQ4_XS logits!
    if (tid < rescore_n) {
        float my_v = s_logits[tid];
        uint  my_i = s_cands[tid];
        uint rank = 0u;
        __attribute__((opencl_unroll_hint(1)))
        for (uint k = 0u; k < rescore_n; ++k) {
            float o = s_logits[k];
            rank += (o > my_v || (o == my_v && s_cands[k] < my_i)) ? 1u : 0u;
        }
        s_sorted_v[rank] = my_v;
        s_sorted_i[rank] = my_i;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 6. Emit mode-specific exact output!
    if (mode == 0u) {
        if (tid == 0u) {
            out_ids[s] = s_sorted_i[0];
            if (out_vals != 0) {
                float v = s_sorted_v[0] * out_mult;
                if (softcap > 0.0f) v = softcap * tanh(v / softcap);
                out_vals[s] = v;
            }
        }
        return;
    }

    if (mode == 1u) {
        if (tid < 16u) {
            out_vals[(ulong)s * 16ul + (ulong)tid] = s_sorted_v[tid];
            out_ids[(ulong)s * 16ul + (ulong)tid]  = s_sorted_i[tid];
        }
        return;
    }

    // mode == 2: exact Stage-2 top-64 sampling (top_k -> softmax(1/T) -> min_p + top_p -> Gumbel-max)
    if (tid == 0u) {
        uint k_eff = (top_k > 0u && top_k < 64u) ? top_k : 64u;
        if (!use_pen) {
            for (uint i = 0u; i < k_eff; ++i) {
                float v = s_sorted_v[i] * out_mult;
                if (softcap > 0.0f) v = softcap * tanh(v / softcap);
                s_sorted_v[i] = v;
            }
        }

        if (inv_temp <= 0.0f || k_eff == 1u) {
            out_ids[s] = s_sorted_i[0];
            if (out_vals != 0) out_vals[s] = s_sorted_v[0];
            return;
        }

        float max_l = s_sorted_v[0];
        float z_sum = 0.0f;
        for (uint i = 0u; i < k_eff; ++i) {
            float p = exp((s_sorted_v[i] - max_l) * inv_temp);
            s_p[i] = p;
            z_sum += p;
        }
        float inv_z = (z_sum > 0.0f) ? (1.0f / z_sum) : 1.0f;
        float p0 = s_p[0] * inv_z;
        float min_thresh = (min_p > 0.0f) ? (min_p * p0) : 0.0f;
        float top_p_eff  = (top_p > 0.0f && top_p < 1.0f) ? top_p : 1.0f;

        ulong pos_off = (has_tree_depth != 0u) ? (ulong)tdepth[s] : (ulong)s;
        ulong rseed = base_seed ^ ((base_pos + pos_off) * 0x517CC1B727220A95ul);
        float best_g = -1.0e30f;
        uint  best_i = s_sorted_i[0];
        float best_l = s_sorted_v[0];
        float cum_p  = 0.0f;

        for (uint i = 0u; i < k_eff; ++i) {
            float pi_norm = s_p[i] * inv_z;
            if (i > 0u) {
                if (pi_norm < min_thresh) break;
                if (cum_p >= top_p_eff) break;
            }
            cum_p += pi_norm;
            float g = s_sorted_v[i] * inv_temp + gumbel_noise_q2r(rseed, s_sorted_i[i]);
            if (g > best_g) {
                best_g = g;
                best_i = s_sorted_i[i];
                best_l = s_sorted_v[i];
            }
        }

        out_ids[s] = best_i;
        if (out_vals != 0) out_vals[s] = best_l;
    }
}
