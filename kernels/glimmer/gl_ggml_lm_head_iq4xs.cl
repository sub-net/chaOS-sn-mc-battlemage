/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) 1-Pass-Per-WG Direct-FP16 IQ4_XS LM Head (`B=1`).
 *
 * Mirrors `gl_lm_head_part.cl` (`256` threads = 16 SGs, greedy single-`tanh`, exact `gl_lm_head_reduce` ABI)
 * over `IQ4_XS` (`QTYPE=2`) `Tile16x256` SOA `output.weight` (`714.4 MB`).
 *
 * Launch grid: groups_x = ceil(vocab_size / 256) (790) or 395, groups_y = 1, groups_z = 1, local = (256, 1, 1).
 * Descriptor (`__global const ulong *desc`, 9 x u64):
 *   desc[0]: part_vals    (float [grid_x])
 *   desc[1]: part_ids     (uint [grid_x])
 *   desc[2]: x_f16_ptr    (ushort [H])
 *   desc[3]: w_soa_ptr    (IQ4_XS Tile16x256 SOA)
 *   desc[4]: tables_ptr   (unused for IQ4_XS)
 *   desc[5]: (ulong)vocab_size | ((ulong)hidden_size << 32)
 *   desc[6]: (ulong)grid_x | ((ulong)as_uint(out_mult) << 32)
 *   desc[7]: (ulong)as_uint(softcap) | ((ulong)as_uint(inv_temp) << 32)
 *   desc[8]: seed
 */

#ifndef QTYPE
#define QTYPE 2
#endif
#include "ggml_tile16.h"

static inline float gumbel_noise(ulong seed, uint idx) {
    ulong z = seed + (ulong)idx * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= (z >> 31);
    float u = fmax((float)(z >> 40) * (1.0f / 16777216.0f), 1.0e-7f);
    u = fmin(u, 1.0f - 1.0e-7f);
    return -log(-log(u));
}

static inline float score_logit(
    float raw, uint row, float out_mult, float softcap, float inv_temp, ulong seed
) {
    float val = raw * out_mult;
    if (softcap > 0.0f) {
        val = softcap * tanh(val / softcap);
    }
    if (inv_temp > 0.0f) {
        val = val * inv_temp + gumbel_noise(seed, row);
    }
    return val;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_ggml_lm_head_iq4xs(
    __global const ulong * restrict desc
) {
    __global float *part_vals       = (__global float *)desc[0];
    __global uint *part_ids         = (__global uint *)desc[1];
    __global const uint *x_u32      = (__global const uint *)desc[2];
    __global const uchar *w_soa     = (__global const uchar *)desc[3];
    __global const uint *tables_u32 = (__global const uint *)desc[4];
    uint vocab_size                 = (uint)(desc[5] & 0xFFFFFFFFul);
    uint hidden_size                = (uint)(desc[5] >> 32);
    uint grid_x                     = (uint)(desc[6] & 0xFFFFFFFFul);
    float out_mult                  = as_float((uint)(desc[6] >> 32));
    float softcap                   = as_float((uint)(desc[7] & 0xFFFFFFFFul));
    float inv_temp                  = as_float((uint)(desc[7] >> 32));
    ulong seed                      = desc[8];

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..255

    __local uint s_lut[SLM_LUT_WORDS];
    __local float s_v[16];
    __local uint  s_i[16];
    ggml_load_lut(tid, 256u, tables_u32, s_lut);

    uint v_tiles = vocab_size >> 4;
    uint nb_tot  = hidden_size >> 8;
    ulong row_tile_bytes = (ulong)nb_tot * TILE_BYTES;

    float best_v  = -1.0e30f;
    uint  best_id = 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint nt = wg * 16u + sg; nt < v_tiles; nt += grid_x * 16u) {
        __global const uchar *wt = w_soa + (ulong)nt * row_tile_bytes;
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint nb = 0u; nb < nb_tot; ++nb) {
            acc += ggml_dot_tile256(wt + (ulong)nb * TILE_BYTES, x_u32 + (ulong)(nb << 7), tables_u32, s_lut);
        }
        uint row = nt * 16u + lane;
        float v = (inv_temp == 0.0f) ? acc : score_logit(acc, row, out_mult, softcap, inv_temp, seed);
        if (v > best_v) { best_v = v; best_id = row; }
    }

    float sg_max = sub_group_reduce_max(best_v);
    uint  sg_win = sub_group_reduce_min((best_v == sg_max) ? best_id : 0xFFFFFFFFu);
    if (lane == 0u) {
        s_v[sg] = sg_max;
        s_i[sg] = sg_win;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        float lv = s_v[lane];
        uint  li = s_i[lane];
        float wg_max = sub_group_reduce_max(lv);
        uint  wg_win = sub_group_reduce_min((lv == wg_max) ? li : 0xFFFFFFFFu);
        if (lane == 0u) {
            if (inv_temp == 0.0f) {
                wg_max = score_logit(wg_max, wg_win, out_mult, softcap, 0.0f, 0ul);
            }
            part_vals[wg] = wg_max;
            part_ids[wg]  = wg_win;
        }
    }
}
