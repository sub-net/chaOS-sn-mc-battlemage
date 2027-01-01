/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 1-Pass-Per-WG Direct-FP16 IQ4_XS LM Head (`B=1`).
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

    __local half  s_kv[16];
    __local float s_v[16];
    __local uint  s_i[16];
    ggml_load_iq4xs_lut(tid, s_kv);

    uint v_tiles = vocab_size >> 4;
    uint nb_tot  = hidden_size >> 8;
    ulong row_tile_bytes = (ulong)nb_tot * TILE_BYTES;

    float best_v  = -1.0e30f;
    uint  best_id = 0u;

    // Dual-tile (512N/WG) x_u32-shared + 2x-MLP overlapped weight reads (matches gl_ggml_lm_head_m16_iq4xs).
    uint n_base  = wg * 512u;
    uint nt0_raw = (n_base >> 4) + sg;
    uint nt1_raw = ((n_base + 256u) >> 4) + sg;
    if (nt0_raw < v_tiles) {
        bool nt1_ok = (nt1_raw < v_tiles);
        uint nt1    = nt1_ok ? nt1_raw : nt0_raw;
        __global const uchar *wt0 = w_soa + (ulong)nt0_raw * row_tile_bytes;
        __global const uchar *wt1 = w_soa + (ulong)nt1 * row_tile_bytes;
        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint nb = 0u; nb < nb_tot; ++nb) {
            __global const uint *wp0 = (__global const uint *)(wt0 + (ulong)nb * TILE_BYTES);
            __global const uint *wp1 = (__global const uint *)(wt1 + (ulong)nb * TILE_BYTES);
            __global const uint *xp  = x_u32 + (ulong)(nb << 7);
            uint2 hdr0 = intel_sub_group_block_read2(wp0);
            uint2 hdr1 = intel_sub_group_block_read2(wp1);
            float d0 = (float)as_half((ushort)(hdr0.s0 & 0xFFFFu));
            uint sh0 = hdr0.s0 >> 16, sl0 = hdr0.s1;
            float d1 = (float)as_half((ushort)(hdr1.s0 & 0xFFFFu));
            uint sh1 = hdr1.s0 >> 16, sl1 = hdr1.s1;
            __attribute__((opencl_unroll_hint(1)))
            for (uint ib = 0u; ib < 8u; ++ib) {
                uint4 qw0 = intel_sub_group_block_read4(wp0 + (2u + ib * 4u) * 16u);
                uint4 qw1 = intel_sub_group_block_read4(wp1 + (2u + ib * 4u) * 16u);
                uint w0[4] = { qw0.s0, qw0.s1, qw0.s2, qw0.s3 };
                uint w1[4] = { qw1.s0, qw1.s1, qw1.s2, qw1.s3 };
                half2 s0 = (half2)(0.0h, 0.0h), s1 = (half2)(0.0h, 0.0h);
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    uint2 xu1 = vload2(0, xp + ib * 16u + k * 2u);
                    uint2 xu2 = vload2(0, xp + ib * 16u + 8u + k * 2u);
                    half2 x0 = as_half2(xu1.s0), x1 = as_half2(xu1.s1);
                    half2 x2 = as_half2(xu2.s0), x3 = as_half2(xu2.s1);
                    uint q0 = w0[k];
                    s0 = fma((half2)(s_kv[ q0        & 0xFu], s_kv[(q0 >>  8) & 0xFu]), x0, s0);
                    s0 = fma((half2)(s_kv[(q0 >> 16) & 0xFu], s_kv[(q0 >> 24) & 0xFu]), x1, s0);
                    s0 = fma((half2)(s_kv[(q0 >>  4) & 0xFu], s_kv[(q0 >> 12) & 0xFu]), x2, s0);
                    s0 = fma((half2)(s_kv[(q0 >> 20) & 0xFu], s_kv[(q0 >> 28) & 0xFu]), x3, s0);
                    uint q1 = w1[k];
                    s1 = fma((half2)(s_kv[ q1        & 0xFu], s_kv[(q1 >>  8) & 0xFu]), x0, s1);
                    s1 = fma((half2)(s_kv[(q1 >> 16) & 0xFu], s_kv[(q1 >> 24) & 0xFu]), x1, s1);
                    s1 = fma((half2)(s_kv[(q1 >>  4) & 0xFu], s_kv[(q1 >> 12) & 0xFu]), x2, s1);
                    s1 = fma((half2)(s_kv[(q1 >> 20) & 0xFu], s_kv[(q1 >> 28) & 0xFu]), x3, s1);
                }
                int ls0 = (int)(((sl0 >> (4u * ib)) & 0xFu) | (((sh0 >> (2u * ib)) & 3u) << 4)) - 32;
                int ls1 = (int)(((sl1 >> (4u * ib)) & 0xFu) | (((sh1 >> (2u * ib)) & 3u) << 4)) - 32;
                acc0 = fma(d0 * (float)ls0, (float)s0.s0 + (float)s0.s1, acc0);
                acc1 = fma(d1 * (float)ls1, (float)s1.s0 + (float)s1.s1, acc1);
            }
        }
        uint row0 = nt0_raw * 16u + lane;
        float v0 = (inv_temp == 0.0f) ? acc0 : score_logit(acc0, row0, out_mult, softcap, inv_temp, seed);
        best_v = v0;
        best_id = row0;
        if (nt1_ok) {
            uint row1 = nt1_raw * 16u + lane;
            float v1 = (inv_temp == 0.0f) ? acc1 : score_logit(acc1, row1, out_mult, softcap, inv_temp, seed);
            if (v1 > best_v) { best_v = v1; best_id = row1; }
        }
    }
    (void)grid_x;
    (void)tables_u32;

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
