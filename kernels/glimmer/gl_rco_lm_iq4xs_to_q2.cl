/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) One-Shot Boot Quantizer: IQ4_XS -> Basalt Q2 Tile16x256.
 *
 * Converts `output.weight` (`IQ4_XS` `Tile16x256` SOA, `714.4 MiB`) on GPU at `ModelFinalize` (~4 ms)
 * into a 2.5-bit symmetric Q2 proxy (`Tile16x256`, `1,280 B/tile`, `384.6 MiB` total — 46.2% less GDDR6
 * bandwidth!) with 1 MSE-optimal energy-matched FP16 scale per 32 weights (`{-1.5, -0.5, +0.5, +1.5} * s`).
 *
 * Launch grid: groups_x = ceil(vocab_size / 128), groups_y = 1, groups_z = 1, local = (128, 1, 1).
 */

#ifndef QTYPE
#define QTYPE 2
#endif
#include "ggml_tile16.h"

#define Q2_TILE_BYTES 1280ul

static inline uint q2_level(float v, float s) {
    return (v < -s) ? 0u : ((v < 0.0f) ? 1u : ((v < s) ? 2u : 3u));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_rco_lm_iq4xs_to_q2(
    __global const ulong * restrict desc
) {
    __global uchar *w_q2_out      = (__global uchar *)desc[0];
    __global const uchar *w_iq4xs = (__global const uchar *)desc[1];
    uint vocab_size               = (uint)(desc[2] & 0xFFFFFFFFul);
    uint K                        = (uint)(desc[2] >> 32);

    uint sg  = get_sub_group_id();
    uint tid = sg * 16u + get_sub_group_local_id();
    __local half s_kv[16];
    ggml_load_iq4xs_lut(tid, s_kv);

    uint v_tiles = vocab_size >> 4;
    uint nt      = get_group_id(0) * 8u + sg;
    if (nt >= v_tiles) return;

    uint nb_tot = K >> 8;
    __global const uchar *src_tile = w_iq4xs  + (ulong)nt * (ulong)nb_tot * TILE_BYTES;
    __global uchar       *dst_tile = w_q2_out + (ulong)nt * (ulong)nb_tot * Q2_TILE_BYTES;

    __attribute__((opencl_unroll_hint(1)))
    for (uint nb = 0u; nb < nb_tot; ++nb) {
        __global const uint *wp = (__global const uint *)(src_tile + (ulong)nb * TILE_BYTES);
        __global uint       *dp = (__global uint *)(dst_tile + (ulong)nb * Q2_TILE_BYTES);

        uint2 hdr = intel_sub_group_block_read2(wp);
        float d   = (float)as_half((ushort)(hdr.s0 & 0xFFFFu));
        uint sh   = hdr.s0 >> 16;
        uint sl   = hdr.s1;

        uint sc_pair = 0u;
        __attribute__((opencl_unroll_hint(1)))
        for (uint ib = 0u; ib < 8u; ++ib) {
            int ls = (int)(((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4)) - 32;
            float dl = d * (float)ls;
            uint4 qw = intel_sub_group_block_read4(wp + (2u + ib * 4u) * 16u);

            float v[32];
            float amax = 0.0f;
            #define DEQUANT4(IDX, QWORD) do { \
                float _a0 = (float)s_kv[ (QWORD)        & 0xFu] * dl; \
                float _a1 = (float)s_kv[((QWORD) >>  8) & 0xFu] * dl; \
                float _a2 = (float)s_kv[((QWORD) >> 16) & 0xFu] * dl; \
                float _a3 = (float)s_kv[((QWORD) >> 24) & 0xFu] * dl; \
                float _b0 = (float)s_kv[((QWORD) >>  4) & 0xFu] * dl; \
                float _b1 = (float)s_kv[((QWORD) >> 12) & 0xFu] * dl; \
                float _b2 = (float)s_kv[((QWORD) >> 20) & 0xFu] * dl; \
                float _b3 = (float)s_kv[((QWORD) >> 28) & 0xFu] * dl; \
                v[(IDX) * 4u + 0u] = _a0; v[(IDX) * 4u + 1u] = _a1; v[(IDX) * 4u + 2u] = _a2; v[(IDX) * 4u + 3u] = _a3; \
                v[16u + (IDX) * 4u + 0u] = _b0; v[16u + (IDX) * 4u + 1u] = _b1; v[16u + (IDX) * 4u + 2u] = _b2; v[16u + (IDX) * 4u + 3u] = _b3; \
                amax = fmax(amax, fmax(fmax(fabs(_a0), fabs(_a1)), fmax(fabs(_a2), fabs(_a3)))); \
                amax = fmax(amax, fmax(fmax(fabs(_b0), fabs(_b1)), fmax(fabs(_b2), fabs(_b3)))); \
            } while (0)
            DEQUANT4(0u, qw.s0);
            DEQUANT4(1u, qw.s1);
            DEQUANT4(2u, qw.s2);
            DEQUANT4(3u, qw.s3);
            #undef DEQUANT4

            half hs = (half)0.0h;
            uint p0 = 0u, p1 = 0u;
            if (amax > 1.0e-7f) {
                float best_s = amax * 0.60f;
                float best_e = 1.0e30f;
                #define TRY_SCALE(MULT) do { \
                    float _s = amax * (MULT); \
                    float _err = 0.0f; \
                    for (uint _i = 0u; _i < 32u; ++_i) { \
                        uint _lv = q2_level(v[_i], _s); \
                        float _diff = v[_i] - ((float)_lv - 1.5f) * _s; \
                        _err = fma(_diff, _diff, _err); \
                    } \
                    if (_err < best_e) { best_e = _err; best_s = _s; } \
                } while (0)
                TRY_SCALE(0.48f);
                TRY_SCALE(0.54f);
                TRY_SCALE(0.60f);
                TRY_SCALE(0.66f);
                TRY_SCALE(0.72f);
                #undef TRY_SCALE

                hs = (half)best_s;
                float sh_f = (float)hs;
                if (sh_f > 0.0f) {
                    float ww = 0.0f, wr = 0.0f;
                    #pragma unroll
                    for (uint g = 0u; g < 4u; ++g) {
                        #pragma unroll
                        for (uint b = 0u; b < 4u; ++b) {
                            uint i0 = g * 4u + b;
                            uint lv0 = q2_level(v[i0], sh_f);
                            p0 |= lv0 << (b * 8u + g * 2u);
                            ww = fma(v[i0], v[i0], ww);
                            wr = fma(v[i0], ((float)lv0 - 1.5f) * sh_f, wr);
                            uint i1 = 16u + g * 4u + b;
                            uint lv1 = q2_level(v[i1], sh_f);
                            p1 |= lv1 << (b * 8u + g * 2u);
                            ww = fma(v[i1], v[i1], ww);
                            wr = fma(v[i1], ((float)lv1 - 1.5f) * sh_f, wr);
                        }
                    }
                    if (wr > 0.0f) {
                        hs = (half)(sh_f * native_sqrt(ww / wr));
                    }
                }
            }

            // Write 2 packed u32 quants for subblock `ib` directly; pair FP16 scales into `dp[ib>>1]`.
            intel_sub_group_block_write2(dp + (4u + ib * 2u) * 16u, (uint2)(p0, p1));
            if ((ib & 1u) == 0u) {
                sc_pair = (uint)as_ushort(hs);
            } else {
                sc_pair |= ((uint)as_ushort(hs) << 16);
                intel_sub_group_block_write(dp + (ib >> 1) * 16u, sc_pair);
            }
        }
    }
}
