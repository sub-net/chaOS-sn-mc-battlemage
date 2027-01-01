/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 1-Pass-Per-WG M=1..16 XMX DPAS IQ4_XS Batched LM Head.
 *
 * Mirrors `gl_lm_head_m16_part.cl` (`mode == 0` target verify argmax, `mode == 1` DFlash-2 top-16)
 * over `IQ4_XS` (`QTYPE=2`) `Tile16x256` SOA `output.weight` (`714.4 MB`).
 *
 * Launch grid: groups_x = ceil(vocab_size / 512) (395), groups_y = 1, groups_z = 1, local = (256, 1, 1).
 * Descriptor (`__global const ulong *desc`, 10 x u64):
 *   desc[0]: out_vals     (float [M, grid_x] or [M, grid_x, 16])
 *   desc[1]: out_ids      (uint  [M, grid_x] or [M, grid_x, 16])
 *   desc[2]: x_f16_ptr    (ushort [M, K])
 *   desc[3]: w_soa_ptr    (IQ4_XS Tile16x256 SOA)
 *   desc[4]: tables_ptr   (unused for IQ4_XS)
 *   desc[5]: (ulong)vocab_size | ((ulong)K << 32)
 *   desc[6]: (ulong)grid_x | ((ulong)as_uint(out_mult) << 32)
 *   desc[7]: (ulong)as_uint(softcap) | ((ulong)as_uint(inv_temp) << 32)
 *   desc[8]: (ulong)M | ((ulong)mode << 32)
 *   desc[9]: base_seed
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

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_ggml_lm_head_m16_iq4xs(
    __global const ulong * restrict desc
) {
    __global float *out_vals        = (__global float *)desc[0];
    __global uint *out_ids          = (__global uint *)desc[1];
    __global const ushort *x_f16    = (__global const ushort *)desc[2];
    __global const uchar *w_soa     = (__global const uchar *)desc[3];
    __global const uint *tables_u32 = (__global const uint *)desc[4];
    uint vocab_size                 = (uint)(desc[5] & 0xFFFFFFFFul);
    uint K                          = (uint)(desc[5] >> 32);
    uint grid_x                     = (uint)(desc[6] & 0xFFFFFFFFul);
    float out_mult                  = as_float((uint)(desc[6] >> 32));
    float softcap                   = as_float((uint)(desc[7] & 0xFFFFFFFFul));
    float inv_temp                  = as_float((uint)(desc[7] >> 32));
    uint M                          = (uint)(desc[8] & 0xFFFFFFFFul);
    uint mode                       = (uint)(desc[8] >> 32);
    ulong base_seed                 = desc[9];

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local half  s_kv[16];
    __local float s_tile[4 * 256];
    ggml_load_iq4xs_lut(tid, s_kv);
    (void)tables_u32;

    uint v_tiles = vocab_size >> 4;
    uint nb_tot  = K >> 8;
    int xb       = (int)(K * 2u);
    int m_i      = (int)M;
    ulong row_tile_bytes = (ulong)nb_tot * TILE_BYTES;

    uint n_base  = wg * 512u;
    uint nt0_raw = (n_base >> 4) + sg;
    uint nt1_raw = ((n_base + 256u) >> 4) + sg;
    uint nt0     = min(nt0_raw, v_tiles - 1u);
    uint nt1     = min(nt1_raw, v_tiles - 1u);

    __global const uchar *wt0 = w_soa + (ulong)nt0 * row_tile_bytes;
    __global const uchar *wt1 = w_soa + (ulong)nt1 * row_tile_bytes;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint nb = 0u; nb < nb_tot; ++nb) {
        int kx_base = (int)(nb << 8);
        __global const uint *wp0 = (__global const uint *)(wt0 + (ulong)nb * TILE_BYTES);
        __global const uint *wp1 = (__global const uint *)(wt1 + (ulong)nb * TILE_BYTES);
        uint2 hdr0 = intel_sub_group_block_read2(wp0);
        uint2 hdr1 = intel_sub_group_block_read2(wp1);
        float d0 = (float)as_half((ushort)(hdr0.s0 & 0xFFFFu));
        uint sh0 = hdr0.s0 >> 16, sl0 = hdr0.s1;
        float d1 = (float)as_half((ushort)(hdr1.s0 & 0xFFFFu));
        uint sh1 = hdr1.s0 >> 16, sl1 = hdr1.s1;
        __attribute__((opencl_unroll_hint(1)))
        for (uint ib = 0u; ib < 8u; ++ib) {
            ushort ab0[16], ab1[16];
            int kx = kx_base + (int)(ib * 32u);
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, 0), ab0);
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, 8), ab1);
            // Issue BOTH tile weight reads up front so `qw1` arrives from DRAM while `qw0` dequants & DPAS runs!
            uint4 qw0 = intel_sub_group_block_read4(wp0 + (2u + ib * 4u) * 16u);
            uint4 qw1 = intel_sub_group_block_read4(wp1 + (2u + ib * 4u) * 16u);
            short8 a00 = as_short8(vload8(0, &ab0[0])), a01 = as_short8(vload8(0, &ab0[8]));
            short8 a10 = as_short8(vload8(0, &ab1[0])), a11 = as_short8(vload8(0, &ab1[8]));

            int ls0 = (int)(((sl0 >> (4u * ib)) & 0xFu) | (((sh0 >> (2u * ib)) & 3u) << 4)) - 32;
            half dl0 = (half)(d0 * (float)ls0);
            uint w0[4] = { qw0.s0, qw0.s1, qw0.s2, qw0.s3 };
            int b0a[8], b1a[8];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint q = w0[k];
                b0a[k*2+0] = as_int((half2)(s_kv[ q        & 0xFu] * dl0, s_kv[(q >>  8) & 0xFu] * dl0));
                b0a[k*2+1] = as_int((half2)(s_kv[(q >> 16) & 0xFu] * dl0, s_kv[(q >> 24) & 0xFu] * dl0));
                b1a[k*2+0] = as_int((half2)(s_kv[(q >>  4) & 0xFu] * dl0, s_kv[(q >> 12) & 0xFu] * dl0));
                b1a[k*2+1] = as_int((half2)(s_kv[(q >> 20) & 0xFu] * dl0, s_kv[(q >> 28) & 0xFu] * dl0));
            }
            int8 b0_0 = (int8)(b0a[0], b0a[1], b0a[2], b0a[3], b0a[4], b0a[5], b0a[6], b0a[7]);
            int8 b1_0 = (int8)(b1a[0], b1a[1], b1a[2], b1a[3], b1a[4], b1a[5], b1a[6], b1a[7]);
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a00, b0_0, c00);
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a10, b0_0, c01);
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a01, b1_0, c00);
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a11, b1_0, c01);

            int ls1 = (int)(((sl1 >> (4u * ib)) & 0xFu) | (((sh1 >> (2u * ib)) & 3u) << 4)) - 32;
            half dl1 = (half)(d1 * (float)ls1);
            uint w1[4] = { qw1.s0, qw1.s1, qw1.s2, qw1.s3 };
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                uint q = w1[k];
                b0a[k*2+0] = as_int((half2)(s_kv[ q        & 0xFu] * dl1, s_kv[(q >>  8) & 0xFu] * dl1));
                b0a[k*2+1] = as_int((half2)(s_kv[(q >> 16) & 0xFu] * dl1, s_kv[(q >> 24) & 0xFu] * dl1));
                b1a[k*2+0] = as_int((half2)(s_kv[(q >>  4) & 0xFu] * dl1, s_kv[(q >> 12) & 0xFu] * dl1));
                b1a[k*2+1] = as_int((half2)(s_kv[(q >> 20) & 0xFu] * dl1, s_kv[(q >> 28) & 0xFu] * dl1));
            }
            int8 b0_1 = (int8)(b0a[0], b0a[1], b0a[2], b0a[3], b0a[4], b0a[5], b0a[6], b0a[7]);
            int8 b1_1 = (int8)(b1a[0], b1a[1], b1a[2], b1a[3], b1a[4], b1a[5], b1a[6], b1a[7]);
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(a00, b0_1, c10);
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(a10, b0_1, c11);
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(a01, b1_1, c10);
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(a11, b1_1, c11);
        }
    }

    uint col0 = n_base + tid;
    uint col1 = col0 + 256u;

    if (mode == 0u) {
        __local float *s_sgv = s_tile;
        __local uint  *s_sgi = (__local uint *)(s_tile + 256u);

        __attribute__((opencl_unroll_hint(1)))
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint r0 = chunk * 4u;
            if (r0 >= M) break;
            float4 v0_4, v1_4;
            if (chunk == 0u)      { v0_4 = c00.lo; v1_4 = c10.lo; }
            else if (chunk == 1u) { v0_4 = c00.hi; v1_4 = c10.hi; }
            else if (chunk == 2u) { v0_4 = c01.lo; v1_4 = c11.lo; }
            else                  { v0_4 = c01.hi; v1_4 = c11.hi; }

            __attribute__((opencl_unroll_hint(1)))
            for (uint rr = 0u; rr < 4u; ++rr) {
                uint r_cur = r0 + rr;
                if (r_cur >= M) break;
                float r0_raw = (rr == 0u) ? v0_4.s0 : ((rr == 1u) ? v0_4.s1 : ((rr == 2u) ? v0_4.s2 : v0_4.s3));
                float r1_raw = (rr == 0u) ? v1_4.s0 : ((rr == 1u) ? v1_4.s1 : ((rr == 2u) ? v1_4.s2 : v1_4.s3));
                float v0 = (col0 < vocab_size) ? r0_raw : -1.0e30f;
                float v1 = (col1 < vocab_size) ? r1_raw : -1.0e30f;
                if (inv_temp != 0.0f) {
                    ulong rseed = base_seed ^ ((ulong)r_cur * 0x517CC1B727220A95ul);
                    if (col0 < vocab_size) {
                        v0 *= out_mult;
                        if (softcap > 0.0f) v0 = softcap * tanh(v0 / softcap);
                        v0 = v0 * inv_temp + gumbel_noise(rseed, col0);
                    }
                    if (col1 < vocab_size) {
                        v1 *= out_mult;
                        if (softcap > 0.0f) v1 = softcap * tanh(v1 / softcap);
                        v1 = v1 * inv_temp + gumbel_noise(rseed, col1);
                    }
                }
                float bv = (v1 > v0) ? v1 : v0;
                uint  bi = (v1 > v0) ? col1 : col0;
                float sg_max = sub_group_reduce_max(bv);
                uint  win_id = sub_group_reduce_min((bv == sg_max) ? bi : 0xFFFFFFFFu);
                if (lane == 0u) {
                    s_sgv[r_cur * 16u + sg] = sg_max;
                    s_sgi[r_cur * 16u + sg] = win_id;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < M) {
            float bv = s_sgv[sg * 16u + lane];
            uint  bi = s_sgi[sg * 16u + lane];
            float mx = sub_group_reduce_max(bv);
            uint  id = sub_group_reduce_min((bv == mx) ? bi : 0xFFFFFFFFu);
            if (lane == 0u) {
                if (inv_temp == 0.0f) {
                    mx = mx * out_mult;
                    if (softcap > 0.0f) mx = softcap * tanh(mx / softcap);
                }
                out_vals[(ulong)sg * (ulong)grid_x + (ulong)wg] = mx;
                out_ids[(ulong)sg * (ulong)grid_x + (ulong)wg]  = id;
            }
        }
        return;
    }

    // mode == 1: DFlash-2 RAW top-16 across 512 cols in 4-row chunks using ALL 16 SGs.
    uint row_g = sg >> 2;
    uint sub_g = sg & 3u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        uint r0 = chunk * 4u;
        if (r0 >= M) break;
        float tv     = -1.0e30f;
        uint  ti     = 0u;
        float thresh = -1.0e30f;
        uint  min_l  = 0u;

        __attribute__((opencl_unroll_hint(1)))
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint base_col = n_base + pass * 256u;
            if (base_col >= vocab_size) break;
            float4 v4;
            if (pass == 0u) {
                if (chunk == 0u)      v4 = c00.lo;
                else if (chunk == 1u) v4 = c00.hi;
                else if (chunk == 2u) v4 = c01.lo;
                else                  v4 = c01.hi;
            } else {
                if (chunk == 0u)      v4 = c10.lo;
                else if (chunk == 1u) v4 = c10.hi;
                else if (chunk == 2u) v4 = c11.lo;
                else                  v4 = c11.hi;
            }
            s_tile[0u * 256u + tid] = v4.s0;
            s_tile[1u * 256u + tid] = v4.s1;
            s_tile[2u * 256u + tid] = v4.s2;
            s_tile[3u * 256u + tid] = v4.s3;
            barrier(CLK_LOCAL_MEM_FENCE);

            if ((r0 + row_g) < M) {
                uint row_off = row_g * 256u;
                uint n_valid = min(256u, vocab_size - base_col);
                uint s_beg   = sub_g * 64u;
                uint s_end   = min(s_beg + 64u, n_valid);
                uint c_start = s_beg;
                if (pass == 0u) {
                    uint col0_s = s_beg + lane;
                    tv     = (col0_s < s_end) ? s_tile[row_off + col0_s] : -1.0e30f;
                    ti     = (col0_s < s_end) ? (base_col + col0_s) : 0u;
                    thresh = sub_group_reduce_min(tv);
                    min_l  = sub_group_reduce_min((tv == thresh) ? lane : 16u);
                    c_start = s_beg + 16u;
                }
                __attribute__((opencl_unroll_hint(1)))
                for (uint c16 = c_start; c16 < s_end; c16 += 16u) {
                    uint col = c16 + lane;
                    float v = (col < s_end) ? s_tile[row_off + col] : -1.0e30f;
                    while (sub_group_any(v > thresh)) {
                        float mx = sub_group_reduce_max(v);
                        uint wlane = sub_group_reduce_min((v == mx) ? lane : 16u);
                        if (lane == min_l) {
                            tv = mx;
                            ti = base_col + c16 + wlane;
                        }
                        thresh = sub_group_reduce_min(tv);
                        min_l  = sub_group_reduce_min((tv == thresh) ? lane : 16u);
                        if (lane == wlane) v = -1.0e30f;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        __local float *s_mv = s_tile;
        __local uint  *s_mi = (__local uint *)(s_tile + 256u);
        uint m_off = (row_g * 4u + sub_g) * 16u + lane;
        s_mv[m_off] = tv;
        s_mi[m_off] = ti;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sub_g == 0u && (r0 + row_g) < M) {
            __attribute__((opencl_unroll_hint(1)))
            for (uint p = 1u; p < 4u; ++p) {
                uint p_off = (row_g * 4u + p) * 16u + lane;
                float v = s_mv[p_off];
                uint  id_p = s_mi[p_off];
                while (sub_group_any(v > thresh)) {
                    float mx = sub_group_reduce_max(v);
                    uint wlane = sub_group_reduce_min((v == mx) ? lane : 16u);
                    uint win_id = sub_group_broadcast(id_p, wlane);
                    if (lane == min_l) {
                        tv = mx;
                        ti = win_id;
                    }
                    thresh = sub_group_reduce_min(tv);
                    min_l  = sub_group_reduce_min((tv == thresh) ? lane : 16u);
                    if (lane == wlane) v = -1.0e30f;
                }
            }
            uint r = r0 + row_g;
            ulong oidx = ((ulong)r * (ulong)grid_x + (ulong)wg) * 16ul + (ulong)lane;
            out_vals[oidx] = tv;
            out_ids[oidx]  = ti;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
