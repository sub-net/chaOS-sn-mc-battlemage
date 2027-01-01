/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Dual-Tile M=1..16 XMX FP16 DPAS Basalt Q2 LM-Head Screener.
 *
 * Scans `384.6 MiB` `Tile16x256` Q2 LM-head proxy (`46.2%` less GDDR6 bandwidth than `714.4 MiB` IQ4_XS!)
 * across `M = 1..16` rows in ONE pass using zero-LUT `0x64006400u` FP16-magic unpack + XMX DPAS, and
 * emits top-4 `(val, id)` candidates per WG per row (`M * grid_x * 4`) for exact `IQ4_XS` rescore!
 *
 * Zero private scratch, zero spills, 128-GRF!
 * Launch grid: groups_x = ceil(vocab_size / 512) (395), groups_y = 1, groups_z = 1, local = (256, 1, 1).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define Q2_TILE_BYTES 1280ul

static inline void q2_unpack_pair32(uint w0, uint w1, half dl, int8 *b0_out, int8 *b1_out) {
    half2 dl2 = (half2)(dl, dl);
    const half2 c1025h = (half2)(1025.5h, 1025.5h);
    int b0a[8], b1a[8];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint sh = g * 2u;
        uint q0 = (w0 >> sh) & 0x03030303u;
        uint q1 = (w1 >> sh) & 0x03030303u;
        b0a[g * 2u + 0u] = as_int((as_half2(0x64006400u | (q0 & 3u) | ((q0 & 0x300u) << 8)) - c1025h) * dl2);
        b0a[g * 2u + 1u] = as_int((as_half2(0x64006400u | ((q0 >> 16) & 3u) | ((q0 >> 8) & 0x00030000u)) - c1025h) * dl2);
        b1a[g * 2u + 0u] = as_int((as_half2(0x64006400u | (q1 & 3u) | ((q1 & 0x300u) << 8)) - c1025h) * dl2);
        b1a[g * 2u + 1u] = as_int((as_half2(0x64006400u | ((q1 >> 16) & 3u) | ((q1 >> 8) & 0x00030000u)) - c1025h) * dl2);
    }
    *b0_out = (int8)(b0a[0], b0a[1], b0a[2], b0a[3], b0a[4], b0a[5], b0a[6], b0a[7]);
    *b1_out = (int8)(b1a[0], b1a[1], b1a[2], b1a[3], b1a[4], b1a[5], b1a[6], b1a[7]);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_rco_lm_q2_screen_m16(
    __global const ulong * restrict desc
) {
    __global float *cand_vals    = (__global float *)desc[0];
    __global uint *cand_ids      = (__global uint *)desc[1];
    __global const ushort *x_f16 = (__global const ushort *)desc[2];
    __global const uchar *w_q2   = (__global const uchar *)desc[3];
    uint vocab_size              = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                       = (uint)(desc[4] >> 32);
    uint grid_x                  = (uint)(desc[5] & 0xFFFFFFFFul);
    uint M                       = (uint)(desc[5] >> 32);

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local float s_tile[4 * 256]; // 4,096 B

    uint v_tiles = vocab_size >> 4;
    uint nb_tot  = K >> 8;
    int xb       = (int)(K * 2u);
    int m_i      = (int)M;
    ulong row_tile_bytes = (ulong)nb_tot * Q2_TILE_BYTES;

    uint n_base  = wg * 512u;
    uint nt0_raw = (n_base >> 4) + sg;
    uint nt1_raw = ((n_base + 256u) >> 4) + sg;
    uint nt0     = min(nt0_raw, v_tiles - 1u);
    uint nt1     = min(nt1_raw, v_tiles - 1u);

    __global const uchar *wt0 = w_q2 + (ulong)nt0 * row_tile_bytes;
    __global const uchar *wt1 = w_q2 + (ulong)nt1 * row_tile_bytes;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

    #define DPAS_Q2_SUB(KX, W0A, W1A, DLA, W0B, W1B, DLB) do { \
        ushort _ab0[16], _ab1[16]; \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), 0), _ab0); \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), 8), _ab1); \
        short8 _x0l = as_short8(vload8(0, &_ab0[0])); \
        short8 _x0h = as_short8(vload8(0, &_ab0[8])); \
        short8 _x1l = as_short8(vload8(0, &_ab1[0])); \
        short8 _x1h = as_short8(vload8(0, &_ab1[8])); \
        int8 _b0, _b1; \
        q2_unpack_pair32((W0A), (W1A), (DLA), &_b0, &_b1); \
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(_x0l, _b0, c00); \
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(_x1l, _b0, c01); \
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(_x0h, _b1, c00); \
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(_x1h, _b1, c01); \
        q2_unpack_pair32((W0B), (W1B), (DLB), &_b0, &_b1); \
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(_x0l, _b0, c10); \
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(_x1l, _b0, c11); \
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(_x0h, _b1, c10); \
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(_x1h, _b1, c11); \
    } while (0)

    __global const uint *wp0_cur = (__global const uint *)wt0;
    __global const uint *wp1_cur = (__global const uint *)wt1;
    uint4 dv0 = intel_sub_group_block_read4(wp0_cur);
    uint4 dv1 = intel_sub_group_block_read4(wp1_cur);

    __attribute__((opencl_unroll_hint(1)))
    for (uint nb = 0u; nb < nb_tot; ++nb) {
        int kx_base = (int)(nb << 8);
        uint2 q0_cur = intel_sub_group_block_read2(wp0_cur + 4u * 16u);
        uint2 q1_cur = intel_sub_group_block_read2(wp1_cur + 4u * 16u);
        uint2 q0_nxt = intel_sub_group_block_read2(wp0_cur + 6u * 16u);
        uint2 q1_nxt = intel_sub_group_block_read2(wp1_cur + 6u * 16u);

        __global const uint *wp0_next = (__global const uint *)(wt0 + (ulong)(nb + 1u) * Q2_TILE_BYTES);
        __global const uint *wp1_next = (__global const uint *)(wt1 + (ulong)(nb + 1u) * Q2_TILE_BYTES);
        uint4 dv0_next = dv0, dv1_next = dv1;

        __attribute__((opencl_unroll_hint(1)))
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint2 q0_f = q0_nxt, q1_f = q1_nxt;
            if (ib + 2u < 8u) {
                ulong qoff = (ulong)(4u + (ib + 2u) * 2u) * 16ul;
                q0_f = intel_sub_group_block_read2(wp0_cur + qoff);
                q1_f = intel_sub_group_block_read2(wp1_cur + qoff);
            } else if (ib == 6u && nb + 1u < nb_tot) {
                dv0_next = intel_sub_group_block_read4(wp0_next);
                dv1_next = intel_sub_group_block_read4(wp1_next);
            }
            uint d0w = (ib < 4u) ? ((ib < 2u) ? dv0.s0 : dv0.s1) : ((ib < 6u) ? dv0.s2 : dv0.s3);
            uint d1w = (ib < 4u) ? ((ib < 2u) ? dv1.s0 : dv1.s1) : ((ib < 6u) ? dv1.s2 : dv1.s3);
            half dl0 = as_half((ushort)((ib & 1u) ? (d0w >> 16) : (d0w & 0xFFFFu)));
            half dl1 = as_half((ushort)((ib & 1u) ? (d1w >> 16) : (d1w & 0xFFFFu)));
            DPAS_Q2_SUB(kx_base + (int)(ib * 32u), q0_cur.s0, q0_cur.s1, dl0, q1_cur.s0, q1_cur.s1, dl1);
            q0_cur = q0_nxt; q1_cur = q1_nxt;
            q0_nxt = q0_f;   q1_nxt = q1_f;
        }
        wp0_cur = wp0_next; wp1_cur = wp1_next;
        dv0 = dv0_next;     dv1 = dv1_next;
    }
    #undef DPAS_Q2_SUB

    // Emit exact top-4 `(val, id)` per WG per row in 4-row chunks using ALL 16 SGs (4 SGs/row, 0 scratch!).
    uint row_g = sg >> 2;
    uint sub_g = sg & 3u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        uint r0 = chunk * 4u;
        if (r0 >= M) break;

        float t0 = -1.0e30f, t1 = -1.0e30f, t2 = -1.0e30f, t3 = -1.0e30f;
        uint  k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;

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
                uint c0 = s_beg +  0u + lane, c1 = s_beg + 16u + lane;
                uint c2 = s_beg + 32u + lane, c3 = s_beg + 48u + lane;
                float l0 = (c0 < s_end) ? s_tile[row_off + c0] : -1.0e30f;
                float l1 = (c1 < s_end) ? s_tile[row_off + c1] : -1.0e30f;
                float l2 = (c2 < s_end) ? s_tile[row_off + c2] : -1.0e30f;
                float l3 = (c3 < s_end) ? s_tile[row_off + c3] : -1.0e30f;
                uint  j0 = base_col + c0, j1 = base_col + c1, j2 = base_col + c2, j3 = base_col + c3;

                __attribute__((opencl_unroll_hint(1)))
                for (uint it = 0u; it < 4u; ++it) {
                    float bval = l0; uint bid = j0; uint bidx = 0u;
                    if (l1 > bval) { bval = l1; bid = j1; bidx = 1u; }
                    if (l2 > bval) { bval = l2; bid = j2; bidx = 2u; }
                    if (l3 > bval) { bval = l3; bid = j3; bidx = 3u; }
                    float mx = sub_group_reduce_max(bval);
                    if (mx <= t3) break;
                    uint wl = sub_group_reduce_min((bval == mx) ? lane : 16u);
                    uint wi = sub_group_broadcast(bid, wl);
                    if (lane == wl) {
                        if (bidx == 0u) l0 = -1.0e30f;
                        else if (bidx == 1u) l1 = -1.0e30f;
                        else if (bidx == 2u) l2 = -1.0e30f;
                        else l3 = -1.0e30f;
                    }
                    if (mx > t0) {
                        t3 = t2; k3 = k2; t2 = t1; k2 = k1; t1 = t0; k1 = k0; t0 = mx; k0 = wi;
                    } else if (mx > t1) {
                        t3 = t2; k3 = k2; t2 = t1; k2 = k1; t1 = mx; k1 = wi;
                    } else if (mx > t2) {
                        t3 = t2; k3 = k2; t2 = mx; k2 = wi;
                    } else {
                        t3 = mx; k3 = wi;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        __local float *s_mv = s_tile;
        __local uint  *s_mi = (__local uint *)(s_tile + 256u);
        if (lane == 0u) {
            uint m_off = (row_g * 4u + sub_g) * 4u;
            s_mv[m_off + 0u] = t0; s_mi[m_off + 0u] = k0;
            s_mv[m_off + 1u] = t1; s_mi[m_off + 1u] = k1;
            s_mv[m_off + 2u] = t2; s_mi[m_off + 2u] = k2;
            s_mv[m_off + 3u] = t3; s_mi[m_off + 3u] = k3;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sub_g == 0u && (r0 + row_g) < M) {
            uint r = r0 + row_g;
            float v = s_mv[row_g * 16u + lane];
            uint  id = s_mi[row_g * 16u + lane];
            __attribute__((opencl_unroll_hint(1)))
            for (uint k = 0u; k < 4u; ++k) {
                float mx = sub_group_reduce_max(v);
                uint  wl = sub_group_reduce_min((v == mx) ? lane : 16u);
                uint  wi = sub_group_broadcast(id, wl);
                if (lane == 0u) {
                    ulong oidx = ((ulong)r * (ulong)grid_x + (ulong)wg) * 4ul + (ulong)k;
                    cand_vals[oidx] = mx;
                    cand_ids[oidx]  = wi;
                }
                if (lane == wl) v = -1.0e30f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
