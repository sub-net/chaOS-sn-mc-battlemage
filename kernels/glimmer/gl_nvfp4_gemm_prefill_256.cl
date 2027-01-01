/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Zero-Barrier Tile16x32 256-GRF 128x256x32 Prefill GEMM.
 *
 * Breakthrough `Tile16x32` wide-N prefill GEMM (`w_gu`: `N = 39,936 = 156 x 256` -> 97.5% wave balance!):
 *   - **ZERO `s_x` SLM! ZERO `s_w` SLM! ZERO WG BARRIERS IN THE ENTIRE K-LOOP!!**
 *   - **ONLY `1 KiB` SLM total** (`s_e2m1[256]`) -> maximum Xe2 occupancy, zero barrier stalls!
 *   - 16 SIMD16 SGs (`local = (256, 1, 1)`, `256-GRF`): 4 M-SGs (32 rows) x 4 N-SGs (4 N-tiles = 64 cols)
 *   - Hardware `intel_sub_group_block_read4` (4 x 256 B contiguous) + `intel_sub_group_2d_block_read`
 *     with 2-stage software pipelining directly into 32 XMX DPAS ops/SG/iter!
 *
 * Constraints: `N % 256 == 0`, `(K / split_k) % 64 == 0`, `x_f16` 64-byte aligned.
 * Launch grid: groups_x = ceil(M / 128), groups_y = ceil(N / 256), groups_z = split_k, local = (256, 1, 1).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float ue4m3_to_f32(uint b) {
    uint mag = b & 0x7Fu;
    uint norm = (((mag >> 3) + 120u) << 23) | ((mag & 7u) << 20);
    float sub = (float)mag * (1.0f / 512.0f);
    return (mag < 8u) ? sub : ((mag == 0x7Fu) ? 0.0f : as_float(norm));
}

static inline half e2m1_1x_f16(uint nib) {
    uint m2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    return (half)(as_float(as_uint((float)m2) | ((nib & 8u) << 28)) * 0.5f);
}

static inline int8 unpack_u32x2_to_dpas_b(uint wlo, uint whi, half2 hsc, __local const half2 *lut) {
    return (int8)(
        as_int(lut[ wlo        & 0xFFu] * hsc),
        as_int(lut[(wlo >>  8) & 0xFFu] * hsc),
        as_int(lut[(wlo >> 16) & 0xFFu] * hsc),
        as_int(lut[(wlo >> 24) & 0xFFu] * hsc),
        as_int(lut[ whi        & 0xFFu] * hsc),
        as_int(lut[(whi >>  8) & 0xFFu] * hsc),
        as_int(lut[(whi >> 16) & 0xFFu] * hsc),
        as_int(lut[(whi >> 24) & 0xFFu] * hsc)
    );
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_nvfp4_gemm_prefill_256(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const ushort *x_f16  = (__global const ushort *)desc[1];
    __global const uint *w_data   = (__global const uint *)desc[2];
    __global const uint *w_scales = (__global const uint *)desc[3];
    uint M                        = (uint)(desc[4] & 0xFFFFFFFFul);
    uint N                        = (uint)(desc[4] >> 32);
    uint K                        = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                    = as_float((uint)(desc[5] >> 32));
    uint split_k                  = (uint)(desc[6] & 0xFFFFFFFFul);
    uint sk_cnt                   = (split_k > 1u) ? split_k : 1u;

    uint wg_m = get_group_id(0);
    uint wg_n = get_group_id(1);
    uint sk   = get_group_id(2);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local half2 s_e2m1[256];
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint sg_n = sg & 3u; // 0..3 -> 4 N-tiles (64 cols) each
    uint sg_m = sg >> 2; // 0..3 -> 32 rows each
    uint nt0  = wg_n * 16u + sg_n * 4u;

    int xb  = (int)(K * 2u);
    int m_i = (int)M;
    int my0 = (int)(wg_m * 128u + sg_m * 32u);

    ulong t_stride  = (ulong)(K * 2u);
    ulong st_stride = (ulong)(K >> 2);
    __global const uint *wt0 = w_data   + (ulong)(nt0 + 0u) * t_stride;
    __global const uint *wt1 = w_data   + (ulong)(nt0 + 1u) * t_stride;
    __global const uint *wt2 = w_data   + (ulong)(nt0 + 2u) * t_stride;
    __global const uint *wt3 = w_data   + (ulong)(nt0 + 3u) * t_stride;
    __global const uint *st0 = w_scales + (ulong)(nt0 + 0u) * st_stride;
    __global const uint *st1 = w_scales + (ulong)(nt0 + 1u) * st_stride;
    __global const uint *st2 = w_scales + (ulong)(nt0 + 2u) * st_stride;
    __global const uint *st3 = w_scales + (ulong)(nt0 + 3u) * st_stride;

    uint k64_tot    = K >> 6;
    uint k64_per_sk = k64_tot / sk_cnt;
    uint k64_start  = sk * k64_per_sk;
    uint k64_end    = k64_start + k64_per_sk;

    // Prologue: prefetch k=k64_start*64 + 0..31 (4 x 256 B) + k64_start scales (4 x 64 B).
    ulong p0_off  = (ulong)(k64_start * 128u);
    ulong p0_soff = (ulong)(k64_start * 16u);
    uint4 pw0 = intel_sub_group_block_read4(wt0 + p0_off);
    uint4 pw1 = intel_sub_group_block_read4(wt1 + p0_off);
    uint4 pw2 = intel_sub_group_block_read4(wt2 + p0_off);
    uint4 pw3 = intel_sub_group_block_read4(wt3 + p0_off);
    uint  sc0 = intel_sub_group_block_read(st0 + p0_soff);
    uint  sc1 = intel_sub_group_block_read(st1 + p0_soff);
    uint  sc2 = intel_sub_group_block_read(st2 + p0_soff);
    uint  sc3 = intel_sub_group_block_read(st3 + p0_soff);

    float8 c00=(float8)(0.0f), c01=(float8)(0.0f), c02=(float8)(0.0f), c03=(float8)(0.0f);
    float8 c10=(float8)(0.0f), c11=(float8)(0.0f), c12=(float8)(0.0f), c13=(float8)(0.0f);
    float8 c20=(float8)(0.0f), c21=(float8)(0.0f), c22=(float8)(0.0f), c23=(float8)(0.0f);
    float8 c30=(float8)(0.0f), c31=(float8)(0.0f), c32=(float8)(0.0f), c33=(float8)(0.0f);

    #define COMPUTE_K32(KX, W0, W1, W2, W3, SA0, SB0, SA1, SB1, SA2, SB2, SA3, SB3) do { \
        ushort _ab0[16], _ab1[16], _ab2[16], _ab3[16]; \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), my0 +  0), _ab0); \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), my0 +  8), _ab1); \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), my0 + 16), _ab2); \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), my0 + 24), _ab3); \
        short8 _a0l = as_short8(vload8(0, &_ab0[0])), _a1l = as_short8(vload8(0, &_ab1[0])); \
        short8 _a2l = as_short8(vload8(0, &_ab2[0])), _a3l = as_short8(vload8(0, &_ab3[0])); \
        short8 _a0h = as_short8(vload8(0, &_ab0[8])), _a1h = as_short8(vload8(0, &_ab1[8])); \
        short8 _a2h = as_short8(vload8(0, &_ab2[8])), _a3h = as_short8(vload8(0, &_ab3[8])); \
        { \
            half _sl = (half)ue4m3_to_f32(SA0), _sh = (half)ue4m3_to_f32(SB0); \
            int8 _bl = unpack_u32x2_to_dpas_b((W0).s0, (W0).s1, (half2)(_sl, _sl), s_e2m1); \
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0l, _bl, c00); \
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1l, _bl, c10); \
            c20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2l, _bl, c20); \
            c30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3l, _bl, c30); \
            int8 _bh = unpack_u32x2_to_dpas_b((W0).s2, (W0).s3, (half2)(_sh, _sh), s_e2m1); \
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0h, _bh, c00); \
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1h, _bh, c10); \
            c20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2h, _bh, c20); \
            c30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3h, _bh, c30); \
        } \
        { \
            half _sl = (half)ue4m3_to_f32(SA1), _sh = (half)ue4m3_to_f32(SB1); \
            int8 _bl = unpack_u32x2_to_dpas_b((W1).s0, (W1).s1, (half2)(_sl, _sl), s_e2m1); \
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0l, _bl, c01); \
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1l, _bl, c11); \
            c21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2l, _bl, c21); \
            c31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3l, _bl, c31); \
            int8 _bh = unpack_u32x2_to_dpas_b((W1).s2, (W1).s3, (half2)(_sh, _sh), s_e2m1); \
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0h, _bh, c01); \
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1h, _bh, c11); \
            c21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2h, _bh, c21); \
            c31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3h, _bh, c31); \
        } \
        { \
            half _sl = (half)ue4m3_to_f32(SA2), _sh = (half)ue4m3_to_f32(SB2); \
            int8 _bl = unpack_u32x2_to_dpas_b((W2).s0, (W2).s1, (half2)(_sl, _sl), s_e2m1); \
            c02 = intel_sub_group_f16_f16_matrix_mad_k16(_a0l, _bl, c02); \
            c12 = intel_sub_group_f16_f16_matrix_mad_k16(_a1l, _bl, c12); \
            c22 = intel_sub_group_f16_f16_matrix_mad_k16(_a2l, _bl, c22); \
            c32 = intel_sub_group_f16_f16_matrix_mad_k16(_a3l, _bl, c32); \
            int8 _bh = unpack_u32x2_to_dpas_b((W2).s2, (W2).s3, (half2)(_sh, _sh), s_e2m1); \
            c02 = intel_sub_group_f16_f16_matrix_mad_k16(_a0h, _bh, c02); \
            c12 = intel_sub_group_f16_f16_matrix_mad_k16(_a1h, _bh, c12); \
            c22 = intel_sub_group_f16_f16_matrix_mad_k16(_a2h, _bh, c22); \
            c32 = intel_sub_group_f16_f16_matrix_mad_k16(_a3h, _bh, c32); \
        } \
        { \
            half _sl = (half)ue4m3_to_f32(SA3), _sh = (half)ue4m3_to_f32(SB3); \
            int8 _bl = unpack_u32x2_to_dpas_b((W3).s0, (W3).s1, (half2)(_sl, _sl), s_e2m1); \
            c03 = intel_sub_group_f16_f16_matrix_mad_k16(_a0l, _bl, c03); \
            c13 = intel_sub_group_f16_f16_matrix_mad_k16(_a1l, _bl, c13); \
            c23 = intel_sub_group_f16_f16_matrix_mad_k16(_a2l, _bl, c23); \
            c33 = intel_sub_group_f16_f16_matrix_mad_k16(_a3l, _bl, c33); \
            int8 _bh = unpack_u32x2_to_dpas_b((W3).s2, (W3).s3, (half2)(_sh, _sh), s_e2m1); \
            c03 = intel_sub_group_f16_f16_matrix_mad_k16(_a0h, _bh, c03); \
            c13 = intel_sub_group_f16_f16_matrix_mad_k16(_a1h, _bh, c13); \
            c23 = intel_sub_group_f16_f16_matrix_mad_k16(_a2h, _bh, c23); \
            c33 = intel_sub_group_f16_f16_matrix_mad_k16(_a3h, _bh, c33); \
        } \
    } while (0)

    __attribute__((opencl_unroll_hint(1)))
    for (uint k64 = k64_start; k64 < k64_end; ++k64) {
        // Half 0 (k64*64 + 0): prefetch Half 1 weights while computing Half 0 DPAS!
        uint4 w0 = pw0, w1 = pw1, w2 = pw2, w3 = pw3;
        ulong off1 = (ulong)(k64 * 128u + 64u);
        pw0 = intel_sub_group_block_read4(wt0 + off1);
        pw1 = intel_sub_group_block_read4(wt1 + off1);
        pw2 = intel_sub_group_block_read4(wt2 + off1);
        pw3 = intel_sub_group_block_read4(wt3 + off1);

        int kx0 = (int)(k64 << 6);
        COMPUTE_K32(kx0, w0, w1, w2, w3,
            sc0 & 0x7Fu, (sc0 >> 8) & 0x7Fu,
            sc1 & 0x7Fu, (sc1 >> 8) & 0x7Fu,
            sc2 & 0x7Fu, (sc2 >> 8) & 0x7Fu,
            sc3 & 0x7Fu, (sc3 >> 8) & 0x7Fu);

        // Half 1 (k64*64 + 32): prefetch next k64+1 Half 0 weights + scales while computing Half 1 DPAS!
        w0 = pw0; w1 = pw1; w2 = pw2; w3 = pw3;
        uint cur_sc0 = sc0, cur_sc1 = sc1, cur_sc2 = sc2, cur_sc3 = sc3;
        if (k64 + 1u < k64_end) {
            uint nk = k64 + 1u;
            ulong noff = (ulong)(nk * 128u);
            ulong nsoff = (ulong)(nk * 16u);
            pw0 = intel_sub_group_block_read4(wt0 + noff);
            pw1 = intel_sub_group_block_read4(wt1 + noff);
            pw2 = intel_sub_group_block_read4(wt2 + noff);
            pw3 = intel_sub_group_block_read4(wt3 + noff);
            sc0 = intel_sub_group_block_read(st0 + nsoff);
            sc1 = intel_sub_group_block_read(st1 + nsoff);
            sc2 = intel_sub_group_block_read(st2 + nsoff);
            sc3 = intel_sub_group_block_read(st3 + nsoff);
        }

        COMPUTE_K32(kx0 + 32, w0, w1, w2, w3,
            (cur_sc0 >> 16) & 0x7Fu, (cur_sc0 >> 24) & 0x7Fu,
            (cur_sc1 >> 16) & 0x7Fu, (cur_sc1 >> 24) & 0x7Fu,
            (cur_sc2 >> 16) & 0x7Fu, (cur_sc2 >> 24) & 0x7Fu,
            (cur_sc3 >> 16) & 0x7Fu, (cur_sc3 >> 24) & 0x7Fu);
    }
    #undef COMPUTE_K32

    __global uint *out_sk = (__global uint *)(out_f32 + (ulong)sk * (ulong)M * (ulong)N);
    uint out_m0 = wg_m * 128u + sg_m * 32u;
    ulong oc0   = (ulong)(nt0 * 16u);
    #define ST(R, A0, A1, A2, A3, C) do { \
        uint _gm = out_m0 + (R); \
        if (_gm < M) { \
            ulong base = (ulong)_gm * (ulong)N + oc0; \
            intel_sub_group_block_write(out_sk + base +  0ul, as_uint((A0).C * w_s2)); \
            intel_sub_group_block_write(out_sk + base + 16ul, as_uint((A1).C * w_s2)); \
            intel_sub_group_block_write(out_sk + base + 32ul, as_uint((A2).C * w_s2)); \
            intel_sub_group_block_write(out_sk + base + 48ul, as_uint((A3).C * w_s2)); \
        } \
    } while (0)
    #define ST8(B, A0, A1, A2, A3) \
        ST(B+0,A0,A1,A2,A3,s0); ST(B+1,A0,A1,A2,A3,s1); ST(B+2,A0,A1,A2,A3,s2); ST(B+3,A0,A1,A2,A3,s3); \
        ST(B+4,A0,A1,A2,A3,s4); ST(B+5,A0,A1,A2,A3,s5); ST(B+6,A0,A1,A2,A3,s6); ST(B+7,A0,A1,A2,A3,s7);
    ST8( 0u, c00, c01, c02, c03);
    ST8( 8u, c10, c11, c12, c13);
    ST8(16u, c20, c21, c22, c23);
    ST8(24u, c30, c31, c32, c33);
    #undef ST8
    #undef ST
}
