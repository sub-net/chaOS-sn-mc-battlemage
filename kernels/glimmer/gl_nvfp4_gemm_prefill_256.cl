/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) 256-GRF 2D-Block-Read 128x256x32 Prefill GEMM.
 *
 * Round 7 wide-N prefill GEMM for `w_gu` (`N = 39,936 = 156 x 256` -> 97.5% wave balance!):
 *   - **ZERO `s_x` SLM!** Hardware Xe2 2D block reads (`intel_sub_group_2d_block_read_16b_8r16x2c`)
 *     stream pre-packed `X_f16` straight from L1 cache (`25 KiB -> 17 KiB` SLM, zero FP32->FP16 in WGs!)
 *   - Software-pipelined `uint2` weight prefetch overlaps GDDR6 latency behind 32 DPAS/SG/barrier!
 *   - `17 KiB` SLM (`s_w[16*256]` XOR-swizzled VNNI = 16 KiB + `s_e2m1[256]` = 1 KiB), `256-GRF`, `0` spill
 *
 * Launch grid: groups_x = ceil(M / 128), groups_y = ceil(N / 256), groups_z = 1, local = (256, 1, 1).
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

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_nvfp4_gemm_prefill_256(
    __global const ulong * restrict desc
) {
    __global float *out_f32        = (__global float *)desc[0];
    __global const ushort *x_f16   = (__global const ushort *)desc[1];
    __global const uint *w_data    = (__global const uint *)desc[2];
    __global const uchar *w_scales = (__global const uchar *)desc[3];
    uint M                         = (uint)(desc[4] & 0xFFFFFFFFul);
    uint N                         = (uint)(desc[4] >> 32);
    uint K                         = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                     = as_float((uint)(desc[5] >> 32));

    uint wg_m = get_group_id(0);
    uint wg_n = get_group_id(1);
    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint tid  = sg * 16u + lane;

    uint m_base = wg_m * 128u;
    uint n_base = wg_n * 256u;
    uint sg_n   = sg & 3u;
    uint sg_m   = sg >> 2;

    __local uint  s_w[16 * 256]; // 16 KiB
    __local half2 s_e2m1[256];   //  1 KiB -> 17 KiB total (NO s_x!)
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 c00=(float8)(0.0f), c01=(float8)(0.0f), c02=(float8)(0.0f), c03=(float8)(0.0f);
    float8 c10=(float8)(0.0f), c11=(float8)(0.0f), c12=(float8)(0.0f), c13=(float8)(0.0f);
    float8 c20=(float8)(0.0f), c21=(float8)(0.0f), c22=(float8)(0.0f), c23=(float8)(0.0f);
    float8 c30=(float8)(0.0f), c31=(float8)(0.0f), c32=(float8)(0.0f), c33=(float8)(0.0f);

    uint k_u32_stride = K >> 3;
    uint k_sc_stride  = K >> 4;
    int xb            = (int)(K * 2u);
    int m_i           = (int)M;

    uint wn_sub = tid >> 1;
    uint wb_loc = tid & 1u;
    uint swz    = wb_loc << 4;
    uint kp0    = wb_loc * 8u;

    uint gn0_raw = n_base + wn_sub;
    uint gn1_raw = n_base + 128u + wn_sub;
    bool n0_ok   = (gn0_raw < N);
    bool n1_ok   = (gn1_raw < N);
    uint gn0     = min(gn0_raw, N - 1u);
    uint gn1     = min(gn1_raw, N - 1u);

    __global const uint  *w_ptr0  = w_data   + (ulong)gn0 * (ulong)k_u32_stride;
    __global const uint  *w_ptr1  = w_data   + (ulong)gn1 * (ulong)k_u32_stride;
    __global const uchar *sc_ptr0 = w_scales + (ulong)gn0 * (ulong)k_sc_stride;
    __global const uchar *sc_ptr1 = w_scales + (ulong)gn1 * (ulong)k_sc_stride;
    uint wcol0 = wn_sub ^ swz;
    uint wcol1 = (128u + wn_sub) ^ swz;

    int  my0     = (int)(m_base + sg_m * 32u);
    uint sn_col0 = sg_n * 64u + lane;

    // Prologue: prefetch k0=0 weight tiles.
    uint2 pw0 = vload2(wb_loc, w_ptr0);
    uint2 pw1 = vload2(wb_loc, w_ptr1);
    uint  ps0 = n0_ok ? (uint)sc_ptr0[wb_loc] : 0u;
    uint  ps1 = n1_ok ? (uint)sc_ptr1[wb_loc] : 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        half  sc0  = (half)ue4m3_to_f32(ps0);
        half2 sc20 = (half2)(sc0, sc0);
        s_w[(kp0 + 0u) * 256u + wcol0] = as_uint(s_e2m1[ pw0.s0        & 0xFFu] * sc20);
        s_w[(kp0 + 1u) * 256u + wcol0] = as_uint(s_e2m1[(pw0.s0 >>  8) & 0xFFu] * sc20);
        s_w[(kp0 + 2u) * 256u + wcol0] = as_uint(s_e2m1[(pw0.s0 >> 16) & 0xFFu] * sc20);
        s_w[(kp0 + 3u) * 256u + wcol0] = as_uint(s_e2m1[(pw0.s0 >> 24) & 0xFFu] * sc20);
        s_w[(kp0 + 4u) * 256u + wcol0] = as_uint(s_e2m1[ pw0.s1        & 0xFFu] * sc20);
        s_w[(kp0 + 5u) * 256u + wcol0] = as_uint(s_e2m1[(pw0.s1 >>  8) & 0xFFu] * sc20);
        s_w[(kp0 + 6u) * 256u + wcol0] = as_uint(s_e2m1[(pw0.s1 >> 16) & 0xFFu] * sc20);
        s_w[(kp0 + 7u) * 256u + wcol0] = as_uint(s_e2m1[(pw0.s1 >> 24) & 0xFFu] * sc20);

        half  sc1  = (half)ue4m3_to_f32(ps1);
        half2 sc21 = (half2)(sc1, sc1);
        s_w[(kp0 + 0u) * 256u + wcol1] = as_uint(s_e2m1[ pw1.s0        & 0xFFu] * sc21);
        s_w[(kp0 + 1u) * 256u + wcol1] = as_uint(s_e2m1[(pw1.s0 >>  8) & 0xFFu] * sc21);
        s_w[(kp0 + 2u) * 256u + wcol1] = as_uint(s_e2m1[(pw1.s0 >> 16) & 0xFFu] * sc21);
        s_w[(kp0 + 3u) * 256u + wcol1] = as_uint(s_e2m1[(pw1.s0 >> 24) & 0xFFu] * sc21);
        s_w[(kp0 + 4u) * 256u + wcol1] = as_uint(s_e2m1[ pw1.s1        & 0xFFu] * sc21);
        s_w[(kp0 + 5u) * 256u + wcol1] = as_uint(s_e2m1[(pw1.s1 >>  8) & 0xFFu] * sc21);
        s_w[(kp0 + 6u) * 256u + wcol1] = as_uint(s_e2m1[(pw1.s1 >> 16) & 0xFFu] * sc21);
        s_w[(kp0 + 7u) * 256u + wcol1] = as_uint(s_e2m1[(pw1.s1 >> 24) & 0xFFu] * sc21);

        barrier(CLK_LOCAL_MEM_FENCE);

        // Software-pipeline next K=32 GDDR6 weights behind 32 XMX DPAS instructions!
        if (k0 + 32u < K) {
            uint nblk = ((k0 + 32u) >> 4) + wb_loc;
            pw0 = vload2(nblk, w_ptr0);
            pw1 = vload2(nblk, w_ptr1);
            ps0 = n0_ok ? (uint)sc_ptr0[nblk] : 0u;
            ps1 = n1_ok ? (uint)sc_ptr1[nblk] : 0u;
        }

        int kx = (int)k0;
        ushort ab0[16], ab1[16], ab2[16], ab3[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, my0 +  0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, my0 +  8), ab1);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, my0 + 16), ab2);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, my0 + 24), ab3);

        #define STEP_K16(KS_VAL, AB_IDX) do { \
            uint _kp = (KS_VAL) >> 1; \
            uint _kswz = (KS_VAL); \
            uint _c0 = (sn_col0 +  0u) ^ _kswz; \
            uint _c1 = (sn_col0 + 16u) ^ _kswz; \
            uint _c2 = (sn_col0 + 32u) ^ _kswz; \
            uint _c3 = (sn_col0 + 48u) ^ _kswz; \
            int8 _b0 = (int8)( \
                (int)s_w[(_kp+0u)*256u+_c0], (int)s_w[(_kp+1u)*256u+_c0], \
                (int)s_w[(_kp+2u)*256u+_c0], (int)s_w[(_kp+3u)*256u+_c0], \
                (int)s_w[(_kp+4u)*256u+_c0], (int)s_w[(_kp+5u)*256u+_c0], \
                (int)s_w[(_kp+6u)*256u+_c0], (int)s_w[(_kp+7u)*256u+_c0]); \
            int8 _b1 = (int8)( \
                (int)s_w[(_kp+0u)*256u+_c1], (int)s_w[(_kp+1u)*256u+_c1], \
                (int)s_w[(_kp+2u)*256u+_c1], (int)s_w[(_kp+3u)*256u+_c1], \
                (int)s_w[(_kp+4u)*256u+_c1], (int)s_w[(_kp+5u)*256u+_c1], \
                (int)s_w[(_kp+6u)*256u+_c1], (int)s_w[(_kp+7u)*256u+_c1]); \
            int8 _b2 = (int8)( \
                (int)s_w[(_kp+0u)*256u+_c2], (int)s_w[(_kp+1u)*256u+_c2], \
                (int)s_w[(_kp+2u)*256u+_c2], (int)s_w[(_kp+3u)*256u+_c2], \
                (int)s_w[(_kp+4u)*256u+_c2], (int)s_w[(_kp+5u)*256u+_c2], \
                (int)s_w[(_kp+6u)*256u+_c2], (int)s_w[(_kp+7u)*256u+_c2]); \
            int8 _b3 = (int8)( \
                (int)s_w[(_kp+0u)*256u+_c3], (int)s_w[(_kp+1u)*256u+_c3], \
                (int)s_w[(_kp+2u)*256u+_c3], (int)s_w[(_kp+3u)*256u+_c3], \
                (int)s_w[(_kp+4u)*256u+_c3], (int)s_w[(_kp+5u)*256u+_c3], \
                (int)s_w[(_kp+6u)*256u+_c3], (int)s_w[(_kp+7u)*256u+_c3]); \
            short8 _a0 = as_short8(vload8(0, &ab0[AB_IDX])); \
            short8 _a1 = as_short8(vload8(0, &ab1[AB_IDX])); \
            short8 _a2 = as_short8(vload8(0, &ab2[AB_IDX])); \
            short8 _a3 = as_short8(vload8(0, &ab3[AB_IDX])); \
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b0, c00); \
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b1, c01); \
            c02 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b2, c02); \
            c03 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b3, c03); \
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b0, c10); \
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b1, c11); \
            c12 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b2, c12); \
            c13 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b3, c13); \
            c20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b0, c20); \
            c21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b1, c21); \
            c22 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b2, c22); \
            c23 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b3, c23); \
            c30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b0, c30); \
            c31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b1, c31); \
            c32 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b2, c32); \
            c33 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b3, c33); \
        } while (0)

        STEP_K16( 0u, 0);
        STEP_K16(16u, 8);
        #undef STEP_K16

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    uint out_m0 = m_base + sg_m * 32u;
    uint oc0 = n_base + sg_n * 64u + lane;
    #define ST(R, A0, A1, A2, A3, C) do { \
        uint _gm = out_m0 + (R); \
        if (_gm < M) { \
            ulong base = (ulong)_gm * (ulong)N; \
            if (oc0 +  0u < N) out_f32[base + oc0 +  0u] = (A0).C * w_s2; \
            if (oc0 + 16u < N) out_f32[base + oc0 + 16u] = (A1).C * w_s2; \
            if (oc0 + 32u < N) out_f32[base + oc0 + 32u] = (A2).C * w_s2; \
            if (oc0 + 48u < N) out_f32[base + oc0 + 48u] = (A3).C * w_s2; \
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
