/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) 256-GRF 2D-Block-Read Split-K 128x128x64 Prefill GEMM.
 *
 * Round 7 high-TFLOPS prefill GEMM (`w_qkvg`, `w_o` sk2, `w_down` sk3):
 *   - Macro-tile: **128M x 128N x 64K** (`K_TILE` doubled 32 -> 64 = **HALF the barriers!**)
 *   - **ZERO `s_x` SLM!** Hardware Xe2 2D block reads (`intel_sub_group_2d_block_read_16b_8r16x2c`)
 *     stream pre-packed `X_f16` straight from L1 cache (eliminates 8 KiB SLM + FP32->FP16 in WGs!)
 *   - Software-pipelined `uint4` weight bursts (`vload4`) overlap GDDR6 latency behind 32 DPAS ops/iter!
 *   - `17 KiB` SLM (`s_w[32*128]` XOR-swizzled VNNI = 16 KiB + `s_e2m1[256]` = 1 KiB), `256-GRF`, `0` spill
 *
 * Constraints: `K / split_k` multiple of 64, `x_f16` 64-byte aligned, `K * 2 % 64 == 0`.
 * Launch grid: groups_x = ceil(M / 128), groups_y = ceil(N / 128), groups_z = split_k, local = (256, 1, 1).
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
__kernel void gl_nvfp4_gemm_prefill(
    __global const ulong * restrict desc
) {
    __global float *out_f32         = (__global float *)desc[0];
    __global const ushort *x_f16    = (__global const ushort *)desc[1];
    __global const uint *w_data     = (__global const uint *)desc[2];
    __global const ushort *w_scales = (__global const ushort *)desc[3];
    uint M                          = (uint)(desc[4] & 0xFFFFFFFFul);
    uint N                          = (uint)(desc[4] >> 32);
    uint K                          = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                      = as_float((uint)(desc[5] >> 32));
    uint split_k                    = (uint)(desc[6] & 0xFFFFFFFFul);

    uint wg_m = get_group_id(0);
    uint wg_n = get_group_id(1);
    uint sk   = get_group_id(2);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    uint k_per_sk = K / split_k;
    uint k_start  = sk * k_per_sk;
    uint k_end    = k_start + k_per_sk;

    uint m_base = wg_m * 128u;
    uint n_base = wg_n * 128u;
    uint sg_n   = sg & 3u;
    uint sg_m   = sg >> 2;

    __local uint  s_w[32 * 128]; // 16 KiB XOR-swizzled VNNI (K=64)
    __local half2 s_e2m1[256];   //  1 KiB
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
    float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
    float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

    uint k_u32_stride = K >> 3;
    uint k_u16_sc     = K >> 5;
    int xb            = (int)(K * 2u);
    int m_i           = (int)M;

    uint wn_loc = tid >> 1;   // 0..127
    uint wb_loc = tid & 1u;   // 0..1 -> 0: K[0..31], 1: K[32..63]
    uint swz    = wb_loc << 4;
    uint wcol   = wn_loc ^ swz;
    uint kp0    = wb_loc * 16u;

    uint gn_raw = n_base + wn_loc;
    uint gn     = min(gn_raw, N - 1u);
    bool n_ok   = (gn_raw < N);
    __global const uint   *w_row_ptr  = w_data + (ulong)gn * (ulong)k_u32_stride;
    __global const ushort *sc_row_ptr = w_scales + (ulong)gn * (ulong)k_u16_sc;

    int  my0     = (int)(m_base + sg_m * 32u);
    uint sn_col0 = sg_n * 32u + lane;
    uint sn_col1 = sn_col0 + 16u;

    // Prologue: prefetch first K=64 weights + scales.
    uint  p_idx = (k_start >> 5) + wb_loc;
    uint4 pw    = vload4(p_idx, w_row_ptr);
    uint  psc   = n_ok ? (uint)sc_row_ptr[p_idx] : 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        half sc_lo   = (half)ue4m3_to_f32(psc & 0xFFu);
        half sc_hi   = (half)ue4m3_to_f32(psc >> 8);
        half2 sc2_lo = (half2)(sc_lo, sc_lo);
        half2 sc2_hi = (half2)(sc_hi, sc_hi);

        uint w0 = pw.s0, w1 = pw.s1, w2 = pw.s2, w3 = pw.s3;
        s_w[(kp0 +  0u) * 128u + wcol] = as_uint(s_e2m1[ w0        & 0xFFu] * sc2_lo);
        s_w[(kp0 +  1u) * 128u + wcol] = as_uint(s_e2m1[(w0 >>  8) & 0xFFu] * sc2_lo);
        s_w[(kp0 +  2u) * 128u + wcol] = as_uint(s_e2m1[(w0 >> 16) & 0xFFu] * sc2_lo);
        s_w[(kp0 +  3u) * 128u + wcol] = as_uint(s_e2m1[(w0 >> 24) & 0xFFu] * sc2_lo);
        s_w[(kp0 +  4u) * 128u + wcol] = as_uint(s_e2m1[ w1        & 0xFFu] * sc2_lo);
        s_w[(kp0 +  5u) * 128u + wcol] = as_uint(s_e2m1[(w1 >>  8) & 0xFFu] * sc2_lo);
        s_w[(kp0 +  6u) * 128u + wcol] = as_uint(s_e2m1[(w1 >> 16) & 0xFFu] * sc2_lo);
        s_w[(kp0 +  7u) * 128u + wcol] = as_uint(s_e2m1[(w1 >> 24) & 0xFFu] * sc2_lo);

        s_w[(kp0 +  8u) * 128u + wcol] = as_uint(s_e2m1[ w2        & 0xFFu] * sc2_hi);
        s_w[(kp0 +  9u) * 128u + wcol] = as_uint(s_e2m1[(w2 >>  8) & 0xFFu] * sc2_hi);
        s_w[(kp0 + 10u) * 128u + wcol] = as_uint(s_e2m1[(w2 >> 16) & 0xFFu] * sc2_hi);
        s_w[(kp0 + 11u) * 128u + wcol] = as_uint(s_e2m1[(w2 >> 24) & 0xFFu] * sc2_hi);
        s_w[(kp0 + 12u) * 128u + wcol] = as_uint(s_e2m1[ w3        & 0xFFu] * sc2_hi);
        s_w[(kp0 + 13u) * 128u + wcol] = as_uint(s_e2m1[(w3 >>  8) & 0xFFu] * sc2_hi);
        s_w[(kp0 + 14u) * 128u + wcol] = as_uint(s_e2m1[(w3 >> 16) & 0xFFu] * sc2_hi);
        s_w[(kp0 + 15u) * 128u + wcol] = as_uint(s_e2m1[(w3 >> 24) & 0xFFu] * sc2_hi);

        barrier(CLK_LOCAL_MEM_FENCE);

        // Software-pipeline next K=64 GDDR6 weight load behind 32 DPAS instructions!
        if (k0 + 64u < k_end) {
            uint n_idx = ((k0 + 64u) >> 5) + wb_loc;
            pw  = vload4(n_idx, w_row_ptr);
            psc = n_ok ? (uint)sc_row_ptr[n_idx] : 0u;
        }

        #pragma unroll
        for (uint kh = 0u; kh < 64u; kh += 32u) {
            int kx = (int)(k0 + kh);
            ushort ab0[16], ab1[16], ab2[16], ab3[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, my0 +  0), ab0);
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, my0 +  8), ab1);
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, my0 + 16), ab2);
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx, my0 + 24), ab3);

            uint kswz = (kh >> 1); // kh=0 -> 0, kh=32 -> 16
            uint rc0  = sn_col0 ^ kswz;
            uint rc1  = sn_col1 ^ kswz;

            #define STEP_K16(KP_OFF, AB_IDX) do { \
                uint _kp = (kh >> 1) + (KP_OFF); \
                int8 _b0 = (int8)( \
                    (int)s_w[(_kp + 0u) * 128u + rc0], (int)s_w[(_kp + 1u) * 128u + rc0], \
                    (int)s_w[(_kp + 2u) * 128u + rc0], (int)s_w[(_kp + 3u) * 128u + rc0], \
                    (int)s_w[(_kp + 4u) * 128u + rc0], (int)s_w[(_kp + 5u) * 128u + rc0], \
                    (int)s_w[(_kp + 6u) * 128u + rc0], (int)s_w[(_kp + 7u) * 128u + rc0]); \
                int8 _b1 = (int8)( \
                    (int)s_w[(_kp + 0u) * 128u + rc1], (int)s_w[(_kp + 1u) * 128u + rc1], \
                    (int)s_w[(_kp + 2u) * 128u + rc1], (int)s_w[(_kp + 3u) * 128u + rc1], \
                    (int)s_w[(_kp + 4u) * 128u + rc1], (int)s_w[(_kp + 5u) * 128u + rc1], \
                    (int)s_w[(_kp + 6u) * 128u + rc1], (int)s_w[(_kp + 7u) * 128u + rc1]); \
                short8 _a0 = as_short8(vload8(0, &ab0[AB_IDX])); \
                short8 _a1 = as_short8(vload8(0, &ab1[AB_IDX])); \
                short8 _a2 = as_short8(vload8(0, &ab2[AB_IDX])); \
                short8 _a3 = as_short8(vload8(0, &ab3[AB_IDX])); \
                c00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b0, c00); \
                c01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b1, c01); \
                c10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b0, c10); \
                c11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b1, c11); \
                c20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b0, c20); \
                c21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b1, c21); \
                c30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b0, c30); \
                c31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b1, c31); \
            } while (0)

            STEP_K16(0u, 0);
            STEP_K16(8u, 8);
            #undef STEP_K16
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __global float *out_sk = out_f32 + (ulong)sk * (ulong)M * (ulong)N;
    uint out_m0 = m_base + sg_m * 32u;
    uint out_c0 = n_base + sg_n * 32u + lane;
    uint out_c1 = out_c0 + 16u;
    #define STORE_R(ROW_OFF, ACC0, ACC1, COMP) do { \
        uint _gm = out_m0 + (ROW_OFF); \
        if (_gm < M) { \
            if (out_c0 < N) out_sk[(ulong)_gm * (ulong)N + (ulong)out_c0] = (ACC0).COMP * w_s2; \
            if (out_c1 < N) out_sk[(ulong)_gm * (ulong)N + (ulong)out_c1] = (ACC1).COMP * w_s2; \
        } \
    } while (0)
    #define STORE_8(BASE, ACC0, ACC1) do { \
        STORE_R((BASE) + 0u, ACC0, ACC1, s0); STORE_R((BASE) + 1u, ACC0, ACC1, s1); \
        STORE_R((BASE) + 2u, ACC0, ACC1, s2); STORE_R((BASE) + 3u, ACC0, ACC1, s3); \
        STORE_R((BASE) + 4u, ACC0, ACC1, s4); STORE_R((BASE) + 5u, ACC0, ACC1, s5); \
        STORE_R((BASE) + 6u, ACC0, ACC1, s6); STORE_R((BASE) + 7u, ACC0, ACC1, s7); \
    } while (0)
    STORE_8( 0u, c00, c01);
    STORE_8( 8u, c10, c11);
    STORE_8(16u, c20, c21);
    STORE_8(24u, c30, c31);
    #undef STORE_8
    #undef STORE_R
}
