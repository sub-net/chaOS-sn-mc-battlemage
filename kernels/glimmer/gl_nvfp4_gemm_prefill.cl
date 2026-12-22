/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Zero-Barrier Tile16x32 256-GRF Split-K 128x128x64 Prefill GEMM.
 *
 * Breakthrough `Tile16x32` prefill GEMM:
 *   - **ZERO `s_x` SLM! ZERO `s_w` SLM! ZERO WG BARRIERS IN THE ENTIRE K-LOOP!!**
 *   - **ONLY `1 KiB` SLM total** (`s_e2m1[256]`) -> maximum Xe2 occupancy + zero barrier stalls!
 *   - 16 SIMD16 SGs (`local = (256, 1, 1)`, `256-GRF`): 4 M-SGs (32 rows) x 4 N-SGs (2 N-tiles = 32 cols)
 *   - Hardware `intel_sub_group_block_read8` (512 B contiguous bursts) + `intel_sub_group_2d_block_read`
 *     with 2-stage software pipelining directly into XMX DPAS!
 *
 * Constraints: `N % 16 == 0`, `K / split_k` multiple of 64, `x_f16` 64-byte aligned.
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
__kernel void gl_nvfp4_gemm_prefill(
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

    uint wg_m = get_group_id(0);
    uint wg_n = get_group_id(1);
    uint sk   = get_group_id(2);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local half2 s_e2m1[256];
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint sg_n    = sg & 3u; // 0..3 -> 2 N-tiles (32 cols) each
    uint sg_m    = sg >> 2; // 0..3 -> 32 rows each
    uint n_tiles = N >> 4;
    uint nt0_raw = wg_n * 8u + sg_n * 2u;
    uint nt1_raw = nt0_raw + 1u;
    if (nt0_raw >= n_tiles) return;
    bool nt1_ok  = (nt1_raw < n_tiles);
    uint nt1     = nt1_ok ? nt1_raw : nt0_raw;

    uint k64_tot    = K >> 6;
    uint k64_per_sk = k64_tot / split_k;
    uint k64_start  = sk * k64_per_sk;
    uint k64_end    = k64_start + k64_per_sk;

    int xb  = (int)(K * 2u);
    int m_i = (int)M;
    int my0 = (int)(wg_m * 128u + sg_m * 32u);

    __global const uint *wt0 = w_data   + (ulong)nt0_raw * (ulong)(K * 2u);
    __global const uint *wt1 = w_data   + (ulong)nt1     * (ulong)(K * 2u);
    __global const uint *st0 = w_scales + (ulong)nt0_raw * (ulong)(K >> 2);
    __global const uint *st1 = w_scales + (ulong)nt1     * (ulong)(K >> 2);

    uint8 pw0  = intel_sub_group_block_read8(wt0 + (ulong)(k64_start * 128u));
    uint8 pw1  = intel_sub_group_block_read8(wt1 + (ulong)(k64_start * 128u));
    uint  psc0 = intel_sub_group_block_read(st0 + (ulong)(k64_start * 16u));
    uint  psc1 = intel_sub_group_block_read(st1 + (ulong)(k64_start * 16u));

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
    float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
    float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint k64 = k64_start; k64 < k64_end; ++k64) {
        uint8 w0  = pw0, w1 = pw1;
        uint  sc0 = psc0, sc1 = psc1;

        if (k64 + 1u < k64_end) {
            uint nk = k64 + 1u;
            pw0  = intel_sub_group_block_read8(wt0 + (ulong)(nk * 128u));
            pw1  = intel_sub_group_block_read8(wt1 + (ulong)(nk * 128u));
            psc0 = intel_sub_group_block_read(st0 + (ulong)(nk * 16u));
            psc1 = intel_sub_group_block_read(st1 + (ulong)(nk * 16u));
        }

        #define RUN_K32(KX, W0L, W0H, W0L2, W0H2, W1L, W1H, W1L2, W1H2, S0A, S0B, S1A, S1B) do { \
            ushort _ab0[16], _ab1[16], _ab2[16], _ab3[16]; \
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), my0 +  0), _ab0); \
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), my0 +  8), _ab1); \
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), my0 + 16), _ab2); \
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), my0 + 24), _ab3); \
            half _hs0a = (half)ue4m3_to_f32(S0A), _hs1a = (half)ue4m3_to_f32(S1A); \
            int8 _b0a = unpack_u32x2_to_dpas_b((W0L), (W0H), (half2)(_hs0a, _hs0a), s_e2m1); \
            int8 _b1a = unpack_u32x2_to_dpas_b((W1L), (W1H), (half2)(_hs1a, _hs1a), s_e2m1); \
            short8 _a0 = as_short8(vload8(0, &_ab0[0])), _a1 = as_short8(vload8(0, &_ab1[0])); \
            short8 _a2 = as_short8(vload8(0, &_ab2[0])), _a3 = as_short8(vload8(0, &_ab3[0])); \
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b0a, c00); \
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b1a, c01); \
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b0a, c10); \
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b1a, c11); \
            c20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b0a, c20); \
            c21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b1a, c21); \
            c30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b0a, c30); \
            c31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b1a, c31); \
            half _hs0b = (half)ue4m3_to_f32(S0B), _hs1b = (half)ue4m3_to_f32(S1B); \
            int8 _b0b = unpack_u32x2_to_dpas_b((W0L2), (W0H2), (half2)(_hs0b, _hs0b), s_e2m1); \
            int8 _b1b = unpack_u32x2_to_dpas_b((W1L2), (W1H2), (half2)(_hs1b, _hs1b), s_e2m1); \
            _a0 = as_short8(vload8(0, &_ab0[8])); _a1 = as_short8(vload8(0, &_ab1[8])); \
            _a2 = as_short8(vload8(0, &_ab2[8])); _a3 = as_short8(vload8(0, &_ab3[8])); \
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b0b, c00); \
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0, _b1b, c01); \
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b0b, c10); \
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1, _b1b, c11); \
            c20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b0b, c20); \
            c21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2, _b1b, c21); \
            c30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b0b, c30); \
            c31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3, _b1b, c31); \
        } while (0)

        int kx0 = (int)(k64 << 6);
        RUN_K32(kx0,      w0.s0, w0.s1, w0.s2, w0.s3, w1.s0, w1.s1, w1.s2, w1.s3,
                sc0 & 0xFFu, (sc0 >> 8) & 0xFFu, sc1 & 0xFFu, (sc1 >> 8) & 0xFFu);
        RUN_K32(kx0 + 32, w0.s4, w0.s5, w0.s6, w0.s7, w1.s4, w1.s5, w1.s6, w1.s7,
                (sc0 >> 16) & 0xFFu, (sc0 >> 24) & 0xFFu, (sc1 >> 16) & 0xFFu, (sc1 >> 24) & 0xFFu);
        #undef RUN_K32
    }

    __global uint *out_sk = (__global uint *)(out_f32 + (ulong)sk * (ulong)M * (ulong)N);
    uint out_m0 = wg_m * 128u + sg_m * 32u;
    ulong out_c0 = (ulong)(nt0_raw * 16u);
    ulong out_c1 = (ulong)(nt1_raw * 16u);
    #define STORE_R(ROW_OFF, ACC0, ACC1, COMP) do { \
        uint _gm = out_m0 + (ROW_OFF); \
        if (_gm < M) { \
            ulong _ro = (ulong)_gm * (ulong)N; \
            intel_sub_group_block_write(out_sk + _ro + out_c0, as_uint((ACC0).COMP * w_s2)); \
            if (nt1_ok) intel_sub_group_block_write(out_sk + _ro + out_c1, as_uint((ACC1).COMP * w_s2)); \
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
