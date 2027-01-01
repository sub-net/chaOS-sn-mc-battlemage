/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Zero-Barrier Tile16x32 256-GRF Fused Prefill Gate+Up+SwiGLU (FP16 Out).
 *
 * Eliminates the 40.9 MB/layer FP32 `GATE_UP` GDDR6 round-trip (20.45 MB write + 20.45 MB read),
 * 52 `gl_swiglu` dispatches, and 52 `PIPE_CONTROL` barriers per 128-token prefill chunk!
 *   - **ZERO `s_x` SLM! ZERO `s_w` SLM! ZERO WG BARRIERS IN THE ENTIRE K-LOOP!**
 *   - **1,024 B SLM total** (`s_e2m1[256]`; inline `ue4m3_to_f32` avoids SLM port contention on compute-bound 256-GRF DPAS!), `256-GRF`, `0` spills, `DPAS=True`.
 *   - 16 SIMD16 SGs (`local = (256, 1, 1)`): 4 M-SGs (32 rows) x 4 N-SGs (2 paired gate+up N-tiles = 32 out cols).
 *   - 156 WGs for `inter = 19,968` (`97.5%` wave balance on both 32-core B70 and 20-core B60), writes L2-hot
 *     FP16 `FFN_ACT[M, inter]` (`5.1 MB` << 18 MiB L2!) directly for `pf_down`!
 *
 * Constraints: `inter % 128 == 0`, `K % 64 == 0`, `x_f16` 64-byte aligned.
 * Launch grid: groups_x = ceil(M / 128), groups_y = ceil(inter / 128), groups_z = 1, local = (256, 1, 1).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: out_f16_ptr  (ushort [M, inter], FP16)
 *   desc[1]: x_f16_ptr    (ushort [M, K], FP16)
 *   desc[2]: w_data_ptr   (uint Tile16x32 [2*inter/16, K/32, 4, 16])
 *   desc[3]: w_scales_ptr (uint Tile16x32 [2*inter/16, K/64, 16])
 *   desc[4]: (ulong)M | ((ulong)inter << 32)
 *   desc[5]: (ulong)K | ((ulong)as_uint(w_s2) << 32)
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

static inline void store_pair_8(
    __global ushort *out_f16,
    uint M,
    uint inter,
    uint out_m0,
    ulong oc0,
    ulong oc1,
    float w_s2,
    float8 ga0,
    float8 ga1,
    float8 ua0,
    float8 ua1
) {
    float8 gv0 = ga0 * w_s2, uv0 = ua0 * w_s2;
    float8 gv1 = ga1 * w_s2, uv1 = ua1 * w_s2;
    ushort8 h0 = as_ushort8(convert_half8((gv0 / ((float8)(1.0f) + native_exp(-gv0))) * uv0));
    ushort8 h1 = as_ushort8(convert_half8((gv1 / ((float8)(1.0f) + native_exp(-gv1))) * uv1));
    uint gm;
    #define WB(R, C) gm = out_m0 + (R); if (gm < M) { ulong bo = (ulong)gm * (ulong)inter; intel_sub_group_block_write_us(out_f16 + bo + oc0, h0.C); intel_sub_group_block_write_us(out_f16 + bo + oc1, h1.C); }
    WB(0u, s0); WB(1u, s1); WB(2u, s2); WB(3u, s3);
    WB(4u, s4); WB(5u, s5); WB(6u, s6); WB(7u, s7);
    #undef WB
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_nvfp4_prefill_gate_up_swiglu(
    __global const ulong * restrict desc
) {
    __global ushort *out_f16      = (__global ushort *)desc[0];
    __global const ushort *x_f16  = (__global const ushort *)desc[1];
    __global const uint *w_data   = (__global const uint *)desc[2];
    __global const uint *w_scales = (__global const uint *)desc[3];
    uint M                        = (uint)(desc[4] & 0xFFFFFFFFul);
    uint inter                    = (uint)(desc[4] >> 32);
    uint K                        = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                    = as_float((uint)(desc[5] >> 32));

    uint wg_m = get_group_id(0);
    uint wg_n = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local half2 s_e2m1[256];
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint sg_n        = sg & 3u; // 0..3 -> 2 paired gate+up N-tiles (32 out cols) each
    uint sg_m        = sg >> 2; // 0..3 -> 32 rows each
    uint inter_tiles = inter >> 4;
    uint gt0         = wg_n * 8u + sg_n * 2u;
    if (gt0 >= inter_tiles) return;
    uint gt1         = gt0 + 1u;
    uint ut0         = gt0 + inter_tiles;
    uint ut1         = gt1 + inter_tiles;

    int xb  = (int)(K * 2u);
    int m_i = (int)M;
    int my0 = (int)(wg_m * 128u + sg_m * 32u);

    ulong t_stride  = (ulong)(K * 2u);
    ulong st_stride = (ulong)(K >> 2);
    __global const uint *wt0 = w_data   + (ulong)gt0 * t_stride;
    __global const uint *wt1 = w_data   + (ulong)gt1 * t_stride;
    __global const uint *wt2 = w_data   + (ulong)ut0 * t_stride;
    __global const uint *wt3 = w_data   + (ulong)ut1 * t_stride;
    __global const uint *st0 = w_scales + (ulong)gt0 * st_stride;
    __global const uint *st1 = w_scales + (ulong)gt1 * st_stride;
    __global const uint *st2 = w_scales + (ulong)ut0 * st_stride;
    __global const uint *st3 = w_scales + (ulong)ut1 * st_stride;

    uint k64_tot = K >> 6;

    uint4 pw0 = intel_sub_group_block_read4(wt0);
    uint4 pw1 = intel_sub_group_block_read4(wt1);
    uint4 pw2 = intel_sub_group_block_read4(wt2);
    uint4 pw3 = intel_sub_group_block_read4(wt3);
    uint  sc0 = intel_sub_group_block_read(st0);
    uint  sc1 = intel_sub_group_block_read(st1);
    uint  sc2 = intel_sub_group_block_read(st2);
    uint  sc3 = intel_sub_group_block_read(st3);

    float8 g00=(float8)(0.0f), g01=(float8)(0.0f), u00=(float8)(0.0f), u01=(float8)(0.0f);
    float8 g10=(float8)(0.0f), g11=(float8)(0.0f), u10=(float8)(0.0f), u11=(float8)(0.0f);
    float8 g20=(float8)(0.0f), g21=(float8)(0.0f), u20=(float8)(0.0f), u21=(float8)(0.0f);
    float8 g30=(float8)(0.0f), g31=(float8)(0.0f), u30=(float8)(0.0f), u31=(float8)(0.0f);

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
            g00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0l, _bl, g00); \
            g10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1l, _bl, g10); \
            g20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2l, _bl, g20); \
            g30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3l, _bl, g30); \
            int8 _bh = unpack_u32x2_to_dpas_b((W0).s2, (W0).s3, (half2)(_sh, _sh), s_e2m1); \
            g00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0h, _bh, g00); \
            g10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1h, _bh, g10); \
            g20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2h, _bh, g20); \
            g30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3h, _bh, g30); \
        } \
        { \
            half _sl = (half)ue4m3_to_f32(SA1), _sh = (half)ue4m3_to_f32(SB1); \
            int8 _bl = unpack_u32x2_to_dpas_b((W1).s0, (W1).s1, (half2)(_sl, _sl), s_e2m1); \
            g01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0l, _bl, g01); \
            g11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1l, _bl, g11); \
            g21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2l, _bl, g21); \
            g31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3l, _bl, g31); \
            int8 _bh = unpack_u32x2_to_dpas_b((W1).s2, (W1).s3, (half2)(_sh, _sh), s_e2m1); \
            g01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0h, _bh, g01); \
            g11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1h, _bh, g11); \
            g21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2h, _bh, g21); \
            g31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3h, _bh, g31); \
        } \
        { \
            half _sl = (half)ue4m3_to_f32(SA2), _sh = (half)ue4m3_to_f32(SB2); \
            int8 _bl = unpack_u32x2_to_dpas_b((W2).s0, (W2).s1, (half2)(_sl, _sl), s_e2m1); \
            u00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0l, _bl, u00); \
            u10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1l, _bl, u10); \
            u20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2l, _bl, u20); \
            u30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3l, _bl, u30); \
            int8 _bh = unpack_u32x2_to_dpas_b((W2).s2, (W2).s3, (half2)(_sh, _sh), s_e2m1); \
            u00 = intel_sub_group_f16_f16_matrix_mad_k16(_a0h, _bh, u00); \
            u10 = intel_sub_group_f16_f16_matrix_mad_k16(_a1h, _bh, u10); \
            u20 = intel_sub_group_f16_f16_matrix_mad_k16(_a2h, _bh, u20); \
            u30 = intel_sub_group_f16_f16_matrix_mad_k16(_a3h, _bh, u30); \
        } \
        { \
            half _sl = (half)ue4m3_to_f32(SA3), _sh = (half)ue4m3_to_f32(SB3); \
            int8 _bl = unpack_u32x2_to_dpas_b((W3).s0, (W3).s1, (half2)(_sl, _sl), s_e2m1); \
            u01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0l, _bl, u01); \
            u11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1l, _bl, u11); \
            u21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2l, _bl, u21); \
            u31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3l, _bl, u31); \
            int8 _bh = unpack_u32x2_to_dpas_b((W3).s2, (W3).s3, (half2)(_sh, _sh), s_e2m1); \
            u01 = intel_sub_group_f16_f16_matrix_mad_k16(_a0h, _bh, u01); \
            u11 = intel_sub_group_f16_f16_matrix_mad_k16(_a1h, _bh, u11); \
            u21 = intel_sub_group_f16_f16_matrix_mad_k16(_a2h, _bh, u21); \
            u31 = intel_sub_group_f16_f16_matrix_mad_k16(_a3h, _bh, u31); \
        } \
    } while (0)

    __attribute__((opencl_unroll_hint(1)))
    for (uint k64 = 0u; k64 < k64_tot; ++k64) {
        uint cur_sc0 = sc0, cur_sc1 = sc1, cur_sc2 = sc2, cur_sc3 = sc3;
        __attribute__((opencl_unroll_hint(1)))
        for (uint sub = 0u; sub < 2u; ++sub) {
            uint4 w0 = pw0, w1 = pw1, w2 = pw2, w3 = pw3;
            if (sub == 0u) {
                ulong off1 = (ulong)(k64 * 128u + 64u);
                pw0 = intel_sub_group_block_read4(wt0 + off1);
                pw1 = intel_sub_group_block_read4(wt1 + off1);
                pw2 = intel_sub_group_block_read4(wt2 + off1);
                pw3 = intel_sub_group_block_read4(wt3 + off1);
            } else if (k64 + 1u < k64_tot) {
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
            uint sh = sub * 16u;
            int kx = (int)((k64 << 6) + sub * 32u);
            COMPUTE_K32(kx, w0, w1, w2, w3,
                (cur_sc0 >> sh) & 0x7Fu, (cur_sc0 >> (sh + 8u)) & 0x7Fu,
                (cur_sc1 >> sh) & 0x7Fu, (cur_sc1 >> (sh + 8u)) & 0x7Fu,
                (cur_sc2 >> sh) & 0x7Fu, (cur_sc2 >> (sh + 8u)) & 0x7Fu,
                (cur_sc3 >> sh) & 0x7Fu, (cur_sc3 >> (sh + 8u)) & 0x7Fu);
        }
    }
    #undef COMPUTE_K32

    uint out_m0 = wg_m * 128u + sg_m * 32u;
    ulong oc0   = (ulong)(gt0 * 16u);
    ulong oc1   = oc0 + 16ul;

    store_pair_8(out_f16, M, inter, out_m0 +  0u, oc0, oc1, w_s2, g00, g01, u00, u01);
    store_pair_8(out_f16, M, inter, out_m0 +  8u, oc0, oc1, w_s2, g10, g11, u10, u11);
    store_pair_8(out_f16, M, inter, out_m0 + 16u, oc0, oc1, w_s2, g20, g21, u20, u21);
    store_pair_8(out_f16, M, inter, out_m0 + 24u, oc0, oc1, w_s2, g30, g31, u30, u31);
}
