/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) 256x256 Native INT8 W8A8 XMX DPAS GEMM kernel.
 *
 * Implements fused native INT8 tensor-core GEMM (`arxiv:2606.14598`, `arxiv:2606.12280`):
 *   C_bf16[M, N] = bf16( (A_i8[M, K] * B_i8[K, N])_i32 * A_sc[M] * W_sc[N] )
 *
 * Uses native Xe2 s8 x s8 -> i32 systolic DPAS (`intel_sub_group_i8_i8_matrix_mad_k32`, 367 TOPS peak):
 *   - 32 SIMD16 subgroups per workgroup (`local = (16, 8, 4)` -> 256x256 macro-tile, 256 GRF, 0 B spill)
 *   - Each subgroup computes a 64x32 tile of C (16 int8 accumulators, 32 dpas.i8 per K=64 iter = 262,144 ops)
 *   - Dual-axis L2 workgroup swizzling: Panel-N when N >= M (keeps B hot), Panel-M when M > N (keeps A hot)
 *   - 2-stage cooperative 8b 2D block prefetch (`k0 + 128`) + 4 hardware 8b block reads per K=64 step
 *   - Fused per-token (A_sc[M]) x per-channel (W_sc[N]) FP32 dequantization + hardware BF16 2D block write
 *
 * Constraints:
 *   - M, N multiples of 256; K multiple of 64; all pointers 64-byte aligned
 *   - Launch grid: groups_x = N / 256, groups_y = M / 256, groups_z = 1, local = (16, 8, 4)
 *
 * Descriptor (`__global const ulong *desc`, 7 x u64 = 56 B):
 *   desc[0]: A_i8_ptr  (signed char [M, K])
 *   desc[1]: B_i8_ptr  (signed char [K, N])
 *   desc[2]: C_bf16_ptr (ushort [M, N])
 *   desc[3]: A_sc_ptr  (float [M])
 *   desc[4]: W_sc_ptr  (float [N])
 *   desc[5]: (ulong)M | ((ulong)N << 32)
 *   desc[6]: (ulong)K
 */

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 8, 4)))
__kernel void flux2_gemm_w8a8_256(
    __global const ulong * restrict desc
) {
    __global const uchar *A = (__global const uchar *)desc[0];
    __global const uchar *B = (__global const uchar *)desc[1];
    __global ushort *C      = (__global ushort *)desc[2];
    __global const float *A_sc = (__global const float *)desc[3];
    __global const float *W_sc = (__global const float *)desc[4];
    int M                   = (int)(desc[5] & 0xFFFFFFFFul);
    int N                   = (int)(desc[5] >> 32);
    int K                   = (int)(desc[6] & 0xFFFFFFFFul);
    int panel_in            = (int)(desc[6] >> 32);
    int panel               = (panel_in > 0 && panel_in <= 8) ? panel_in : 4;

    // Dual-axis L2 workgroup swizzle: Panel-N when N >= M (keeps B hot), Panel-M when M > N (keeps A hot).
    int gx_tot = N >> 8;
    int gy_tot = M >> 8;
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot >= gy_tot && gx_tot > 1) {
        int lin_wg = wg_y * gx_tot + wg_x;
        int wg_per_panel = panel * gy_tot;
        int panel_id = lin_wg / wg_per_panel;
        int rem      = lin_wg - panel_id * wg_per_panel;
        int first_nx = panel_id * panel;
        int pn_w     = min(panel, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
    } else if (gy_tot > gx_tot && gy_tot > 1) {
        int lin_wg = wg_y * gx_tot + wg_x;
        int wg_per_panel = panel * gx_tot;
        int panel_id = lin_wg / wg_per_panel;
        int rem      = lin_wg - panel_id * wg_per_panel;
        int first_my = panel_id * panel;
        int pm_h     = min(panel, gy_tot - first_my);
        wg_x = rem / pm_h;
        wg_y = first_my + (rem - wg_x * pm_h);
    }

    uint sg_id = get_sub_group_id();
    uint sg_n  = sg_id & 7u;
    uint sg_m  = sg_id >> 3;

    int tile_n = wg_x * 256 + (int)(sg_n * 32u);
    int tile_m = wg_y * 256 + (int)(sg_m * 64u);

    // 16 int8 accumulators (128 GRFs): c0..c7 = cols [0..15], d0..d7 = cols [16..31] across 64 rows.
    int8 c0 = (int8)(0), c1 = (int8)(0), c2 = (int8)(0), c3 = (int8)(0);
    int8 c4 = (int8)(0), c5 = (int8)(0), c6 = (int8)(0), c7 = (int8)(0);
    int8 d0 = (int8)(0), d1 = (int8)(0), d2 = (int8)(0), d3 = (int8)(0);
    int8 d4 = (int8)(0), d5 = (int8)(0), d6 = (int8)(0), d7 = (int8)(0);

    // Cooperative initial prefetch of k0 = 0 and k0 = 64 (2 K=64 stages ahead).
    if (sg_n == 0u) {
        intel_sub_group_2d_block_prefetch_8b_32r32x2c((__global void *)A, K, M, K, (int2)(0, tile_m));
        intel_sub_group_2d_block_prefetch_8b_32r32x2c((__global void *)A, K, M, K, (int2)(0, tile_m + 32));
        if (64 < K) {
            intel_sub_group_2d_block_prefetch_8b_32r32x2c((__global void *)A, K, M, K, (int2)(64, tile_m));
            intel_sub_group_2d_block_prefetch_8b_32r32x2c((__global void *)A, K, M, K, (int2)(64, tile_m + 32));
        }
    }
    if (sg_m == 0u) {
        intel_sub_group_2d_block_prefetch_8b_32r16x2c((__global void *)B, N, K, N, (int2)(tile_n, 0));
        intel_sub_group_2d_block_prefetch_8b_32r16x2c((__global void *)B, N, K, N, (int2)(tile_n, 32));
        if (64 < K) {
            intel_sub_group_2d_block_prefetch_8b_32r16x2c((__global void *)B, N, K, N, (int2)(tile_n, 64));
            intel_sub_group_2d_block_prefetch_8b_32r16x2c((__global void *)B, N, K, N, (int2)(tile_n, 96));
        }
    }

    #define I8_MM(AB, OFF, B0, B1, C0, D0) do { \
        short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C0 = intel_sub_group_i8_i8_matrix_mad_k32(_a, B0, C0); \
        D0 = intel_sub_group_i8_i8_matrix_mad_k32(_a, B1, D0); \
    } while (0)

    #define I8_GRP(AB, KOFF, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) do { \
        I8_MM(AB, (KOFF) +  0, B0, B1, A0, E0); \
        I8_MM(AB, (KOFF) +  8, B0, B1, A1, E1); \
        I8_MM(AB, (KOFF) + 16, B0, B1, A2, E2); \
        I8_MM(AB, (KOFF) + 24, B0, B1, A3, E3); \
    } while (0)

    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 64) {
        int kp = k0 + 128;
        if (kp < K) {
            if (sg_n == 0u) {
                intel_sub_group_2d_block_prefetch_8b_32r32x2c((__global void *)A, K, M, K, (int2)(kp, tile_m));
                intel_sub_group_2d_block_prefetch_8b_32r32x2c((__global void *)A, K, M, K, (int2)(kp, tile_m + 32));
            }
            if (sg_m == 0u) {
                intel_sub_group_2d_block_prefetch_8b_32r16x2c((__global void *)B, N, K, N, (int2)(tile_n, kp));
                intel_sub_group_2d_block_prefetch_8b_32r16x2c((__global void *)B, N, K, N, (int2)(tile_n, kp + 32));
            }
        }

        ushort a0[64], a1[64];
        uint ba_arr[16], bb_arr[16];
        intel_sub_group_2d_block_read_8b_32r32x2c((__global void *)A, K, M, K, (int2)(k0, tile_m),      a0);
        intel_sub_group_2d_block_read_8b_32r32x2c((__global void *)A, K, M, K, (int2)(k0, tile_m + 32), a1);
        intel_sub_group_2d_block_read_transform_8b_32r16x2c((__global void *)B, N, K, N, (int2)(tile_n, k0), ba_arr);

        int8 ba0 = as_int8(vload8(0, &ba_arr[0]));
        int8 ba1 = as_int8(vload8(0, &ba_arr[8]));
        I8_GRP(a0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);

        // Overlap B[k0+32] load behind the 8 DPAS instructions on a1[0..31].
        intel_sub_group_2d_block_read_transform_8b_32r16x2c((__global void *)B, N, K, N, (int2)(tile_n, k0 + 32), bb_arr);
        I8_GRP(a1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);

        int8 bb0 = as_int8(vload8(0, &bb_arr[0]));
        int8 bb1 = as_int8(vload8(0, &bb_arr[8]));
        I8_GRP(a0, 32, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        I8_GRP(a1, 32, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }

    #undef I8_GRP
    #undef I8_MM

    // Fused per-token (A_sc) x per-channel (W_sc) dequantization epilogue + BF16 2D block write.
    uint lane = get_sub_group_local_id();
    float sw0 = W_sc[tile_n + (int)lane];
    float sw1 = W_sc[tile_n + 16 + (int)lane];
    int c_w = N * 2;
    int c_h = M;

    #define STORE_DEQ_PAIR(row_off, vc, vd) do { \
        float8 _sa = vload8(0, A_sc + tile_m + (row_off)); \
        float8 _sc0 = _sa * sw0; \
        float8 _sc1 = _sa * sw1; \
        ushort _tc[8] = { \
            f32_to_bf16((float)(vc).s0 * _sc0.s0), f32_to_bf16((float)(vc).s1 * _sc0.s1), \
            f32_to_bf16((float)(vc).s2 * _sc0.s2), f32_to_bf16((float)(vc).s3 * _sc0.s3), \
            f32_to_bf16((float)(vc).s4 * _sc0.s4), f32_to_bf16((float)(vc).s5 * _sc0.s5), \
            f32_to_bf16((float)(vc).s6 * _sc0.s6), f32_to_bf16((float)(vc).s7 * _sc0.s7)  \
        }; \
        ushort _td[8] = { \
            f32_to_bf16((float)(vd).s0 * _sc1.s0), f32_to_bf16((float)(vd).s1 * _sc1.s1), \
            f32_to_bf16((float)(vd).s2 * _sc1.s2), f32_to_bf16((float)(vd).s3 * _sc1.s3), \
            f32_to_bf16((float)(vd).s4 * _sc1.s4), f32_to_bf16((float)(vd).s5 * _sc1.s5), \
            f32_to_bf16((float)(vd).s6 * _sc1.s6), f32_to_bf16((float)(vd).s7 * _sc1.s7)  \
        }; \
        intel_sub_group_2d_block_write_16b_8r16x1c( \
            (__global ushort *)C, c_w, c_h, c_w, (int2)(tile_n,      tile_m + (row_off)), _tc); \
        intel_sub_group_2d_block_write_16b_8r16x1c( \
            (__global ushort *)C, c_w, c_h, c_w, (int2)(tile_n + 16, tile_m + (row_off)), _td); \
    } while (0)

    STORE_DEQ_PAIR( 0, c0, d0);
    STORE_DEQ_PAIR( 8, c1, d1);
    STORE_DEQ_PAIR(16, c2, d2);
    STORE_DEQ_PAIR(24, c3, d3);
    STORE_DEQ_PAIR(32, c4, d4);
    STORE_DEQ_PAIR(40, c5, d5);
    STORE_DEQ_PAIR(48, c6, d6);
    STORE_DEQ_PAIR(56, c7, d7);
    #undef STORE_DEQ_PAIR
}
