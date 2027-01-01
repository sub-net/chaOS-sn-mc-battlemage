/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) 256x256 BF16 XMX DPAS GEMM kernel.
 *
 * Ports the proven 119.4 TFLOPS `kernels/xmx_gemm.cl` architecture to BF16 row-major
 * `C[M, N] = A[M, K] * B[K, N]` for all large FLUX.2-klein-4B & Qwen3-4B projections:
 *   - 32 SIMD16 subgroups per workgroup (`local = (16, 8, 4)` -> 256x256 macro-tile filling
 *     one entire Xe2-core at 256 GRF: 4 M-SGs x 8 N-SGs -> 8x L1 A sharing, 4x L1 B sharing)
 *   - 256 GRF mode (`-cl-intel-256-GRF-per-thread -ze-opt-large-register-file`), 0 B spills
 *   - Each subgroup computes a 64x32 tile of C (8x2 = 16 float8 accumulators, 32 BF16 DPAS/iter)
 *   - Panel-N (`panel_n = 4`) L2 workgroup swizzling computed from `M, N` (zero implicit args)
 *   - Cooperative 2D block prefetch (`sg_n == 0` prefetches A, `sg_m == 0` prefetches B) 2 K=32
 *     stages ahead (`k0 + 64`), cutting redundant prefetch sends 4x-8x
 *   - Hardware Xe2 2D block writes (`intel_sub_group_2d_block_write_16b_8r16x1c`, BF16 coalesced)
 *
 * Constraints (checked by host dispatcher `gpu_ops.rs`; smaller/strided/acc GEMMs fall back to 128x128):
 *   - M, N multiples of 256; K multiple of 32
 *   - Contiguous row-major A[M, K], B[K, N], C[M, N] (BF16), 64-byte aligned
 *   - Launch grid: groups_x = N / 256, groups_y = M / 256, groups_z = 1, local = (16, 8, 4)
 *
 * Descriptor layout (`__global const ulong *desc`, 5 x u64 = 40 B):
 *   desc[0]: A_ptr (BF16 [M, K])
 *   desc[1]: B_ptr (BF16 [K, N])
 *   desc[2]: C_ptr (BF16 [M, N])
 *   desc[3]: (ulong)M | ((ulong)N << 32)
 *   desc[4]: (ulong)K
 */

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 8, 4)))
__kernel void flux2_gemm_bf16_256(
    __global const ulong * restrict desc
) {
    __global const ushort *A = (__global const ushort *)desc[0];
    __global const ushort *B = (__global const ushort *)desc[1];
    __global ushort *C       = (__global ushort *)desc[2];
    int M                    = (int)(desc[3] & 0xFFFFFFFFul);
    int N                    = (int)(desc[3] >> 32);
    int K                    = (int)(desc[4] & 0xFFFFFFFFul);
    int panel_in             = (int)(desc[4] >> 32);
    int panel                = (panel_in > 0 && panel_in <= 8) ? panel_in : 4;

    // Dual-axis L2 workgroup swizzle (tunable panel width: 2 on 18 MiB B60 L2 for tall K, 4 default).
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

    // 32 subgroups = 4 M-SGs (64 rows each = 256M) x 8 N-SGs (32 cols each = 256N).
    uint sg_id = get_sub_group_id();
    uint sg_n  = sg_id & 7u;
    uint sg_m  = sg_id >> 3;

    int tile_n = wg_x * 256 + (int)(sg_n * 32u);
    int tile_m = wg_y * 256 + (int)(sg_m * 64u);

    int a_w = K * 2;
    int a_h = M;
    int b_w = N * 2;
    int b_h = K;

    // 16 float8 accumulators (128 GRFs): c0..c7 = cols [0..15], d0..d7 = cols [16..31] across 64 rows.
    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
    float8 c4 = (float8)(0.0f), c5 = (float8)(0.0f), c6 = (float8)(0.0f), c7 = (float8)(0.0f);
    float8 d0 = (float8)(0.0f), d1 = (float8)(0.0f), d2 = (float8)(0.0f), d3 = (float8)(0.0f);
    float8 d4 = (float8)(0.0f), d5 = (float8)(0.0f), d6 = (float8)(0.0f), d7 = (float8)(0.0f);

    // Cooperative initial prefetch of k0 = 0 and k0 = 32 (2 K=32 stages ahead).
    if (sg_n == 0u) {
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(0, tile_m));
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(0, tile_m + 32));
        if (32 < K) {
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(32, tile_m));
            intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(32, tile_m + 32));
        }
    }
    if (sg_m == 0u) {
        intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, 0));
        intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, 16));
        if (32 < K) {
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, 32));
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, 48));
        }
    }

    #define BF16_MM(AB, OFF, B0, B1, C0, D0) do { \
        short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C0 = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B0, C0); \
        D0 = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B1, D0); \
    } while (0)

    #define BF16_GRP(AB, KOFF, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) do { \
        BF16_MM(AB, (KOFF) +  0, B0, B1, A0, E0); \
        BF16_MM(AB, (KOFF) +  8, B0, B1, A1, E1); \
        BF16_MM(AB, (KOFF) + 16, B0, B1, A2, E2); \
        BF16_MM(AB, (KOFF) + 24, B0, B1, A3, E3); \
    } while (0)

    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 32) {
        int kp = k0 + 64;
        if (kp < K) {
            if (sg_n == 0u) {
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(kp, tile_m));
                intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(kp, tile_m + 32));
            }
            if (sg_m == 0u) {
                intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, kp));
                intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, kp + 16));
            }
        }

        ushort a0[64], a1[64];
        uint ba_arr[16], bb_arr[16];
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(k0, tile_m),      a0);
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(k0, tile_m + 32), a1);
        intel_sub_group_2d_block_read_transform_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, k0), ba_arr);

        int8 ba0 = as_int8(vload8(0, &ba_arr[0]));
        int8 ba1 = as_int8(vload8(0, &ba_arr[8]));
        BF16_GRP(a0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);

        // Overlap B[k0+16] load behind the 8 DPAS instructions on a1[0..31].
        intel_sub_group_2d_block_read_transform_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, k0 + 16), bb_arr);
        BF16_GRP(a1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);

        int8 bb0 = as_int8(vload8(0, &bb_arr[0]));
        int8 bb1 = as_int8(vload8(0, &bb_arr[8]));
        BF16_GRP(a0, 32, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        BF16_GRP(a1, 32, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }

    #undef BF16_GRP
    #undef BF16_MM

    int c_w = N * 2;
    int c_h = M;

    #define STORE_BLOCK_BF16(col, row, vec) do { \
        ushort _tmp[8] = { \
            f32_to_bf16((vec).s0), f32_to_bf16((vec).s1), f32_to_bf16((vec).s2), f32_to_bf16((vec).s3), \
            f32_to_bf16((vec).s4), f32_to_bf16((vec).s5), f32_to_bf16((vec).s6), f32_to_bf16((vec).s7) \
        }; \
        intel_sub_group_2d_block_write_16b_8r16x1c( \
            (__global ushort *)C, c_w, c_h, c_w, (int2)(tile_n + (col), tile_m + (row)), _tmp); \
    } while (0)

    STORE_BLOCK_BF16( 0,  0, c0); STORE_BLOCK_BF16(16,  0, d0);
    STORE_BLOCK_BF16( 0,  8, c1); STORE_BLOCK_BF16(16,  8, d1);
    STORE_BLOCK_BF16( 0, 16, c2); STORE_BLOCK_BF16(16, 16, d2);
    STORE_BLOCK_BF16( 0, 24, c3); STORE_BLOCK_BF16(16, 24, d3);
    STORE_BLOCK_BF16( 0, 32, c4); STORE_BLOCK_BF16(16, 32, d4);
    STORE_BLOCK_BF16( 0, 40, c5); STORE_BLOCK_BF16(16, 40, d5);
    STORE_BLOCK_BF16( 0, 48, c6); STORE_BLOCK_BF16(16, 48, d6);
    STORE_BLOCK_BF16( 0, 56, c7); STORE_BLOCK_BF16(16, 56, d7);
    #undef STORE_BLOCK_BF16
}
