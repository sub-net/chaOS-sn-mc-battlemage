/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) XMX DPAS FP16 GEMM benchmark kernel.
 *
 * Computes row-major C[M, N] (FP32) = A[M, K] (FP16) * B[K, N] (FP16) using:
 *   - 32 SIMD16 subgroups per workgroup (`local = (16, 8, 4)` -> 256x256 macro-tile filling
 *     one entire Xe2-core at 256 GRF: 4 M-SGs x 8 N-SGs -> 8x L1 A sharing, 4x L1 B sharing)
 *   - 256 GRF mode (`-cl-intel-256-GRF-per-thread -ze-opt-large-register-file`), 0 register spills
 *   - Each subgroup computes a 64x32 tile of C (8x2 = 16 float8 accumulators, 32 dpas.8x8 = 131,072
 *     FLOPs per K=32 iteration)
 *   - Panel-N (`panel_n = 4`) L2 workgroup swizzling computed from `dims` (zero implicit payload args)
 *   - Cooperative 2D block prefetch (`sg_n == 0` prefetches A, `sg_m == 0` prefetches B) 2 K=32
 *     stages ahead, cutting redundant prefetch sends 4x-8x
 *   - K=32 inner loop (`opencl_unroll_hint(1)`): 2 wide `32r16x2c` A loads + 2 `16r16x2c` transform
 *     B loads (only 4 sends per 32 dpas), with B[k0+16] overlapped behind a1 x B[k0] DPAS
 *   - Hardware Xe2 2D block writes (`store_block2d.ugm.d32.a64`, 8x16 FP32 coalesced)
 *
 * Constraints:
 *   - M, N multiples of 256, K multiple of 32 (base addresses A, B, C 64-byte aligned).
 *   - Launch grid: groups_x = N / 256, groups_y = M / 256, groups_z = 1, local = (16, 8, 4).
 *   - `dims` = (M / 128) | ((N / 128) << 10) | ((K / 16) << 20).
 *
 * Compile for Intel Arc Pro B70 (`bmg_g31`) with `tools/build_kernels.py` (never commit `.bin`):
 *   ocloc compile -file kernels/xmx_gemm.cl -device bmg_g31 \
 *     -options "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-greater-than-4GB-buffer-required -cl-intel-256-GRF-per-thread -ze-opt-large-register-file" \
 *     -output /tmp/xmx_gemm -output_no_suffix
 * Stage onto UEFI ESP at `\EFI\INTEL\xmx_gemm.bin` or inside PVH `initrd.tar`.
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 8, 4)))
__kernel void xmx_gemm(
    __global const ushort * restrict A,
    __global const ushort * restrict B,
    __global float *        restrict C,
    uint dims
) {
    uint m_blocks = dims & 0x3FFu;
    uint n_blocks = (dims >> 10) & 0x3FFu;
    uint k_blocks = (dims >> 20) & 0x3FFu;
    int M = (int)(m_blocks * 128u);
    int N = (int)(n_blocks * 128u);
    int K = (int)(k_blocks * 16u);

    // Panel-N L2 workgroup swizzle (computed from dims to avoid implicit num_groups payload args).
    int gx_tot = (int)(n_blocks >> 1);
    int gy_tot = (int)(m_blocks >> 1);
    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);
    if (gx_tot > 1) {
        const int panel_n = 4;
        int lin_wg = wg_y * gx_tot + wg_x;
        int wg_per_panel = panel_n * gy_tot;
        int panel_id = lin_wg / wg_per_panel;
        int rem      = lin_wg - panel_id * wg_per_panel;
        int first_nx = panel_id * panel_n;
        int pn_w     = min(panel_n, gx_tot - first_nx);
        wg_y = rem / pn_w;
        wg_x = first_nx + (rem - wg_y * pn_w);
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

    #define XMX_MM(AB, OFF, B0, B1, C0, D0) do { \
        short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C0 = intel_sub_group_f16_f16_matrix_mad_k16(_a, B0, C0); \
        D0 = intel_sub_group_f16_f16_matrix_mad_k16(_a, B1, D0); \
    } while (0)

    #define XMX_GRP(AB, KOFF, B0, B1, A0, A1, A2, A3, E0, E1, E2, E3) do { \
        XMX_MM(AB, (KOFF) +  0, B0, B1, A0, E0); \
        XMX_MM(AB, (KOFF) +  8, B0, B1, A1, E1); \
        XMX_MM(AB, (KOFF) + 16, B0, B1, A2, E2); \
        XMX_MM(AB, (KOFF) + 24, B0, B1, A3, E3); \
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

        // Only 4 hardware load_block2d sends total per K=32 step (32 dpas.8x8 = 131,072 FLOPs).
        ushort a0[64], a1[64];
        uint ba_arr[16], bb_arr[16];
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(k0, tile_m),      a0);
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A, a_w, a_h, a_w, (int2)(k0, tile_m + 32), a1);
        intel_sub_group_2d_block_read_transform_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, k0), ba_arr);

        int8 ba0 = as_int8(vload8(0, &ba_arr[0]));
        int8 ba1 = as_int8(vload8(0, &ba_arr[8]));
        XMX_GRP(a0, 0, ba0, ba1, c0, c1, c2, c3, d0, d1, d2, d3);

        // Overlap B[k0+16] load behind the 8 DPAS instructions on a1[0..31].
        intel_sub_group_2d_block_read_transform_16b_16r16x2c((__global void *)B, b_w, b_h, b_w, (int2)(tile_n, k0 + 16), bb_arr);
        XMX_GRP(a1, 0, ba0, ba1, c4, c5, c6, c7, d4, d5, d6, d7);

        int8 bb0 = as_int8(vload8(0, &bb_arr[0]));
        int8 bb1 = as_int8(vload8(0, &bb_arr[8]));
        XMX_GRP(a0, 32, bb0, bb1, c0, c1, c2, c3, d0, d1, d2, d3);
        XMX_GRP(a1, 32, bb0, bb1, c4, c5, c6, c7, d4, d5, d6, d7);
    }

    #undef XMX_GRP
    #undef XMX_MM

    int c_w = N * 4;
    int c_h = M;

    #define STORE_BLOCK(col, row, vec) do { \
        uint _tmp[8] = { \
            as_uint((vec).s0), as_uint((vec).s1), as_uint((vec).s2), as_uint((vec).s3), \
            as_uint((vec).s4), as_uint((vec).s5), as_uint((vec).s6), as_uint((vec).s7) \
        }; \
        intel_sub_group_2d_block_write_32b_8r16x1c( \
            (__global uint *)C, c_w, c_h, c_w, (int2)(tile_n + (col), tile_m + (row)), _tmp); \
    } while (0)

    STORE_BLOCK( 0,  0, c0); STORE_BLOCK(16,  0, d0);
    STORE_BLOCK( 0,  8, c1); STORE_BLOCK(16,  8, d1);
    STORE_BLOCK( 0, 16, c2); STORE_BLOCK(16, 16, d2);
    STORE_BLOCK( 0, 24, c3); STORE_BLOCK(16, 24, d3);
    STORE_BLOCK( 0, 32, c4); STORE_BLOCK(16, 32, d4);
    STORE_BLOCK( 0, 40, c5); STORE_BLOCK(16, 40, d5);
    STORE_BLOCK( 0, 48, c6); STORE_BLOCK(16, 48, d6);
    STORE_BLOCK( 0, 56, c7); STORE_BLOCK(16, 56, d7);
    #undef STORE_BLOCK
}
