/* Clean-room MIT Intel Xe2-HPG (BMG-G31) XMX DPAS FP16 GEMM benchmark kernel.
 *
 * Computes row-major C[M, N] (FP32) = A[M, K] (FP16) * B[K, N] (FP16) using:
 *   - 8 SIMD16 subgroups per workgroup (`local = (16, 4, 2)` -> 128x128 macro-tile sharing Xe-core L1)
 *   - 256 GRF mode (`-cl-intel-256-GRF-per-thread`), 0 register spills (verified via `.ze_info`)
 *   - Each subgroup computes a 32x64 tile of C (4x4 = 16 dpas.8x8 = 65,536 FLOPs per K=16 step)
 *   - Hardware Xe2 2D block prefetch (2 K-stages ahead) + 2D block reads (`load_block2d`)
 *   - Hardware Xe2 2D block writes (`store_block2d.ugm.d32.a64`, 8x16 FP32 coalesced)
 *
 * Constraints:
 *   - M, N multiples of 128, K multiple of 16 (base addresses A, B, C 64-byte aligned).
 *   - Launch grid: groups_x = N / 128, groups_y = M / 128, groups_z = 1, local = (16, 4, 2).
 *   - `dims` = (M / 128) | ((N / 128) << 10) | ((K / 16) << 20).
 *
 * Compile for Intel Arc Pro B70 (`bmg`) with `tools/build_kernels.py` (never commit `.bin`/`.spv`):
 *   ocloc compile -file kernels/xmx_gemm.cl -device bmg \
 *     -options "-cl-std=CL2.0 -cl-intel-greater-than-4GB-buffer-required -cl-intel-256-GRF-per-thread" \
 *     -output /tmp/xmx_gemm -output_no_suffix
 * Stage onto UEFI ESP at `\EFI\INTEL\xmx_gemm.bin` or inside PVH `initrd.tar`.
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 2)))
__kernel void xmx_gemm(
    __global ushort *A,
    __global ushort *B,
    __global float *C,
    uint dims
) {
    uint sg_id = get_sub_group_id();
    uint sg_m = sg_id & 3u;
    uint sg_n = sg_id >> 2;

    uint m_blocks = dims & 0x3FFu;
    uint n_blocks = (dims >> 10) & 0x3FFu;
    uint k_blocks = (dims >> 20) & 0x3FFu;
    int M = (int)(m_blocks * 128u);
    int N = (int)(n_blocks * 128u);
    int K = (int)(k_blocks * 16u);

    int tile_n = (int)(get_group_id(0) * 128u + sg_n * 64u);
    int tile_m = (int)(get_group_id(1) * 128u + sg_m * 32u);

    // Note: IGC's `intel_sub_group_2d_block_*` builtins subtract 1 internally
    // when encoding hardware `load_block2d` / `store_block2d` surface descriptors.
    int a_w = K * 2;
    int a_h = M;
    int b_w = N * 2;
    int b_h = K;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f), c02 = (float8)(0.0f), c03 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f), c12 = (float8)(0.0f), c13 = (float8)(0.0f);
    float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f), c22 = (float8)(0.0f), c23 = (float8)(0.0f);
    float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f), c32 = (float8)(0.0f), c33 = (float8)(0.0f);

    // Software-pipelined 2-stage L1/L2 prefetch ahead of the K=16 DPAS loop.
    for (int pf = 0; pf < 32 && pf < K; pf += 16) {
        intel_sub_group_2d_block_prefetch_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n +  0, pf));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 16, pf));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 32, pf));
        intel_sub_group_2d_block_prefetch_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 48, pf));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(pf, tile_m +  0));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(pf, tile_m +  8));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(pf, tile_m + 16));
        intel_sub_group_2d_block_prefetch_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(pf, tile_m + 24));
    }

    for (int k0 = 0; k0 < K; k0 += 16) {
        int kp = k0 + 32;
        if (kp < K) {
            intel_sub_group_2d_block_prefetch_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n +  0, kp));
            intel_sub_group_2d_block_prefetch_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 16, kp));
            intel_sub_group_2d_block_prefetch_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 32, kp));
            intel_sub_group_2d_block_prefetch_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 48, kp));
            intel_sub_group_2d_block_prefetch_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(kp, tile_m +  0));
            intel_sub_group_2d_block_prefetch_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(kp, tile_m +  8));
            intel_sub_group_2d_block_prefetch_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(kp, tile_m + 16));
            intel_sub_group_2d_block_prefetch_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(kp, tile_m + 24));
        }

        uint b0_arr[8], b1_arr[8], b2_arr[8], b3_arr[8];
        intel_sub_group_2d_block_read_transform_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n +  0, k0), b0_arr);
        intel_sub_group_2d_block_read_transform_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 16, k0), b1_arr);
        intel_sub_group_2d_block_read_transform_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 32, k0), b2_arr);
        intel_sub_group_2d_block_read_transform_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 48, k0), b3_arr);
        int8 b0 = as_int8((uint8)(b0_arr[0], b0_arr[1], b0_arr[2], b0_arr[3], b0_arr[4], b0_arr[5], b0_arr[6], b0_arr[7]));
        int8 b1 = as_int8((uint8)(b1_arr[0], b1_arr[1], b1_arr[2], b1_arr[3], b1_arr[4], b1_arr[5], b1_arr[6], b1_arr[7]));
        int8 b2 = as_int8((uint8)(b2_arr[0], b2_arr[1], b2_arr[2], b2_arr[3], b2_arr[4], b2_arr[5], b2_arr[6], b2_arr[7]));
        int8 b3 = as_int8((uint8)(b3_arr[0], b3_arr[1], b3_arr[2], b3_arr[3], b3_arr[4], b3_arr[5], b3_arr[6], b3_arr[7]));

        ushort a_arr[8];
        intel_sub_group_2d_block_read_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(k0, tile_m +  0), a_arr);
        short8 a0 = as_short8((ushort8)(a_arr[0], a_arr[1], a_arr[2], a_arr[3], a_arr[4], a_arr[5], a_arr[6], a_arr[7]));
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);
        c02 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b2, c02);
        c03 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b3, c03);

        intel_sub_group_2d_block_read_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(k0, tile_m +  8), a_arr);
        short8 a1 = as_short8((ushort8)(a_arr[0], a_arr[1], a_arr[2], a_arr[3], a_arr[4], a_arr[5], a_arr[6], a_arr[7]));
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);
        c12 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b2, c12);
        c13 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b3, c13);

        intel_sub_group_2d_block_read_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(k0, tile_m + 16), a_arr);
        short8 a2 = as_short8((ushort8)(a_arr[0], a_arr[1], a_arr[2], a_arr[3], a_arr[4], a_arr[5], a_arr[6], a_arr[7]));
        c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c20);
        c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c21);
        c22 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b2, c22);
        c23 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b3, c23);

        intel_sub_group_2d_block_read_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(k0, tile_m + 24), a_arr);
        short8 a3 = as_short8((ushort8)(a_arr[0], a_arr[1], a_arr[2], a_arr[3], a_arr[4], a_arr[5], a_arr[6], a_arr[7]));
        c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c30);
        c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c31);
        c32 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b2, c32);
        c33 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b3, c33);
    }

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

    STORE_BLOCK( 0,  0, c00); STORE_BLOCK(16,  0, c01); STORE_BLOCK(32,  0, c02); STORE_BLOCK(48,  0, c03);
    STORE_BLOCK( 0,  8, c10); STORE_BLOCK(16,  8, c11); STORE_BLOCK(32,  8, c12); STORE_BLOCK(48,  8, c13);
    STORE_BLOCK( 0, 16, c20); STORE_BLOCK(16, 16, c21); STORE_BLOCK(32, 16, c22); STORE_BLOCK(48, 16, c23);
    STORE_BLOCK( 0, 24, c30); STORE_BLOCK(16, 24, c31); STORE_BLOCK(32, 24, c32); STORE_BLOCK(48, 24, c33);
}
