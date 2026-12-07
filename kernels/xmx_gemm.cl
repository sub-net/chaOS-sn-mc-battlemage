/* Clean-room MIT Intel Xe2-HPG (BMG-G31) XMX DPAS FP16 GEMM benchmark kernel.
 *
 * Computes row-major C[M, N] (FP32) = A[M, K] (FP16) * B[K, N] (FP16) using:
 *   - Hardware Xe2 2D block loads (`load_block2d.ugm.d16.a64`) for A (8x16 tiles)
 *   - Hardware Xe2 2D block VNNI-transform loads (`load_block2d.ugm.d16v.a64`) for B (16x16 tiles)
 *   - Hardware Xe2 XMX systolic `dpas.8x8` (`intel_sub_group_f16_f16_matrix_mad_k16`)
 *
 * Each SIMD16 subgroup computes a 32x32 tile of C (4x2 = 8 dpas.8x8 = 32,768 FLOPs per K=16 step).
 * Constraints:
 *   - M, N, K multiples of 32 (so row pitches K*2 and N*2 are multiples of 64 bytes).
 *   - Base addresses A, B 64-byte aligned.
 *   - Launch grid: groups_x = N / 32, groups_y = M / 32, groups_z = 1, local = (16, 1, 1).
 *   - `dims` = (M / 32) | ((N / 32) << 10) | ((K / 16) << 20).
 *
 * Compile for Intel Arc Pro B70 (`bmg`) with Intel `ocloc` (never commit `.bin`/`.spv`):
 *   ocloc compile -file kernels/xmx_gemm.cl -device bmg \
 *     -options "-cl-std=CL2.0 -cl-intel-greater-than-4GB-buffer-required" \
 *     -output /tmp/xmx_gemm -output_no_suffix
 * Stage onto UEFI ESP at `\EFI\INTEL\xmx_gemm.bin`.
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void xmx_gemm(
    __global ushort *A,
    __global ushort *B,
    __global float *C,
    uint dims
) {
    uint sg = get_sub_group_local_id();
    uint m_blocks = dims & 0x3FFu;
    uint n_blocks = (dims >> 10) & 0x3FFu;
    uint k_blocks = (dims >> 20) & 0x3FFu;
    int M = (int)(m_blocks * 32u);
    int N = (int)(n_blocks * 32u);
    int K = (int)(k_blocks * 16u);

    int tile_n = (int)(get_group_id(0) * 32u);
    int tile_m = (int)(get_group_id(1) * 32u);

    // Note: IGC's `intel_sub_group_2d_block_read_*` builtins subtract 1 internally
    // when encoding hardware `load_block2d` surface width/height/pitch descriptors.
    int a_w = K * 2;
    int a_h = M;
    int b_w = N * 2;
    int b_h = K;

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);
    float8 c20 = (float8)(0.0f), c21 = (float8)(0.0f);
    float8 c30 = (float8)(0.0f), c31 = (float8)(0.0f);

    for (int k0 = 0; k0 < K; k0 += 16) {
        ushort a0_arr[8], a1_arr[8], a2_arr[8], a3_arr[8];
        uint b0_arr[8], b1_arr[8];

        intel_sub_group_2d_block_read_transform_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n,      k0), b0_arr);
        intel_sub_group_2d_block_read_transform_16b_16r16x1c(B, b_w, b_h, b_w, (int2)(tile_n + 16, k0), b1_arr);
        int8 b0 = as_int8((uint8)(b0_arr[0], b0_arr[1], b0_arr[2], b0_arr[3], b0_arr[4], b0_arr[5], b0_arr[6], b0_arr[7]));
        int8 b1 = as_int8((uint8)(b1_arr[0], b1_arr[1], b1_arr[2], b1_arr[3], b1_arr[4], b1_arr[5], b1_arr[6], b1_arr[7]));

        intel_sub_group_2d_block_read_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(k0, tile_m +  0), a0_arr);
        short8 a0 = as_short8((ushort8)(a0_arr[0], a0_arr[1], a0_arr[2], a0_arr[3], a0_arr[4], a0_arr[5], a0_arr[6], a0_arr[7]));
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b0, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(a0, b1, c01);

        intel_sub_group_2d_block_read_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(k0, tile_m +  8), a1_arr);
        short8 a1 = as_short8((ushort8)(a1_arr[0], a1_arr[1], a1_arr[2], a1_arr[3], a1_arr[4], a1_arr[5], a1_arr[6], a1_arr[7]));
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b0, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1, b1, c11);

        intel_sub_group_2d_block_read_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(k0, tile_m + 16), a2_arr);
        short8 a2 = as_short8((ushort8)(a2_arr[0], a2_arr[1], a2_arr[2], a2_arr[3], a2_arr[4], a2_arr[5], a2_arr[6], a2_arr[7]));
        c20 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b0, c20);
        c21 = intel_sub_group_f16_f16_matrix_mad_k16(a2, b1, c21);

        intel_sub_group_2d_block_read_16b_8r16x1c(A, a_w, a_h, a_w, (int2)(k0, tile_m + 24), a3_arr);
        short8 a3 = as_short8((ushort8)(a3_arr[0], a3_arr[1], a3_arr[2], a3_arr[3], a3_arr[4], a3_arr[5], a3_arr[6], a3_arr[7]));
        c30 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b0, c30);
        c31 = intel_sub_group_f16_f16_matrix_mad_k16(a3, b1, c31);
    }

    __global float *cp0 = C + (uint)tile_m * (uint)N + (uint)tile_n + sg;
    __global float *cp1 = cp0 + 16u;
    uint uN = (uint)N;

    #define STORE_TILE(base, vec) do { \
        (base)[0u * uN] = (vec).s0; (base)[1u * uN] = (vec).s1; \
        (base)[2u * uN] = (vec).s2; (base)[3u * uN] = (vec).s3; \
        (base)[4u * uN] = (vec).s4; (base)[5u * uN] = (vec).s5; \
        (base)[6u * uN] = (vec).s6; (base)[7u * uN] = (vec).s7; \
    } while (0)

    STORE_TILE(cp0,            c00); STORE_TILE(cp1,            c01);
    STORE_TILE(cp0 +  8u * uN, c10); STORE_TILE(cp1 +  8u * uN, c11);
    STORE_TILE(cp0 + 16u * uN, c20); STORE_TILE(cp1 + 16u * uN, c21);
    STORE_TILE(cp0 + 24u * uN, c30); STORE_TILE(cp1 + 24u * uN, c31);
}
