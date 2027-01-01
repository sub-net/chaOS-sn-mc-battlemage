/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) BF16 XMX DPAS GEMM kernel for FLUX.2-klein-4B & Qwen3-4B.
 *
 * Computes row-major C[M, N] = A[M, K] * B[K, N] (+ optional C accumulate) using native Xe2
 * BF16 systolic DPAS (`intel_sub_group_bf16_bf16_matrix_mad_k16`) with hardware 2D block reads
 * (which automatically zero-pad out-of-bounds M rows in hardware).
 *
 * Macro-tile: 128x128 across 16 SIMD16 subgroups (`local = (16, 4, 4)`):
 *   - 4 M-SGs (32 rows each = 128M) x 4 N-SGs (32 cols each = 128N)
 *   - Each SG computes 32x32 via 4x2 = 8 float8 accumulators, K=32 inner loop (16 dpas per iter)
 *   - Compiled in 256-GRF mode (`-cl-intel-256-GRF-per-thread -ze-opt-large-register-file`), 0 B spills
 *
 * Constraints:
 *   - M >= 1 (any integer, including M=1 for timestep/modulation and M=512/1024/2048/3072)
 *   - N, K multiples of 32 (64-byte aligned rows; all Qwen3/Flux2/LoRA dims satisfy this)
 *   - A, B, C 64-byte aligned
 *   - Launch grid: groups_x = ceil(N / 128), groups_y = ceil(M / 128), groups_z = 1
 *
 * Descriptor layout (`__global const ulong *desc`, 8 x u64 = 64 B):
 *   desc[0]: A_ptr (BF16 [M, lda])
 *   desc[1]: B_ptr (BF16 [K, ldb])
 *   desc[2]: C_ptr (BF16 or F32 [M, ldc])
 *   desc[3]: (ulong)M | ((ulong)N << 32)
 *   desc[4]: (ulong)K | ((ulong)flags << 32)
 *            flags bit 0: 1 = C is F32, 0 = C is BF16
 *            flags bit 1: 1 = accumulate (C += A*B), 0 = overwrite (C = A*B)
 *   desc[5]: (ulong)lda | ((ulong)ldb << 32)   (in elements; 0 => default K / N)
 *   desc[6]: (ulong)ldc | ((ulong)c_col_off << 32)
 *   desc[7]: (ulong)a_col_off
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 4)))
__kernel void flux2_gemm_bf16(
    __global const ulong * restrict desc
) {
    __global const ushort *A = (__global const ushort *)desc[0];
    __global const ushort *B = (__global const ushort *)desc[1];
    ulong c_addr             = desc[2];
    int M                    = (int)(desc[3] & 0xFFFFFFFFul);
    int N                    = (int)(desc[3] >> 32);
    int K                    = (int)(desc[4] & 0xFFFFFFFFul);
    uint flags               = (uint)(desc[4] >> 32);
    int lda                  = (int)(desc[5] & 0xFFFFFFFFul);
    int ldb                  = (int)(desc[5] >> 32);
    int ldc                  = (int)(desc[6] & 0xFFFFFFFFul);
    int c_col_off            = (int)(desc[6] >> 32);
    int a_col_off            = (int)(desc[7] & 0xFFFFFFFFul);

    if (lda == 0) lda = K;
    if (ldb == 0) ldb = N;
    if (ldc == 0) ldc = N;

    int wg_x = (int)get_group_id(0);
    int wg_y = (int)get_group_id(1);

    uint sg_id = get_sub_group_id();
    uint sg_n  = sg_id & 3u;
    uint sg_m  = sg_id >> 2;

    int tile_n = wg_x * 128 + (int)(sg_n * 32u);
    int tile_m = wg_y * 128 + (int)(sg_m * 32u);
    if (tile_m >= M || tile_n >= N) {
        return;
    }

    int a_w = (a_col_off + K) * 2;
    int a_p = lda * 2;
    int b_w = N * 2;
    int b_p = ldb * 2;

    float8 c0 = (float8)(0.0f), c1 = (float8)(0.0f), c2 = (float8)(0.0f), c3 = (float8)(0.0f);
    float8 d0 = (float8)(0.0f), d1 = (float8)(0.0f), d2 = (float8)(0.0f), d3 = (float8)(0.0f);

    #define BF16_MM(AB, OFF, B0, B1, C0, D0) do { \
        short8 _a = as_short8(vload8(0, &(AB)[(OFF)])); \
        C0 = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B0, C0); \
        D0 = intel_sub_group_bf16_bf16_matrix_mad_k16(_a, B1, D0); \
    } while (0)

    __attribute__((opencl_unroll_hint(1)))
    for (int k0 = 0; k0 < K; k0 += 32) {
        ushort a0[64];
        uint ba_arr[16], bb_arr[16];
        intel_sub_group_2d_block_read_16b_32r16x2c(
            (__global void *)A, a_w, M, a_p, (int2)(a_col_off + k0, tile_m), a0);
        intel_sub_group_2d_block_read_transform_16b_16r16x2c(
            (__global void *)B, b_w, K, b_p, (int2)(tile_n, k0), ba_arr);
        intel_sub_group_2d_block_read_transform_16b_16r16x2c(
            (__global void *)B, b_w, K, b_p, (int2)(tile_n, k0 + 16), bb_arr);

        int8 ba0 = as_int8(vload8(0, &ba_arr[0]));
        int8 ba1 = as_int8(vload8(0, &ba_arr[8]));
        BF16_MM(a0,  0, ba0, ba1, c0, d0);
        BF16_MM(a0,  8, ba0, ba1, c1, d1);
        BF16_MM(a0, 16, ba0, ba1, c2, d2);
        BF16_MM(a0, 24, ba0, ba1, c3, d3);

        int8 bb0 = as_int8(vload8(0, &bb_arr[0]));
        int8 bb1 = as_int8(vload8(0, &bb_arr[8]));
        BF16_MM(a0, 32, bb0, bb1, c0, d0);
        BF16_MM(a0, 40, bb0, bb1, c1, d1);
        BF16_MM(a0, 48, bb0, bb1, c2, d2);
        BF16_MM(a0, 56, bb0, bb1, c3, d3);
    }

    #undef BF16_MM

    uint lane = get_sub_group_local_id();
    int col0 = tile_n + (int)lane;
    int col1 = tile_n + 16 + (int)lane;
    bool out_f32 = (flags & 1u) != 0u;
    bool acc_add = (flags & 2u) != 0u;

    #define STORE_8_F32(ROW_OFF, VC, VD) do { \
        __global float *_Cf = (__global float *)c_addr; \
        float _ac[8] = { (VC).s0, (VC).s1, (VC).s2, (VC).s3, (VC).s4, (VC).s5, (VC).s6, (VC).s7 }; \
        float _ad[8] = { (VD).s0, (VD).s1, (VD).s2, (VD).s3, (VD).s4, (VD).s5, (VD).s6, (VD).s7 }; \
        for (int _r = 0; _r < 8; ++_r) { \
            int _row = tile_m + (ROW_OFF) + _r; \
            if (_row < M) { \
                long _base = (long)_row * (long)ldc + (long)c_col_off; \
                if (col0 < N) _Cf[_base + col0] = acc_add ? (_Cf[_base + col0] + _ac[_r]) : _ac[_r]; \
                if (col1 < N) _Cf[_base + col1] = acc_add ? (_Cf[_base + col1] + _ad[_r]) : _ad[_r]; \
            } \
        } \
    } while (0)

    #define STORE_8_BF16(ROW_OFF, VC, VD) do { \
        __global ushort *_Ch = (__global ushort *)c_addr; \
        float _ac[8] = { (VC).s0, (VC).s1, (VC).s2, (VC).s3, (VC).s4, (VC).s5, (VC).s6, (VC).s7 }; \
        float _ad[8] = { (VD).s0, (VD).s1, (VD).s2, (VD).s3, (VD).s4, (VD).s5, (VD).s6, (VD).s7 }; \
        for (int _r = 0; _r < 8; ++_r) { \
            int _row = tile_m + (ROW_OFF) + _r; \
            if (_row < M) { \
                long _base = (long)_row * (long)ldc + (long)c_col_off; \
                if (col0 < N) { \
                    float _v = acc_add ? (bf16_to_f32(_Ch[_base + col0]) + _ac[_r]) : _ac[_r]; \
                    _Ch[_base + col0] = f32_to_bf16(_v); \
                } \
                if (col1 < N) { \
                    float _v = acc_add ? (bf16_to_f32(_Ch[_base + col1]) + _ad[_r]) : _ad[_r]; \
                    _Ch[_base + col1] = f32_to_bf16(_v); \
                } \
            } \
        } \
    } while (0)

    if (out_f32) {
        STORE_8_F32( 0, c0, d0);
        STORE_8_F32( 8, c1, d1);
        STORE_8_F32(16, c2, d2);
        STORE_8_F32(24, c3, d3);
    } else {
        STORE_8_BF16( 0, c0, d0);
        STORE_8_BF16( 8, c1, d1);
        STORE_8_BF16(16, c2, d2);
        STORE_8_BF16(24, c3, d3);
    }

    #undef STORE_8_F32
    #undef STORE_8_BF16
}
