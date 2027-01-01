/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) W8A16 VNNI XMX Decode GEMV/GEMM kernel (Milestone 4).
 *
 * Computes row-major Y[M, N] (FP16) = X[M, K] (FP16) * (W_i8[N, K] * W_sc[N])^T for M = 1..8
 * using strictly M-invariant 128-GRF XMX DPAS (same accumulation for M=1 and M=2..8 so
 * speculative verify matches serial decode bit-for-bit):
 *   - 4 SIMD16 subgroups per workgroup (`local = (64, 1, 1)` -> 64 output columns/WG)
 *   - 128 GRF mode (8 hardware threads/EU for full 608 GB/s GDDR6 bandwidth saturation)
 *   - 0 B SLM, 0 barriers, 0 B register spills, 32 B inline payload (zero indirect data)
 *   - 2-stage pipelined `intel_sub_group_block_read8` over pre-packed INT8 VNNI weights
 *   - Hardware `2d_block_read_16b_8r16x2c` on X[M, K] (clamps out-of-range rows to 0)
 *
 * Packed weight buffer layout (`W_packed`, 64-byte aligned):
 *   - `[0 .. N)` as `float`: per-row FP32 weight scales `W_sc[n]` (size `4 * N` bytes, multiple of 64 B)
 *   - `[N ..)` as `uint`: `W_vnni[nb, kb, 128]` where `nb = 0..N/16-1`, `kb = 0..K/32-1`.
 *     For each subgroup tile `(nb, kb)`, `128 uint32` = `8` sequential `uint16` vectors (`q = 0..7`,
 *     `lane = 0..15`): word `q * 16 + lane` packs 4 signed INT8 weights for column `n = nb*16 + lane`
 *     at K offsets `(kb*32 + q*4 + 0..3)` in bytes `0..3` (little-endian).
 *
 * Constraints:
 *   - M in 1..=8, N multiple of 64, K multiple of 32 (base pointers 64-byte aligned).
 *   - Launch grid: groups_x = N / 64, groups_y = 1, groups_z = 1, local = (64, 1, 1).
 *   - `dims` = M | ((N / 16) << 8) | ((K / 32) << 20).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline int8 unpack_i8x16_to_f16_b(uint4 q4) {
    char4 c0 = as_char4(q4.s0);
    char4 c1 = as_char4(q4.s1);
    char4 c2 = as_char4(q4.s2);
    char4 c3 = as_char4(q4.s3);
    half4 h0 = convert_half4(c0);
    half4 h1 = convert_half4(c1);
    half4 h2 = convert_half4(c2);
    half4 h3 = convert_half4(c3);
    return (int8)(
        as_int(h0.lo), as_int(h0.hi),
        as_int(h1.lo), as_int(h1.hi),
        as_int(h2.lo), as_int(h2.hi),
        as_int(h3.lo), as_int(h3.hi)
    );
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void w8a16_gemv(
    __global const ushort * restrict X,
    __global const uint *   restrict W_packed,
    __global ushort *       restrict Y,
    uint dims
) {
    int M      = (int)(dims & 0xFFu);
    int n_blks = (int)((dims >> 8) & 0xFFFu);
    int kb_tot = (int)((dims >> 20) & 0xFFFu);
    int N      = n_blks * 16;
    int K      = kb_tot * 32;

    int sg   = (int)get_sub_group_id();       // 0..3
    int lane = (int)get_sub_group_local_id(); // 0..15
    int nb   = (int)get_group_id(0) * 4 + sg;
    if (nb >= n_blks) return;

    int col = nb * 16 + lane;
    __global const float *W_sc   = (__global const float *)W_packed;
    __global const uint  *W_vnni = W_packed + (ulong)N;
    float sc = W_sc[col];

    __global const uint *wt = W_vnni + (ulong)nb * (ulong)kb_tot * 128ul;
    int xb = K * 2;

    float8 acc = (float8)(0.0f);
    uint8 wv = intel_sub_group_block_read8(wt);

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = 0; kb < kb_tot; ++kb) {
        ushort ab[16];
        intel_sub_group_2d_block_read_16b_8r16x2c(
            (__global void *)X, xb, M, xb, (int2)(kb << 5, 0), ab
        );
        int next_kb = min(kb + 1, kb_tot - 1);
        uint8 wn = intel_sub_group_block_read8(wt + (ulong)next_kb * 128ul);

        short8 a0 = as_short8(vload8(0, &ab[0]));
        short8 a1 = as_short8(vload8(0, &ab[8]));
        acc = intel_sub_group_f16_f16_matrix_mad_k16(a0, unpack_i8x16_to_f16_b(wv.lo), acc);
        acc = intel_sub_group_f16_f16_matrix_mad_k16(a1, unpack_i8x16_to_f16_b(wv.hi), acc);
        wv = wn;
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            Y[(ulong)r * (ulong)N + (ulong)col] = as_ushort((half)(acc[r] * sc));
        }
    }
}
