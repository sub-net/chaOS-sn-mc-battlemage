/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G21 / BMG-G31) W4A16 VNNI XMX Decode GEMV/GEMM kernel.
 *
 * Computes row-major Y[M, N] (FP16) = X[M, K] (FP16) * (W_q4[N, K] * W_sc[N, K/32])^T for M = 1..8
 * using strictly M-invariant 128-GRF XMX DPAS with 4-bit symmetric group-32 weights (0.5625 B/wt,
 * cutting GDDR6 weight traffic ~1.8x vs W8A16 on 192-bit B60 456 GB/s and fitting 2x larger models
 * inside 24 GiB VRAM):
 *   - 4 SIMD16 subgroups per workgroup (`local = (64, 1, 1)` -> 64 output columns/WG)
 *   - 128 GRF mode (64 hardware threads/Xe2-core), 0 B SLM, 0 barriers, 0 B register spills
 *   - 28 B inline payload (zero indirect data, zero implicit args)
 *   - 2-stage pipelined `intel_sub_group_block_read4` (256 B/tile) + planar FP16 group scales
 *
 * Packed weight buffer layout (`W_q4`, 64-byte aligned):
 *   - `[0 .. (N/16)*(K/32)*16)` as `ushort`: planar FP16 group-32 scales `W_sc[nb, kb, lane]`
 *     (since N % 64 == 0, `(N/16)*(K/32)*32` bytes is always a multiple of 128 B).
 *   - Followed by `[N/16, K/32, 64]` `uint`: for subgroup tile `(nb, kb)`, 4 sequential `uint16`
 *     vectors (`q = 0..3`, `lane = 0..15`). Word `q * 16 + lane` packs 8 unsigned 4-bit nibbles
 *     `n_j in 0..15` representing signed weight `(int)n_j - 8` (`[-8, +7]`) for column
 *     `n = nb*16 + lane` at K offsets `(kb*32 + q*8 + 0..7)` in nibbles `0..7` (little-endian).
 *
 * Constraints:
 *   - M in 1..=8, N multiple of 64, K multiple of 32 (base pointers 64-byte aligned).
 *   - Launch grid: groups_x = N / 64, groups_y = 1, groups_z = 1, local = (64, 1, 1).
 *   - `dims` = M | ((N / 16) << 8) | ((K / 32) << 20).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline int8 unpack_u4x16_to_f16_b(uint2 q2) {
    uint w0 = q2.s0;
    uint w1 = q2.s1;
    int4 i0 = (int4)(
        (int)(w0 & 0xFu) - 8,
        (int)((w0 >> 4) & 0xFu) - 8,
        (int)((w0 >> 8) & 0xFu) - 8,
        (int)((w0 >> 12) & 0xFu) - 8
    );
    int4 i1 = (int4)(
        (int)((w0 >> 16) & 0xFu) - 8,
        (int)((w0 >> 20) & 0xFu) - 8,
        (int)((w0 >> 24) & 0xFu) - 8,
        (int)((w0 >> 28) & 0xFu) - 8
    );
    int4 i2 = (int4)(
        (int)(w1 & 0xFu) - 8,
        (int)((w1 >> 4) & 0xFu) - 8,
        (int)((w1 >> 8) & 0xFu) - 8,
        (int)((w1 >> 12) & 0xFu) - 8
    );
    int4 i3 = (int4)(
        (int)((w1 >> 16) & 0xFu) - 8,
        (int)((w1 >> 20) & 0xFu) - 8,
        (int)((w1 >> 24) & 0xFu) - 8,
        (int)((w1 >> 28) & 0xFu) - 8
    );
    half4 h0 = convert_half4(i0);
    half4 h1 = convert_half4(i1);
    half4 h2 = convert_half4(i2);
    half4 h3 = convert_half4(i3);
    return (int8)(
        as_int(h0.lo), as_int(h0.hi),
        as_int(h1.lo), as_int(h1.hi),
        as_int(h2.lo), as_int(h2.hi),
        as_int(h3.lo), as_int(h3.hi)
    );
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void w4a16_gemv(
    __global const ushort * restrict X,
    __global const uint *   restrict W_q4,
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
    ulong total_tiles = (ulong)n_blks * (ulong)kb_tot;
    __global const ushort *W_sc   = (__global const ushort *)W_q4;
    __global const uint   *W_vnni = W_q4 + total_tiles * 8ul;

    ulong tile_base = (ulong)nb * (ulong)kb_tot;
    __global const ushort *sc_ptr = W_sc + tile_base * 16ul;
    __global const uint   *wt_ptr = W_vnni + tile_base * 64ul;
    int xb = K * 2;

    float8 acc = (float8)(0.0f);
    uint4 wv = intel_sub_group_block_read4(wt_ptr);
    ushort sv = intel_sub_group_block_read_us(sc_ptr);

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = 0; kb < kb_tot; ++kb) {
        ushort ab[16];
        intel_sub_group_2d_block_read_16b_8r16x2c(
            (__global void *)X, xb, M, xb, (int2)(kb << 5, 0), ab
        );
        int next_kb = min(kb + 1, kb_tot - 1);
        uint4 wn  = intel_sub_group_block_read4(wt_ptr + (ulong)next_kb * 64ul);
        ushort sn = intel_sub_group_block_read_us(sc_ptr + (ulong)next_kb * 16ul);

        short8 a0 = as_short8(vload8(0, &ab[0]));
        short8 a1 = as_short8(vload8(0, &ab[8]));
        float8 blk = intel_sub_group_f16_f16_matrix_mad_k16(
            a0, unpack_u4x16_to_f16_b(wv.lo), (float8)(0.0f)
        );
        blk = intel_sub_group_f16_f16_matrix_mad_k16(
            a1, unpack_u4x16_to_f16_b(wv.hi), blk
        );
        acc = fma((float8)((float)as_half(sv)), blk, acc);
        wv = wn;
        sv = sn;
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            Y[(ulong)r * (ulong)N + (ulong)col] = as_ushort((half)(acc[r]));
        }
    }
}
