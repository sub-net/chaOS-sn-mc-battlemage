/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G21 / BMG-G31) Fused W8A16 Gate+Up + SwiGLU Decode GEMV.
 *
 * Computes row-major Y[M, N] (FP16) = SiLU(X[M, K] @ W_gate[N, K]^T) * (X[M, K] @ W_up[N, K]^T)
 * for M = 1..8 in one pass, reading X[M, K] once and avoiding intermediate VRAM write/read traffic
 * on bandwidth-bound 192-bit (B60, 456 GB/s) and 256-bit (B70, 608 GB/s) GDDR6 buses:
 *   - 4 SIMD16 subgroups per workgroup (`local = (64, 1, 1)` -> 64 output columns/WG)
 *   - 128 GRF mode (64 hardware threads/Xe2-core), 0 B SLM, 0 barriers, 0 B register spills
 *   - 28 B inline payload (zero indirect data, zero implicit args)
 *   - Strictly M-invariant (`M=1` serial decode matches `M=2..8` speculative verify bit-for-bit)
 *
 * Packed weight buffer layout (`W_pair`, 64-byte aligned):
 *   - `W_gate` at offset 0 (`N` f32 scales + `(N/16)*(K/32)*128` u32 VNNI words)
 *   - `W_up`   at offset `N + (N/16)*(K/32)*128` u32 words (identical VNNI format as `w8a16_gemv.cl`)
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
__kernel void w8a16_gate_up(
    __global const ushort * restrict X,
    __global const uint *   restrict W_pair,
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
    ulong one_mat_words = (ulong)N + (ulong)n_blks * (ulong)kb_tot * 128ul;

    __global const float *Wg_sc   = (__global const float *)W_pair;
    __global const uint  *Wg_vnni = W_pair + (ulong)N;
    __global const uint  *Wu_base = W_pair + one_mat_words;
    __global const float *Wu_sc   = (__global const float *)Wu_base;
    __global const uint  *Wu_vnni = Wu_base + (ulong)N;

    float sc_g = Wg_sc[col];
    float sc_u = Wu_sc[col];

    ulong tile_off = (ulong)nb * (ulong)kb_tot * 128ul;
    __global const uint *wg_ptr = Wg_vnni + tile_off;
    __global const uint *wu_ptr = Wu_vnni + tile_off;
    int xb = K * 2;

    float8 acc_g = (float8)(0.0f);
    float8 acc_u = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (int kb = 0; kb < kb_tot; ++kb) {
        ushort ab[16];
        intel_sub_group_2d_block_read_16b_8r16x2c(
            (__global void *)X, xb, M, xb, (int2)(kb << 5, 0), ab
        );
        short8 a0 = as_short8(vload8(0, &ab[0]));
        short8 a1 = as_short8(vload8(0, &ab[8]));

        ulong kb_off = (ulong)kb * 128ul;
        uint8 wgv = intel_sub_group_block_read8(wg_ptr + kb_off);
        acc_g = intel_sub_group_f16_f16_matrix_mad_k16(a0, unpack_i8x16_to_f16_b(wgv.lo), acc_g);
        acc_g = intel_sub_group_f16_f16_matrix_mad_k16(a1, unpack_i8x16_to_f16_b(wgv.hi), acc_g);

        uint8 wuv = intel_sub_group_block_read8(wu_ptr + kb_off);
        acc_u = intel_sub_group_f16_f16_matrix_mad_k16(a0, unpack_i8x16_to_f16_b(wuv.lo), acc_u);
        acc_u = intel_sub_group_f16_f16_matrix_mad_k16(a1, unpack_i8x16_to_f16_b(wuv.hi), acc_u);
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < M) {
            float g = acc_g[r] * sc_g;
            float u = acc_u[r] * sc_u;
            float silu = g / (1.0f + native_exp(-g));
            Y[(ulong)r * (ulong)N + (ulong)col] = as_ushort((half)(silu * u));
        }
    }
}
