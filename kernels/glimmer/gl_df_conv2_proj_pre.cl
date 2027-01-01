/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Zero-SLM Zero-Barrier Tile16x16 BF16 XMX DPAS Conv2 Proj.
 *
 * Computes `coeff_part[sk, 16, 1664] = X_bf16[16, 6656] @ proj_tile16[1664, 6656]^T` at peak GDDR6 BW:
 *   - **0 B SLM! 0 WG barriers! 100% occupancy (`local = (128, 1, 1)` = 64 SGs/core)!**
 *   - Uses `Tile16x16` BF16 VNNI layout (`[N/16, K/16, 8, 16]` uint, repacked once at `ModelFinalize` in <2 ms):
 *     each `intel_sub_group_block_read8` loads an entire `16N x 16K` DPAS B-tile directly into `int8` with
 *     ZERO unpacking, ZERO SLM, and 2x-MLP ping-pong across `K_STEP = 32`!
 *   - `13` N-WGs (`1664 / 128`) x `split_k = 8` = `104` WGs (`3.25` waves on B70, `5.2` waves on B60)!
 *
 * Constraints: `N % 128 == 0`, `(K / split_k) % 32 == 0`, `x_bf16` 64-byte aligned.
 * Launch grid: groups_x = ceil(N / 128), groups_y = split_k, groups_z = 1, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 5 x u64):
 *   desc[0]: coeff_part_ptr   (float [split_k, M, N])
 *   desc[1]: x_bf16_ptr       (ushort [M, K], BF16)
 *   desc[2]: proj_tile16_ptr  (uint [N/16, K/16, 8, 16], BF16 VNNI)
 *   desc[3]: (ulong)M | ((ulong)N << 32)
 *   desc[4]: (ulong)K | ((ulong)split_k << 32)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_df_conv2_proj_pre(
    __global const ulong * restrict desc
) {
    __global float *coeff_part       = (__global float *)desc[0];
    __global const ushort *x_bf16    = (__global const ushort *)desc[1];
    __global const uint *proj_tile16 = (__global const uint *)desc[2];
    uint M                           = (uint)(desc[3] & 0xFFFFFFFFul);
    uint N                           = (uint)(desc[3] >> 32);
    uint K                           = (uint)(desc[4] & 0xFFFFFFFFul);
    uint split_k                     = (uint)(desc[4] >> 32);

    uint wg_n = get_group_id(0);
    uint sk   = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15

    uint n_tiles = N >> 4;
    uint nt      = wg_n * 8u + sg;
    if (nt >= n_tiles) return;

    uint k32_tot    = K >> 5;
    uint k32_per_sk = k32_tot / split_k;
    uint k32_start  = sk * k32_per_sk;
    uint k32_end    = k32_start + k32_per_sk;

    int xb  = (int)(K * 2u);
    int m_i = (int)M;

    __global const uint *wt = proj_tile16 + (ulong)nt * (ulong)(K * 8u);
    uint8 pw0 = intel_sub_group_block_read8(wt + (ulong)(k32_start * 256u));

    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint k32 = k32_start; k32 < k32_end; ++k32) {
        uint8 pw1 = intel_sub_group_block_read8(wt + (ulong)(k32 * 256u + 128u));

        int kx = (int)(k32 << 5);
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_bf16, xb, m_i, xb, (int2)(kx, 0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_bf16, xb, m_i, xb, (int2)(kx, 8), ab1);

        short8 a0l = as_short8(vload8(0, &ab0[0]));
        short8 a0h = as_short8(vload8(0, &ab0[8]));
        short8 a1l = as_short8(vload8(0, &ab1[0]));
        short8 a1h = as_short8(vload8(0, &ab1[8]));

        c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0l, as_int8(pw0), c0);
        c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1l, as_int8(pw0), c1);

        if (k32 + 1u < k32_end) {
            pw0 = intel_sub_group_block_read8(wt + (ulong)((k32 + 1u) * 256u));
        }

        c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0h, as_int8(pw1), c0);
        c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1h, as_int8(pw1), c1);
    }

    uint gn = nt * 16u + lane;
    __global float *out_sk = coeff_part + (ulong)sk * (ulong)M * (ulong)N;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((uint)r < M)       out_sk[(ulong)r * (ulong)N + (ulong)gn]       = c0[r];
        if ((uint)(r + 8) < M) out_sk[(ulong)(r + 8) * (ulong)N + (ulong)gn] = c1[r];
    }
}
