/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 Dynamic 2-Tap Conv Projection (`BF16 XMX DPAS`).
 *
 * Computes `coeff_part[sk, 16, 1664] = X[16, 6656] @ proj_bf16[1664, 6656]^T` using native Xe2
 * BF16 XMX DPAS (`intel_sub_group_bf16_bf16_matrix_mad_k16`):
 *   - Macro-tile: 16M x 32N x 64K across 8 SIMD16 subgroups (`local = (128, 1, 1)`, 2 N-SGs x 4 K-SGs)
 *   - `6 KiB` SLM (`s_x[16*64]` bf16 = 2 KiB + `s_w[32*32]` VNNI bf16x2 = 4 KiB; reused for K-reduce)
 *   - 52 N-tiles x `split_k = 2` = 104 WGs, 128-GRF, 0 B spills, 0 implicit args
 *
 * Launch grid: groups_x = ceil(N / 32), groups_y = split_k, groups_z = 1, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 5 x u64):
 *   desc[0]: coeff_part_ptr (float [split_k, M, N])
 *   desc[1]: x_in_ptr       (float [M, K])
 *   desc[2]: proj_bf16_ptr  (ushort [N, K])
 *   desc[3]: (ulong)M | ((ulong)N << 32)
 *   desc[4]: (ulong)K | ((ulong)split_k << 32)
 */

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_df_conv2_proj_pre(
    __global const ulong * restrict desc
) {
    __global float *coeff_part     = (__global float *)desc[0];
    __global const float *x_in     = (__global const float *)desc[1];
    __global const uint *proj_u32  = (__global const uint *)desc[2];
    uint M                         = (uint)(desc[3] & 0xFFFFFFFFul);
    uint N                         = (uint)(desc[3] >> 32);
    uint K                         = (uint)(desc[4] & 0xFFFFFFFFul);
    uint split_k                   = (uint)(desc[4] >> 32);

    uint wg_n = get_group_id(0);
    uint sk   = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    uint sg_n = sg & 1u;  // 0..1 -> 16 cols each (32N)
    uint sg_k = sg >> 1;  // 0..3 -> 16 K each (64K)

    uint k_per_sk = K / split_k;
    uint k_start  = sk * k_per_sk;
    uint k_end    = k_start + k_per_sk;
    uint n_base   = wg_n * 32u;

    // 10 KiB SLM: s_x[16*64] bf16 (2 KiB) + s_w[32*32] VNNI bf16x2 (4 KiB) + s_red[4*16*32] (8 KiB -> union!).
    // Use s_red[4 * 16 * 32] = 8 KiB as union with s_w[32 * 32] = 4 KiB -> total 10 KiB!
    __local ushort s_x[16 * 64];
    __local uint   s_w[4 * 16 * 32]; // first 1024 uints used for s_w[32][32], all 2048 for FP32 reduce!

    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);

    uint k_u32_stride = K >> 1;

    // Cooperative X load: 128 threads x 8 floats = 1024 floats = 16M x 64K.
    uint xm_row = tid >> 3;        // 0..15
    uint xk_off = (tid & 7u) * 8u; // 0..56
    __global const float *x_row_ptr = x_in + (ulong)min(xm_row, M - 1u) * (ulong)K + (ulong)xk_off;
    uint xdst = xm_row * 64u + xk_off;

    // Cooperative W load: 32 rows x 4 lanes/row = 128 threads!
    // Each thread reads uint8 (32B = 16 bf16 = 8 bf16x2 pairs) -> 4 lanes = 128B/row coalesced!
    uint wn_loc = tid >> 2; // 0..31
    uint wk_loc = tid & 3u; // 0..3 (4 x 8 pairs = 32 pairs = 64K!)
    uint gn_raw = n_base + wn_loc;
    uint gn     = min(gn_raw, N - 1u);
    __global const uint *w_row_ptr = proj_u32 + (ulong)gn * (ulong)k_u32_stride;
    uint kp0    = wk_loc * 8u;
    uint wcol   = wn_loc ^ (wk_loc << 3);

    uint sn_col  = sg_n * 16u + lane;
    uint ks_base = sg_k * 16u;
    uint rcol    = sn_col ^ (sg_k << 3);

    __attribute__((opencl_unroll_hint(1)))
    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        if (xm_row < M) {
            __global const float *xp = x_row_ptr + (ulong)k0;
            float4 v0 = vload4(0, xp);
            float4 v1 = vload4(1, xp);
            s_x[xdst + 0u] = f32_to_bf16(v0.s0); s_x[xdst + 1u] = f32_to_bf16(v0.s1);
            s_x[xdst + 2u] = f32_to_bf16(v0.s2); s_x[xdst + 3u] = f32_to_bf16(v0.s3);
            s_x[xdst + 4u] = f32_to_bf16(v1.s0); s_x[xdst + 5u] = f32_to_bf16(v1.s1);
            s_x[xdst + 6u] = f32_to_bf16(v1.s2); s_x[xdst + 7u] = f32_to_bf16(v1.s3);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) s_x[xdst + j] = 0u;
        }

        uint woff = (k0 >> 1) + wk_loc * 8u;
        if (gn_raw < N) {
            uint4 p0 = vload4(0, w_row_ptr + woff);
            uint4 p1 = vload4(1, w_row_ptr + woff);
            s_w[(kp0 + 0u) * 32u + wcol] = p0.s0; s_w[(kp0 + 1u) * 32u + wcol] = p0.s1;
            s_w[(kp0 + 2u) * 32u + wcol] = p0.s2; s_w[(kp0 + 3u) * 32u + wcol] = p0.s3;
            s_w[(kp0 + 4u) * 32u + wcol] = p1.s0; s_w[(kp0 + 5u) * 32u + wcol] = p1.s1;
            s_w[(kp0 + 6u) * 32u + wcol] = p1.s2; s_w[(kp0 + 7u) * 32u + wcol] = p1.s3;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) s_w[(kp0 + j) * 32u + wcol] = 0u;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        uint kp = ks_base >> 1;
        int8 b0 = (int8)(
            (int)s_w[(kp + 0u) * 32u + rcol], (int)s_w[(kp + 1u) * 32u + rcol],
            (int)s_w[(kp + 2u) * 32u + rcol], (int)s_w[(kp + 3u) * 32u + rcol],
            (int)s_w[(kp + 4u) * 32u + rcol], (int)s_w[(kp + 5u) * 32u + rcol],
            (int)s_w[(kp + 6u) * 32u + rcol], (int)s_w[(kp + 7u) * 32u + rcol]
        );
        short8 a0 = as_short8((ushort8)(
            s_x[0u * 64u + ks_base + lane], s_x[1u * 64u + ks_base + lane],
            s_x[2u * 64u + ks_base + lane], s_x[3u * 64u + ks_base + lane],
            s_x[4u * 64u + ks_base + lane], s_x[5u * 64u + ks_base + lane],
            s_x[6u * 64u + ks_base + lane], s_x[7u * 64u + ks_base + lane]
        ));
        c0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, b0, c0);
        short8 a1 = as_short8((ushort8)(
            s_x[ 8u * 64u + ks_base + lane], s_x[ 9u * 64u + ks_base + lane],
            s_x[10u * 64u + ks_base + lane], s_x[11u * 64u + ks_base + lane],
            s_x[12u * 64u + ks_base + lane], s_x[13u * 64u + ks_base + lane],
            s_x[14u * 64u + ks_base + lane], s_x[15u * 64u + ks_base + lane]
        ));
        c1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b0, c1);

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    __local float *s_red = (__local float *)s_w;
    uint rbase = sg_k * 512u + sn_col;
    s_red[rbase +  0u * 32u] = c0.s0; s_red[rbase +  1u * 32u] = c0.s1;
    s_red[rbase +  2u * 32u] = c0.s2; s_red[rbase +  3u * 32u] = c0.s3;
    s_red[rbase +  4u * 32u] = c0.s4; s_red[rbase +  5u * 32u] = c0.s5;
    s_red[rbase +  6u * 32u] = c0.s6; s_red[rbase +  7u * 32u] = c0.s7;
    s_red[rbase +  8u * 32u] = c1.s0; s_red[rbase +  9u * 32u] = c1.s1;
    s_red[rbase + 10u * 32u] = c1.s2; s_red[rbase + 11u * 32u] = c1.s3;
    s_red[rbase + 12u * 32u] = c1.s4; s_red[rbase + 13u * 32u] = c1.s5;
    s_red[rbase + 14u * 32u] = c1.s6; s_red[rbase + 15u * 32u] = c1.s7;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_k == 0u) {
        uint out_c = n_base + sn_col;
        if (out_c < N) {
            __global float *out_sk = coeff_part + (ulong)sk * (ulong)M * (ulong)N;
            #pragma unroll
            for (uint rm = 0u; rm < 16u; ++rm) {
                if (rm < M) {
                    uint idx = rm * 32u + sn_col;
                    float sum = s_red[idx] + s_red[512u + idx] + s_red[1024u + idx] + s_red[1536u + idx];
                    out_sk[(ulong)rm * (ulong)N + (ulong)out_c] = sum;
                }
            }
        }
    }
}
