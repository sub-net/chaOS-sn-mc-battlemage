/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 Block-Load Zero-Barrier M=1..16 NVFP4 XMX DPAS.
 *
 * Reads Xe2-native `Tile16x32` weights (`[N/16, K/32, 4, 16]` `uint`) and scales (`[N/16, K/64, 16]` `uint`):
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)` -> **100% Xe2 occupancy = 64 SGs/core!**)
 *   - **ONE `intel_sub_group_block_read8` = 512 B contiguous GDDR6 burst (`K=64` x 16 cols!)**
 *   - **ONE `intel_sub_group_block_read` = 64 B contiguous scale burst!**
 *   - **2-stage software pipelining + ZERO `s_w` SLM + ZERO barriers inside K-loop (`1 KiB` SLM total)!**
 *   - Hardware 2D block reads stream `X_f16` straight from Xe2's 256 KiB L1 cache.
 *
 * Constraints: `N % 16 == 0`, `K / split_k` multiple of 64, `x_f16` 64-byte aligned.
 * Launch grid: groups_x = ceil(N / 128), groups_y = split_k, groups_z = 1, local = (128, 1, 1).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float ue4m3_to_f32(uint b) {
    uint mag = b & 0x7Fu;
    uint norm = (((mag >> 3) + 120u) << 23) | ((mag & 7u) << 20);
    float sub = (float)mag * (1.0f / 512.0f);
    return (mag < 8u) ? sub : ((mag == 0x7Fu) ? 0.0f : as_float(norm));
}

static inline half e2m1_1x_f16(uint nib) {
    uint m2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    return (half)(as_float(as_uint((float)m2) | ((nib & 8u) << 28)) * 0.5f);
}

static inline int8 unpack_u32x2_to_dpas_b(uint wlo, uint whi, half2 hsc, __local const half2 *lut) {
    return (int8)(
        as_int(lut[ wlo        & 0xFFu] * hsc),
        as_int(lut[(wlo >>  8) & 0xFFu] * hsc),
        as_int(lut[(wlo >> 16) & 0xFFu] * hsc),
        as_int(lut[(wlo >> 24) & 0xFFu] * hsc),
        as_int(lut[ whi        & 0xFFu] * hsc),
        as_int(lut[(whi >>  8) & 0xFFu] * hsc),
        as_int(lut[(whi >> 16) & 0xFFu] * hsc),
        as_int(lut[(whi >> 24) & 0xFFu] * hsc)
    );
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_nvfp4_gemm_m16(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const ushort *x_f16  = (__global const ushort *)desc[1];
    __global const uint *w_data   = (__global const uint *)desc[2];
    __global const uint *w_scales = (__global const uint *)desc[3];
    uint M                        = (uint)(desc[4] & 0xFFFFFFFFul);
    uint N                        = (uint)(desc[4] >> 32);
    uint K                        = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                    = as_float((uint)(desc[5] >> 32));
    uint split_k                  = (uint)(desc[6] & 0xFFFFFFFFul);

    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..127

    __local half2 s_e2m1[256];
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint wg_n    = get_group_id(0);
    uint sk      = get_group_id(1);
    uint n_tiles = N >> 4;
    uint nt_raw  = wg_n * 8u + sg;
    if (nt_raw >= n_tiles) return;

    uint k64_tot    = K >> 6;
    uint k64_per_sk = k64_tot / split_k;
    uint k64_start  = sk * k64_per_sk;
    uint k64_end    = k64_start + k64_per_sk;

    int xb  = (int)(K * 2u);
    int m_i = (int)M;

    __global const uint *wt = w_data   + (ulong)nt_raw * (ulong)(K * 2u);
    __global const uint *st = w_scales + (ulong)nt_raw * (ulong)(K >> 2);

    // Prologue: 1 contiguous 512-byte hardware block load + 1 contiguous 64-byte scale load!
    uint8 pw  = intel_sub_group_block_read8(wt + (ulong)(k64_start * 128u));
    uint  psc = intel_sub_group_block_read(st + (ulong)(k64_start * 16u));

    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint k64 = k64_start; k64 < k64_end; ++k64) {
        uint8 cur = pw;
        uint  csc = psc;

        if (k64 + 1u < k64_end) {
            uint nk = k64 + 1u;
            pw  = intel_sub_group_block_read8(wt + (ulong)(nk * 128u));
            psc = intel_sub_group_block_read(st + (ulong)(nk * 16u));
        }

        int kx0 = (int)(k64 << 6);
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx0, 0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx0, 8), ab1);

        half s0 = (half)ue4m3_to_f32(csc & 0xFFu);
        half s1 = (half)ue4m3_to_f32((csc >> 8) & 0xFFu);
        int8 b0 = unpack_u32x2_to_dpas_b(cur.s0, cur.s1, (half2)(s0, s0), s_e2m1);
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &ab0[0])), b0, c0);
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &ab1[0])), b0, c1);
        int8 b1 = unpack_u32x2_to_dpas_b(cur.s2, cur.s3, (half2)(s1, s1), s_e2m1);
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &ab0[8])), b1, c0);
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &ab1[8])), b1, c1);

        int kx1 = kx0 + 32;
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx1, 0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx1, 8), ab1);

        half s2 = (half)ue4m3_to_f32((csc >> 16) & 0xFFu);
        half s3 = (half)ue4m3_to_f32((csc >> 24) & 0xFFu);
        int8 b2 = unpack_u32x2_to_dpas_b(cur.s4, cur.s5, (half2)(s2, s2), s_e2m1);
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &ab0[0])), b2, c0);
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &ab1[0])), b2, c1);
        int8 b3 = unpack_u32x2_to_dpas_b(cur.s6, cur.s7, (half2)(s3, s3), s_e2m1);
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &ab0[8])), b3, c0);
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &ab1[8])), b3, c1);
    }

    uint gn_out = nt_raw * 16u + lane;
    __global float *out_sk = out_f32 + (ulong)sk * (ulong)M * (ulong)N;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((uint)r < M) out_sk[(ulong)r * (ulong)N + (ulong)gn_out] = c0[r] * w_s2;
        if ((uint)(r + 8) < M) out_sk[(ulong)(r + 8) * (ulong)N + (ulong)gn_out] = c1[r] * w_s2;
    }
}
