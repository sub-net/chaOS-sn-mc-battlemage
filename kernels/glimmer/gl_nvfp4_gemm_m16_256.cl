/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 100%-Occupancy 256N 2-Tile-Reuse M=1..16 NVFP4 XMX DPAS.
 *
 * Contiguous 8-SG bursts (`nt0 = wg_n*16 + sg`, `nt1 = nt0 + 8`), `s_ue4m3[128]` LUT, and `block_write`:
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)` -> **100% occupancy = 64 SGs/core!**)
 *   - Eliminates tail waves on `w_qkvg` (`sk=4`: 136 WGs), `w_o` (`sk=4`: 104 WGs), `w_down` (`sk=6`: 156 WGs)
 *   - ZERO `s_w` SLM + ZERO barriers inside K-loop (`1,280 B` SLM total, `128-GRF`, `0` spill, `DPAS=True`)
 *
 * Constraints: `N % 256 == 0`, `(K / split_k) % 64 == 0`, `x_f16` 64-byte aligned.
 * Launch grid: groups_x = ceil(N / 256), groups_y = split_k, groups_z = 1, local = (128, 1, 1).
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
__kernel void gl_nvfp4_gemm_m16_256(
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
    __local half  s_ue4m3[128];
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    s_ue4m3[tid]       = (half)ue4m3_to_f32(tid);
    barrier(CLK_LOCAL_MEM_FENCE);

    uint wg_n    = get_group_id(0);
    uint sk      = get_group_id(1);
    uint n_tiles = N >> 4;
    uint nt0_raw = wg_n * 16u + sg;
    if (nt0_raw >= n_tiles) return;
    uint nt1_raw = nt0_raw + 8u;

    uint k64_tot    = K >> 6;
    uint k64_per_sk = k64_tot / split_k;
    uint k64_start  = sk * k64_per_sk;
    uint k64_end    = k64_start + k64_per_sk;

    int xb  = (int)(K * 2u);
    int m_i = (int)M;

    __global const uint *wt0 = w_data   + (ulong)nt0_raw * (ulong)(K * 2u);
    __global const uint *wt1 = w_data   + (ulong)nt1_raw * (ulong)(K * 2u);
    __global const uint *st0 = w_scales + (ulong)nt0_raw * (ulong)(K >> 2);
    __global const uint *st1 = w_scales + (ulong)nt1_raw * (ulong)(K >> 2);

    uint8 pw0 = intel_sub_group_block_read8(wt0 + (ulong)(k64_start * 128u));
    uint  ps0 = intel_sub_group_block_read(st0 + (ulong)(k64_start * 16u));

    float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
    float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint k64 = k64_start; k64 < k64_end; ++k64) {
        uint8 pw1 = intel_sub_group_block_read8(wt1 + (ulong)(k64 * 128u));
        uint  ps1 = intel_sub_group_block_read(st1 + (ulong)(k64 * 16u));

        int kx0 = (int)(k64 << 6);
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx0, 0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx0, 8), ab1);

        short8 a0l = as_short8(vload8(0, &ab0[0])), a0h = as_short8(vload8(0, &ab0[8]));
        short8 a1l = as_short8(vload8(0, &ab1[0])), a1h = as_short8(vload8(0, &ab1[8]));

        half s0a = s_ue4m3[ps0 & 0x7Fu];
        half s0b = s_ue4m3[(ps0 >> 8) & 0x7Fu];
        int8 b0a = unpack_u32x2_to_dpas_b(pw0.s0, pw0.s1, (half2)(s0a, s0a), s_e2m1);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, b0a, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, b0a, c01);
        int8 b0b = unpack_u32x2_to_dpas_b(pw0.s2, pw0.s3, (half2)(s0b, s0b), s_e2m1);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, b0b, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, b0b, c01);

        half s1a = s_ue4m3[ps1 & 0x7Fu];
        half s1b = s_ue4m3[(ps1 >> 8) & 0x7Fu];
        int8 b1a = unpack_u32x2_to_dpas_b(pw1.s0, pw1.s1, (half2)(s1a, s1a), s_e2m1);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, b1a, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, b1a, c11);
        int8 b1b = unpack_u32x2_to_dpas_b(pw1.s2, pw1.s3, (half2)(s1b, s1b), s_e2m1);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, b1b, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, b1b, c11);

        int kx1 = kx0 + 32;
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx1, 0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx1, 8), ab1);

        a0l = as_short8(vload8(0, &ab0[0])); a0h = as_short8(vload8(0, &ab0[8]));
        a1l = as_short8(vload8(0, &ab1[0])); a1h = as_short8(vload8(0, &ab1[8]));

        half s0c = s_ue4m3[(ps0 >> 16) & 0x7Fu];
        half s0d = s_ue4m3[(ps0 >> 24) & 0x7Fu];
        int8 b0c = unpack_u32x2_to_dpas_b(pw0.s4, pw0.s5, (half2)(s0c, s0c), s_e2m1);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, b0c, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, b0c, c01);
        int8 b0d = unpack_u32x2_to_dpas_b(pw0.s6, pw0.s7, (half2)(s0d, s0d), s_e2m1);
        c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, b0d, c00);
        c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, b0d, c01);

        if (k64 + 1u < k64_end) {
            uint nk = k64 + 1u;
            pw0 = intel_sub_group_block_read8(wt0 + (ulong)(nk * 128u));
            ps0 = intel_sub_group_block_read(st0 + (ulong)(nk * 16u));
        }

        half s1c = s_ue4m3[(ps1 >> 16) & 0x7Fu];
        half s1d = s_ue4m3[(ps1 >> 24) & 0x7Fu];
        int8 b1c = unpack_u32x2_to_dpas_b(pw1.s4, pw1.s5, (half2)(s1c, s1c), s_e2m1);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, b1c, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, b1c, c11);
        int8 b1d = unpack_u32x2_to_dpas_b(pw1.s6, pw1.s7, (half2)(s1d, s1d), s_e2m1);
        c10 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, b1d, c10);
        c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, b1d, c11);
    }

    ulong c0_base = (ulong)(nt0_raw * 16u);
    ulong c1_base = (ulong)(nt1_raw * 16u);
    __global uint *out_sk = (__global uint *)(out_f32 + (ulong)sk * (ulong)M * (ulong)N);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((uint)r < M) {
            ulong ro = (ulong)r * (ulong)N;
            intel_sub_group_block_write(out_sk + ro + c0_base, as_uint(c00[r] * w_s2));
            intel_sub_group_block_write(out_sk + ro + c1_base, as_uint(c10[r] * w_s2));
        }
        if ((uint)(r + 8) < M) {
            ulong ro = (ulong)(r + 8) * (ulong)N;
            intel_sub_group_block_write(out_sk + ro + c0_base, as_uint(c01[r] * w_s2));
            intel_sub_group_block_write(out_sk + ro + c1_base, as_uint(c11[r] * w_s2));
        }
    }
}
