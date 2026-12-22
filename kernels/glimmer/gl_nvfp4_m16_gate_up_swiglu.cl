/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 Block-Load Fused M=1..16 Gate+Up+SwiGLU.
 *
 * Reads Xe2-native `Tile16x32` weights (`[2*inter/16, K/32, 4, 16]`) and scales (`[2*inter/16, K/64, 16]`):
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)` -> 100% Xe2 occupancy, `156` WGs = 97.5% wave balance!)
 *   - **512-byte contiguous hardware block loads (`intel_sub_group_block_read8`) + Gate<->Up Ping-Pong!**
 *   - **ZERO `s_w` SLM + ZERO barriers inside K-loop (`1 KiB` SLM total, `128-GRF`, `0` spills)!**
 *
 * Launch grid: groups_x = ceil(inter / 128), groups_y = 1, groups_z = 1, local = (128, 1, 1).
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
__kernel void gl_nvfp4_m16_gate_up_swiglu(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const ushort *x_f16  = (__global const ushort *)desc[1];
    __global const uint *w_data   = (__global const uint *)desc[2];
    __global const uint *w_scales = (__global const uint *)desc[3];
    uint M                        = (uint)(desc[4] & 0xFFFFFFFFul);
    uint inter                    = (uint)(desc[4] >> 32);
    uint K                        = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                    = as_float((uint)(desc[5] >> 32));

    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..127

    __local half2 s_e2m1[256];
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint inter_tiles = inter >> 4;
    uint nt          = get_group_id(0) * 8u + sg;
    if (nt >= inter_tiles) return;

    uint k64_tot = K >> 6;
    int xb       = (int)(K * 2u);
    int m_i      = (int)M;

    __global const uint *wt_g = w_data   + (ulong)nt * (ulong)(K * 2u);
    __global const uint *wt_u = w_data   + (ulong)(nt + inter_tiles) * (ulong)(K * 2u);
    __global const uint *st_g = w_scales + (ulong)nt * (ulong)(K >> 2);
    __global const uint *st_u = w_scales + (ulong)(nt + inter_tiles) * (ulong)(K >> 2);

    // Prologue: prefetch k64=0 gate (512 B contiguous + 64 B scale).
    uint8 pwg  = intel_sub_group_block_read8(wt_g);
    uint  pscg = intel_sub_group_block_read(st_g);

    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f);
    float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint k64 = 0u; k64 < k64_tot; ++k64) {
        // Prefetch UP (512 B contiguous) BEFORE running Gate's 8 DPAS ops!
        uint8 pwu  = intel_sub_group_block_read8(wt_u + (ulong)(k64 * 128u));
        uint  pscu = intel_sub_group_block_read(st_u + (ulong)(k64 * 16u));

        int kx0 = (int)(k64 << 6);
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx0, 0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx0, 8), ab1);

        short8 a0l = as_short8(vload8(0, &ab0[0]));
        short8 a0h = as_short8(vload8(0, &ab0[8]));
        short8 a1l = as_short8(vload8(0, &ab1[0]));
        short8 a1h = as_short8(vload8(0, &ab1[8]));

        half sg0 = (half)ue4m3_to_f32(pscg & 0xFFu);
        half sg1 = (half)ue4m3_to_f32((pscg >> 8) & 0xFFu);
        int8 bg0 = unpack_u32x2_to_dpas_b(pwg.s0, pwg.s1, (half2)(sg0, sg0), s_e2m1);
        g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, bg0, g0);
        g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, bg0, g1);
        int8 bg1 = unpack_u32x2_to_dpas_b(pwg.s2, pwg.s3, (half2)(sg1, sg1), s_e2m1);
        g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, bg1, g0);
        g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, bg1, g1);

        half su0 = (half)ue4m3_to_f32(pscu & 0xFFu);
        half su1 = (half)ue4m3_to_f32((pscu >> 8) & 0xFFu);
        int8 bu0 = unpack_u32x2_to_dpas_b(pwu.s0, pwu.s1, (half2)(su0, su0), s_e2m1);
        u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, bu0, u0);
        u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, bu0, u1);
        int8 bu1 = unpack_u32x2_to_dpas_b(pwu.s2, pwu.s3, (half2)(su1, su1), s_e2m1);
        u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, bu1, u0);
        u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, bu1, u1);

        // Second half (k64*64 + 32): reuse pwg.s4..s7, then prefetch next k64+1 gate BEFORE Up's second half!
        int kx1 = kx0 + 32;
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx1, 0), ab0);
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx1, 8), ab1);

        a0l = as_short8(vload8(0, &ab0[0]));
        a0h = as_short8(vload8(0, &ab0[8]));
        a1l = as_short8(vload8(0, &ab1[0]));
        a1h = as_short8(vload8(0, &ab1[8]));

        half sg2 = (half)ue4m3_to_f32((pscg >> 16) & 0xFFu);
        half sg3 = (half)ue4m3_to_f32((pscg >> 24) & 0xFFu);
        int8 bg2 = unpack_u32x2_to_dpas_b(pwg.s4, pwg.s5, (half2)(sg2, sg2), s_e2m1);
        g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, bg2, g0);
        g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, bg2, g1);
        int8 bg3 = unpack_u32x2_to_dpas_b(pwg.s6, pwg.s7, (half2)(sg3, sg3), s_e2m1);
        g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, bg3, g0);
        g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, bg3, g1);

        if (k64 + 1u < k64_tot) {
            uint nk = k64 + 1u;
            pwg  = intel_sub_group_block_read8(wt_g + (ulong)(nk * 128u));
            pscg = intel_sub_group_block_read(st_g + (ulong)(nk * 16u));
        }

        half su2 = (half)ue4m3_to_f32((pscu >> 16) & 0xFFu);
        half su3 = (half)ue4m3_to_f32((pscu >> 24) & 0xFFu);
        int8 bu2 = unpack_u32x2_to_dpas_b(pwu.s4, pwu.s5, (half2)(su2, su2), s_e2m1);
        u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, bu2, u0);
        u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, bu2, u1);
        int8 bu3 = unpack_u32x2_to_dpas_b(pwu.s6, pwu.s7, (half2)(su3, su3), s_e2m1);
        u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, bu3, u0);
        u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, bu3, u1);
    }

    uint i_out = nt * 16u + lane;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((uint)r < M) {
            float gv = g0[r] * w_s2;
            float uv = u0[r] * w_s2;
            out_f32[(ulong)r * (ulong)inter + (ulong)i_out] = (gv / (1.0f + native_exp(-gv))) * uv;
        }
        if ((uint)(r + 8) < M) {
            float gv = g1[r] * w_s2;
            float uv = u1[r] * w_s2;
            out_f32[(ulong)(r + 8) * (ulong)inter + (ulong)i_out] = (gv / (1.0f + native_exp(-gv))) * uv;
        }
    }
}
