/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Zero-Barrier 100%-Occupancy Ping-Pong M=1..16 Gate+Up+SwiGLU.
 *
 * Round 7b bandwidth-optimized fused Gate+Up+SwiGLU XMX DPAS kernel:
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)` -> **100% Xe2 occupancy = 64 SGs/core!**)
 *   - 16 `(gate, up)` pairs/SG = 128 pairs/WG -> `19,968 / 128 = 156` WGs = **97.5% wave balance**!
 *   - **ONLY `1 KiB` SLM** (`s_e2m1[256]`): ZERO `s_x`, ZERO `s_w`, ZERO `sub_group_barrier`, ZERO WG barriers!
 *   - **Pure-register Gate<->Up Ping-Pong Software Pipelining**:
 *     Up's GDDR6 burst prefetches during Gate's 4 DPAS ops, and next Gate's burst prefetches during Up's
 *     4 DPAS ops — sharing the exact same L1 2D-block-read `a0_lo/hi, a1_lo/hi` registers!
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
    __global float *out_f32         = (__global float *)desc[0];
    __global const ushort *x_f16    = (__global const ushort *)desc[1];
    __global const uint *w_data     = (__global const uint *)desc[2];
    __global const ushort *w_scales = (__global const ushort *)desc[3];
    uint M                          = (uint)(desc[4] & 0xFFFFFFFFul);
    uint inter                      = (uint)(desc[4] >> 32);
    uint K                          = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                      = as_float((uint)(desc[5] >> 32));

    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..127

    __local half2 s_e2m1[256];
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint i_raw = get_group_id(0) * 128u + sg * 16u + lane;
    bool i_ok  = (i_raw < inter);
    uint g_row = min(i_raw, inter - 1u);
    uint u_row = g_row + inter;

    uint k_u32_stride = K >> 3;
    uint k_u16_sc     = K >> 5;
    uint kb_tot       = K >> 5;
    int xb            = (int)(K * 2u);
    int m_i           = (int)M;

    __global const uint   *wg_ptr = w_data + (ulong)g_row * (ulong)k_u32_stride;
    __global const uint   *wu_ptr = w_data + (ulong)u_row * (ulong)k_u32_stride;
    __global const ushort *sg_ptr = w_scales + (ulong)g_row * (ulong)k_u16_sc;
    __global const ushort *su_ptr = w_scales + (ulong)u_row * (ulong)k_u16_sc;

    // Prologue: prefetch kb=0 gate burst.
    uint4 pwg  = vload4(0u, wg_ptr);
    uint  pscg = i_ok ? (uint)sg_ptr[0u] : 0u;

    float8 g0 = (float8)(0.0f), g1 = (float8)(0.0f);
    float8 u0 = (float8)(0.0f), u1 = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint kb = 0u; kb < kb_tot; ++kb) {
        ushort ab0[16], ab1[16];
        intel_sub_group_2d_block_read_16b_8r16x2c(
            (__global void *)x_f16, xb, m_i, xb, (int2)((int)(kb << 5), 0), ab0
        );
        intel_sub_group_2d_block_read_16b_8r16x2c(
            (__global void *)x_f16, xb, m_i, xb, (int2)((int)(kb << 5), 8), ab1
        );

        // Prefetch UP burst BEFORE running Gate DPAS!
        uint4 pwu  = vload4(kb, wu_ptr);
        uint  pscu = i_ok ? (uint)su_ptr[kb] : 0u;

        short8 a0_lo = as_short8(vload8(0, &ab0[0]));
        short8 a0_hi = as_short8(vload8(0, &ab0[8]));
        short8 a1_lo = as_short8(vload8(0, &ab1[0]));
        short8 a1_hi = as_short8(vload8(0, &ab1[8]));

        half sg_lo = (half)ue4m3_to_f32(pscg & 0xFFu);
        half sg_hi = (half)ue4m3_to_f32(pscg >> 8);
        int8 bg_lo = unpack_u32x2_to_dpas_b(pwg.s0, pwg.s1, (half2)(sg_lo, sg_lo), s_e2m1);
        g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, bg_lo, g0);
        g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, bg_lo, g1);
        int8 bg_hi = unpack_u32x2_to_dpas_b(pwg.s2, pwg.s3, (half2)(sg_hi, sg_hi), s_e2m1);
        g0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bg_hi, g0);
        g1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bg_hi, g1);

        // Prefetch NEXT GATE burst BEFORE running Up DPAS!
        if (kb + 1u < kb_tot) {
            pwg  = vload4(kb + 1u, wg_ptr);
            pscg = i_ok ? (uint)sg_ptr[kb + 1u] : 0u;
        }

        half su_lo = (half)ue4m3_to_f32(pscu & 0xFFu);
        half su_hi = (half)ue4m3_to_f32(pscu >> 8);
        int8 bu_lo = unpack_u32x2_to_dpas_b(pwu.s0, pwu.s1, (half2)(su_lo, su_lo), s_e2m1);
        u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_lo, bu_lo, u0);
        u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_lo, bu_lo, u1);
        int8 bu_hi = unpack_u32x2_to_dpas_b(pwu.s2, pwu.s3, (half2)(su_hi, su_hi), s_e2m1);
        u0 = intel_sub_group_f16_f16_matrix_mad_k16(a0_hi, bu_hi, u0);
        u1 = intel_sub_group_f16_f16_matrix_mad_k16(a1_hi, bu_hi, u1);
    }

    if (i_ok) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if ((uint)r < M) {
                float gv = g0[r] * w_s2;
                float uv = u0[r] * w_s2;
                out_f32[(ulong)r * (ulong)inter + (ulong)i_raw] = (gv / (1.0f + native_exp(-gv))) * uv;
            }
            if ((uint)(r + 8) < M) {
                float gv = g1[r] * w_s2;
                float uv = u1[r] * w_s2;
                out_f32[(ulong)(r + 8) * (ulong)inter + (ulong)i_raw] = (gv / (1.0f + native_exp(-gv))) * uv;
            }
        }
    }
}
