/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Persistent SLM256 Half2 Gate+Up + SwiGLU Decode Kernel.
 *
 * Mirrors the 521+ GB/s `gl_lm_head_part` persistent-grid architecture across `w_gu` (`150 MB`):
 *   - 16 SIMD16 subgroups per WG (`local = (256, 1, 1)`), 2 `(gate, up)` pairs/SG = 64 weight rows/WG/iter
 *   - Persistent grid (`grid_x = 4 * xe_cores` -> 128 WGs on B70, 80 WGs on B60 -> exact 4 WGs/core!):
 *     amortizes the 1-time `s_x` + `s_e2m1` init across 312-500 weight rows per WG (**1 barrier total!**)
 *   - `16,000 B` SLM: `s_x[416 * 9]` `half2` (14.6 KiB, zero bank conflicts) + `s_e2m1[256]` (1 KiB)
 *   - 2x-rate `half2` FMA per block-16 with FP32 scale accumulation + `uint4` 256-byte bursts
 *
 * Constraints: inter multiple of 32, K <= 6656 and K multiple of 512 (`inter = 19968`, `K = 6656`).
 * Launch grid: groups_x = grid_x, groups_y = B, groups_z = 1, local = (256, 1, 1).
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: out_f32_ptr  (float [B, inter])
 *   desc[1]: x_f32_ptr    (float [B, K])
 *   desc[2]: w_data_ptr   (uchar [2 * inter, K/2])
 *   desc[3]: w_scales_ptr (uchar [2 * inter, K/16])
 *   desc[4]: (ulong)inter | ((ulong)K << 32)
 *   desc[5]: (ulong)as_uint(w_s2) | ((ulong)grid_x << 32)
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

static inline float dot_u32x2_lut(
    uint wlo, uint whi, __local const half2 *s_e2m1,
    half2 x0, half2 x1, half2 x2, half2 x3,
    half2 x4, half2 x5, half2 x6, half2 x7
) {
    half2 s = s_e2m1[wlo & 0xFFu] * x0;
    s = fma(s_e2m1[(wlo >>  8) & 0xFFu], x1, s);
    s = fma(s_e2m1[(wlo >> 16) & 0xFFu], x2, s);
    s = fma(s_e2m1[(wlo >> 24) & 0xFFu], x3, s);
    s = fma(s_e2m1[whi & 0xFFu],         x4, s);
    s = fma(s_e2m1[(whi >>  8) & 0xFFu], x5, s);
    s = fma(s_e2m1[(whi >> 16) & 0xFFu], x6, s);
    s = fma(s_e2m1[(whi >> 24) & 0xFFu], x7, s);
    return (float)s.s0 + (float)s.s1;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_nvfp4_gate_up_swiglu(
    __global const ulong * restrict desc
) {
    __global float *out_f32         = (__global float *)desc[0];
    __global const float *x_f32     = (__global const float *)desc[1];
    __global const uint *w_data     = (__global const uint *)desc[2];
    __global const ushort *w_scales = (__global const ushort *)desc[3];
    uint inter                      = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                          = (uint)(desc[4] >> 32);
    float w_s2                      = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    uint grid_x                     = (uint)(desc[5] >> 32);

    uint wg   = get_group_id(0);
    uint r    = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local half2 s_x[416 * 9];
    __local half2 s_e2m1[256];
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));

    uint u32_stride    = K >> 3;
    uint u16_sc_stride = K >> 5;
    uint n_pairs       = K >> 5;
    uint pair_stride   = grid_x * 32u; // 16 SGs x 2 pairs/SG = 32 output pairs/WG/iter
    __global const float *xr = x_f32 + (ulong)r * (ulong)K;
    __global float *orow     = out_f32 + (ulong)r * (ulong)inter;

    uint n4 = K >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = vload4(i, xr);
        uint blk = i >> 2;
        uint h2o = (i & 3u) << 1;
        s_x[blk * 9u + h2o + 0u] = (half2)((half)v.s0, (half)v.s1);
        s_x[blk * 9u + h2o + 1u] = (half2)((half)v.s2, (half)v.s3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (uint i0 = (wg * 16u + sg) * 2u; i0 < inter; i0 += pair_stride) {
        uint g0 = i0;
        uint g1 = min(i0 + 1u, inter - 1u);
        uint u0 = g0 + inter;
        uint u1 = g1 + inter;

        __global const uint *wg0   = w_data + (ulong)g0 * (ulong)u32_stride;
        __global const uint *wu0   = w_data + (ulong)u0 * (ulong)u32_stride;
        __global const uint *wg1   = w_data + (ulong)g1 * (ulong)u32_stride;
        __global const uint *wu1   = w_data + (ulong)u1 * (ulong)u32_stride;
        __global const ushort *sg0 = w_scales + (ulong)g0 * (ulong)u16_sc_stride;
        __global const ushort *su0 = w_scales + (ulong)u0 * (ulong)u16_sc_stride;
        __global const ushort *sg1 = w_scales + (ulong)g1 * (ulong)u16_sc_stride;
        __global const ushort *su1 = w_scales + (ulong)u1 * (ulong)u16_sc_stride;

        float acc_g0 = 0.0f, acc_u0 = 0.0f;
        float acc_g1 = 0.0f, acc_u1 = 0.0f;

        __attribute__((opencl_unroll_hint(1)))
        for (uint bp = lane; bp < n_pairs; bp += 16u) {
            uint4 w0 = vload4(bp, wg0);
            uint4 w1 = vload4(bp, wu0);
            uint4 w2 = vload4(bp, wg1);
            uint4 w3 = vload4(bp, wu1);
            uint sc0 = (uint)sg0[bp];
            uint sc1 = (uint)su0[bp];
            uint sc2 = (uint)sg1[bp];
            uint sc3 = (uint)su1[bp];

            uint b0 = (bp * 2u) * 9u;
            half2 x0 = s_x[b0 + 0u], x1 = s_x[b0 + 1u], x2 = s_x[b0 + 2u], x3 = s_x[b0 + 3u];
            half2 x4 = s_x[b0 + 4u], x5 = s_x[b0 + 5u], x6 = s_x[b0 + 6u], x7 = s_x[b0 + 7u];

            acc_g0 = fma(dot_u32x2_lut(w0.s0, w0.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc0 & 0xFFu), acc_g0);
            acc_u0 = fma(dot_u32x2_lut(w1.s0, w1.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc1 & 0xFFu), acc_u0);
            acc_g1 = fma(dot_u32x2_lut(w2.s0, w2.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc2 & 0xFFu), acc_g1);
            acc_u1 = fma(dot_u32x2_lut(w3.s0, w3.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc3 & 0xFFu), acc_u1);

            uint b1 = (bp * 2u + 1u) * 9u;
            x0 = s_x[b1 + 0u]; x1 = s_x[b1 + 1u]; x2 = s_x[b1 + 2u]; x3 = s_x[b1 + 3u];
            x4 = s_x[b1 + 4u]; x5 = s_x[b1 + 5u]; x6 = s_x[b1 + 6u]; x7 = s_x[b1 + 7u];

            acc_g0 = fma(dot_u32x2_lut(w0.s2, w0.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc0 >> 8), acc_g0);
            acc_u0 = fma(dot_u32x2_lut(w1.s2, w1.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc1 >> 8), acc_u0);
            acc_g1 = fma(dot_u32x2_lut(w2.s2, w2.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc2 >> 8), acc_g1);
            acc_u1 = fma(dot_u32x2_lut(w3.s2, w3.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc3 >> 8), acc_u1);
        }

        float vg0 = sub_group_reduce_add(acc_g0) * w_s2;
        float vu0 = sub_group_reduce_add(acc_u0) * w_s2;
        float vg1 = sub_group_reduce_add(acc_g1) * w_s2;
        float vu1 = sub_group_reduce_add(acc_u1) * w_s2;
        if (lane == 0u) {
            orow[i0 + 0u] = (vg0 / (1.0f + native_exp(-vg0))) * vu0;
            if (i0 + 1u < inter) orow[i0 + 1u] = (vg1 / (1.0f + native_exp(-vg1))) * vu1;
        }
    }
}
