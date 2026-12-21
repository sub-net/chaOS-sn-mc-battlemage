/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Persistent Split-K SLM256 Half2 NVFP4 Decode Matvec.
 *
 * Mirrors the 522+ GB/s `gl_lm_head_part` architecture with optional `split_k` (`groups_z = 1..3`)
 * so every projection (`w_qkvg`, `w_o`, `w_down`) stays in the single-chunk **1-barrier** fast path
 * and achieves 95%+ wave balance on both B60 (20 Xe2-cores) and B70 (32 Xe2-cores):
 *   - 16 SIMD16 subgroups per WG (`local = (256, 1, 1)`), 4 output rows/SG = 64 rows/WG/iter
 *   - `16,000 B` SLM: `s_x[416 * 9]` `half2` (14.6 KiB, zero bank conflicts) + `s_e2m1[256]` (1 KiB)
 *   - 2x-rate `half2` FMA per block-16 with FP32 scale accumulation + `uint4` 256-byte bursts
 *   - 128 GRF mode (64 hardware threads/Xe2-core), 0 B spills, 0 implicit args
 *
 * Constraints: per-split K <= 6656 and K multiple of `split_k * 512`.
 * Launch grid: groups_x = grid_x, groups_y = B, groups_z = split_k, local = (256, 1, 1).
 *
 * Descriptor (`__global const ulong *desc`, 7 x u64):
 *   desc[0]: out_f32_ptr  (float [split_k, B, N])
 *   desc[1]: x_f32_ptr    (float [B, K])
 *   desc[2]: w_data_ptr   (uchar [N, K/2])
 *   desc[3]: w_scales_ptr (uchar [N, K/16])
 *   desc[4]: (ulong)N | ((ulong)K << 32)
 *   desc[5]: (ulong)as_uint(w_s2) | ((ulong)grid_x << 32)
 *   desc[6]: (ulong)split_k | ((ulong)B << 32)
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
__kernel void gl_nvfp4_matvec(
    __global const ulong * restrict desc
) {
    __global float *out_f32         = (__global float *)desc[0];
    __global const float *x_f32     = (__global const float *)desc[1];
    __global const uint *w_data     = (__global const uint *)desc[2];
    __global const ushort *w_scales = (__global const ushort *)desc[3];
    uint N                          = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                          = (uint)(desc[4] >> 32);
    float w_s2                      = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    uint grid_x                     = (uint)(desc[5] >> 32);
    uint split_k                    = (uint)(desc[6] & 0xFFFFFFFFul);
    uint B                          = (uint)(desc[6] >> 32);

    uint wg   = get_group_id(0);
    uint r    = get_group_id(1);
    uint sk   = get_group_id(2);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local half2 s_x[416 * 9];
    __local half2 s_e2m1[256];
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));

    uint u32_stride    = K >> 3;
    uint u16_sc_stride = K >> 5;
    uint n_pairs       = K >> 5;
    uint p_per_sk      = n_pairs / split_k;
    uint p_base        = sk * p_per_sk;
    uint row_stride    = grid_x * 64u;

    __global const float *xr = x_f32 + (ulong)r * (ulong)K;
    __global float *orow     = out_f32 + ((ulong)sk * (ulong)B + (ulong)r) * (ulong)N;

    // Single-chunk 1-barrier load of this split's X slice (`p_per_sk <= 208` -> <= 6656 elems).
    uint n4      = p_per_sk << 3;
    uint k4_base = p_base << 3;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = vload4(k4_base + i, xr);
        uint blk = i >> 2;
        uint h2o = (i & 3u) << 1;
        s_x[blk * 9u + h2o + 0u] = (half2)((half)v.s0, (half)v.s1);
        s_x[blk * 9u + h2o + 1u] = (half2)((half)v.s2, (half)v.s3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (uint row0 = (wg * 16u + sg) * 4u; row0 < N; row0 += row_stride) {
        uint r0 = row0;
        uint r1 = min(row0 + 1u, N - 1u);
        uint r2 = min(row0 + 2u, N - 1u);
        uint r3 = min(row0 + 3u, N - 1u);

        __global const uint *wr0   = w_data + (ulong)r0 * (ulong)u32_stride;
        __global const uint *wr1   = w_data + (ulong)r1 * (ulong)u32_stride;
        __global const uint *wr2   = w_data + (ulong)r2 * (ulong)u32_stride;
        __global const uint *wr3   = w_data + (ulong)r3 * (ulong)u32_stride;
        __global const ushort *sr0 = w_scales + (ulong)r0 * (ulong)u16_sc_stride;
        __global const ushort *sr1 = w_scales + (ulong)r1 * (ulong)u16_sc_stride;
        __global const ushort *sr2 = w_scales + (ulong)r2 * (ulong)u16_sc_stride;
        __global const ushort *sr3 = w_scales + (ulong)r3 * (ulong)u16_sc_stride;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        __attribute__((opencl_unroll_hint(1)))
        for (uint lp = lane; lp < p_per_sk; lp += 16u) {
            uint bp  = p_base + lp;
            uint4 w0 = vload4(bp, wr0);
            uint4 w1 = vload4(bp, wr1);
            uint4 w2 = vload4(bp, wr2);
            uint4 w3 = vload4(bp, wr3);
            uint sc0 = (uint)sr0[bp];
            uint sc1 = (uint)sr1[bp];
            uint sc2 = (uint)sr2[bp];
            uint sc3 = (uint)sr3[bp];

            uint b0 = (lp * 2u) * 9u;
            half2 x0 = s_x[b0 + 0u], x1 = s_x[b0 + 1u], x2 = s_x[b0 + 2u], x3 = s_x[b0 + 3u];
            half2 x4 = s_x[b0 + 4u], x5 = s_x[b0 + 5u], x6 = s_x[b0 + 6u], x7 = s_x[b0 + 7u];

            acc0 = fma(dot_u32x2_lut(w0.s0, w0.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc0 & 0xFFu), acc0);
            acc1 = fma(dot_u32x2_lut(w1.s0, w1.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc1 & 0xFFu), acc1);
            acc2 = fma(dot_u32x2_lut(w2.s0, w2.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc2 & 0xFFu), acc2);
            acc3 = fma(dot_u32x2_lut(w3.s0, w3.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc3 & 0xFFu), acc3);

            uint b1 = (lp * 2u + 1u) * 9u;
            x0 = s_x[b1 + 0u]; x1 = s_x[b1 + 1u]; x2 = s_x[b1 + 2u]; x3 = s_x[b1 + 3u];
            x4 = s_x[b1 + 4u]; x5 = s_x[b1 + 5u]; x6 = s_x[b1 + 6u]; x7 = s_x[b1 + 7u];

            acc0 = fma(dot_u32x2_lut(w0.s2, w0.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc0 >> 8), acc0);
            acc1 = fma(dot_u32x2_lut(w1.s2, w1.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc1 >> 8), acc1);
            acc2 = fma(dot_u32x2_lut(w2.s2, w2.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc2 >> 8), acc2);
            acc3 = fma(dot_u32x2_lut(w3.s2, w3.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc3 >> 8), acc3);
        }

        float t0 = sub_group_reduce_add(acc0);
        float t1 = sub_group_reduce_add(acc1);
        float t2 = sub_group_reduce_add(acc2);
        float t3 = sub_group_reduce_add(acc3);
        if (lane == 0u) {
            orow[row0 + 0u] = t0 * w_s2;
            if (row0 + 1u < N) orow[row0 + 1u] = t1 * w_s2;
            if (row0 + 2u < N) orow[row0 + 2u] = t2 * w_s2;
            if (row0 + 3u < N) orow[row0 + 3u] = t3 * w_s2;
        }
    }
}
