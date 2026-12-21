/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Tuned Full-Vocab NVFP4 LM Head + Softcap + Gumbel.
 *
 * Evaluates all `V = 202,048` rows of raw ModelOpt NVFP4 `lm_head` (`[202048, 6656]`):
 *   - 16 SIMD16 subgroups per WG (`local = (256, 1, 1)` -> 64 rows/WG per outer step)
 *   - `16 KiB` total SLM: `s_x[416 * 9]` `half2` (14.6 KiB, zero bank conflicts!) + `s_e2m1[256]`
 *     `half2` LUT (1 KiB) + reduction scratch (128 B) -> **ZERO global `x` reads across ~789 rows/WG!**
 *   - 2x-rate `half2` FMA per block-16 with FP32 scale accumulation + `uint4` 256-byte bursts
 *
 * Launch grid: groups_x = grid_x (default 256), groups_y = 1, groups_z = 1, local = (256, 1, 1).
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

static inline float gumbel_noise(ulong seed, uint idx) {
    ulong z = seed + (ulong)idx * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= (z >> 31);
    float u = fmax((float)(z >> 40) * (1.0f / 16777216.0f), 1.0e-7f);
    u = fmin(u, 1.0f - 1.0e-7f);
    return -log(-log(u));
}

static inline float score_logit(
    float raw, uint row, float scale_mul, float softcap, float inv_temp, ulong seed
) {
    float val = raw * scale_mul;
    if (softcap > 0.0f) {
        val = softcap * tanh(val / softcap);
    }
    if (inv_temp > 0.0f) {
        val = val * inv_temp + gumbel_noise(seed, row);
    }
    return val;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_lm_head_part(
    __global const ulong * restrict desc
) {
    __global float *part_vals       = (__global float *)desc[0];
    __global uint *part_ids         = (__global uint *)desc[1];
    __global const float *xr        = (__global const float *)desc[2];
    __global const uint *w_data     = (__global const uint *)desc[3];
    __global const ushort *w_scales = (__global const ushort *)desc[4];
    uint vocab_size                 = (uint)(desc[5] & 0xFFFFFFFFul);
    uint hidden_size                = (uint)(desc[5] >> 32);
    uint grid_x                     = (uint)(desc[6] & 0xFFFFFFFFul);
    float w_s2                      = as_float((uint)(desc[6] >> 32));
    float out_mult                  = as_float((uint)(desc[7] & 0xFFFFFFFFul));
    float softcap                   = as_float((uint)(desc[7] >> 32));
    float inv_temp                  = as_float((uint)(desc[8] & 0xFFFFFFFFul));
    ulong seed                      = desc[9];

    float scale_mul = w_s2 * out_mult;

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local half2 s_x[416 * 9];
    __local half2 s_e2m1[256];
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));

    uint n4 = hidden_size >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = vload4(i, xr);
        uint blk = i >> 2;
        uint h2o = (i & 3u) << 1;
        s_x[blk * 9u + h2o + 0u] = (half2)((half)v.s0, (half)v.s1);
        s_x[blk * 9u + h2o + 1u] = (half2)((half)v.s2, (half)v.s3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint u32_stride    = hidden_size >> 3;
    uint u16_sc_stride = hidden_size >> 5;
    uint n_pairs       = hidden_size >> 5;
    uint row_stride    = grid_x * 64u;

    float best_v = -1.0e30f;
    uint best_id = 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint row0 = (wg * 16u + sg) * 4u; row0 < vocab_size; row0 += row_stride) {
        uint r0 = row0;
        uint r1 = min(row0 + 1u, vocab_size - 1u);
        uint r2 = min(row0 + 2u, vocab_size - 1u);
        uint r3 = min(row0 + 3u, vocab_size - 1u);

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
        for (uint bp = lane; bp < n_pairs; bp += 16u) {
            uint4 w0 = vload4(bp, wr0);
            uint4 w1 = vload4(bp, wr1);
            uint4 w2 = vload4(bp, wr2);
            uint4 w3 = vload4(bp, wr3);
            uint sc0 = (uint)sr0[bp];
            uint sc1 = (uint)sr1[bp];
            uint sc2 = (uint)sr2[bp];
            uint sc3 = (uint)sr3[bp];

            uint b0 = (bp * 2u) * 9u;
            half2 x0 = s_x[b0 + 0u], x1 = s_x[b0 + 1u], x2 = s_x[b0 + 2u], x3 = s_x[b0 + 3u];
            half2 x4 = s_x[b0 + 4u], x5 = s_x[b0 + 5u], x6 = s_x[b0 + 6u], x7 = s_x[b0 + 7u];

            acc0 = fma(dot_u32x2_lut(w0.s0, w0.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc0 & 0xFFu), acc0);
            acc1 = fma(dot_u32x2_lut(w1.s0, w1.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc1 & 0xFFu), acc1);
            acc2 = fma(dot_u32x2_lut(w2.s0, w2.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc2 & 0xFFu), acc2);
            acc3 = fma(dot_u32x2_lut(w3.s0, w3.s1, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc3 & 0xFFu), acc3);

            uint b1 = (bp * 2u + 1u) * 9u;
            x0 = s_x[b1 + 0u]; x1 = s_x[b1 + 1u]; x2 = s_x[b1 + 2u]; x3 = s_x[b1 + 3u];
            x4 = s_x[b1 + 4u]; x5 = s_x[b1 + 5u]; x6 = s_x[b1 + 6u]; x7 = s_x[b1 + 7u];

            acc0 = fma(dot_u32x2_lut(w0.s2, w0.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc0 >> 8), acc0);
            acc1 = fma(dot_u32x2_lut(w1.s2, w1.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc1 >> 8), acc1);
            acc2 = fma(dot_u32x2_lut(w2.s2, w2.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc2 >> 8), acc2);
            acc3 = fma(dot_u32x2_lut(w3.s2, w3.s3, s_e2m1, x0, x1, x2, x3, x4, x5, x6, x7), ue4m3_to_f32(sc3 >> 8), acc3);
        }

        float raw0 = sub_group_reduce_add(acc0);
        float raw1 = sub_group_reduce_add(acc1);
        float raw2 = sub_group_reduce_add(acc2);
        float raw3 = sub_group_reduce_add(acc3);

        if (lane == 0u) {
            float v0 = score_logit(raw0, row0 + 0u, scale_mul, softcap, inv_temp, seed);
            if (v0 > best_v) { best_v = v0; best_id = row0 + 0u; }
            if (row0 + 1u < vocab_size) {
                float v1 = score_logit(raw1, row0 + 1u, scale_mul, softcap, inv_temp, seed);
                if (v1 > best_v) { best_v = v1; best_id = row0 + 1u; }
            }
            if (row0 + 2u < vocab_size) {
                float v2 = score_logit(raw2, row0 + 2u, scale_mul, softcap, inv_temp, seed);
                if (v2 > best_v) { best_v = v2; best_id = row0 + 2u; }
            }
            if (row0 + 3u < vocab_size) {
                float v3 = score_logit(raw3, row0 + 3u, scale_mul, softcap, inv_temp, seed);
                if (v3 > best_v) { best_v = v3; best_id = row0 + 3u; }
            }
        }
    }

    __local float s_v[16];
    __local uint s_i[16];
    if (lane == 0u) {
        s_v[sg] = best_v;
        s_i[sg] = best_id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u && lane == 0u) {
        float bv = s_v[0];
        uint bi  = s_i[0];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) {
            if (s_v[k] > bv) {
                bv = s_v[k];
                bi = s_i[k];
            }
        }
        part_vals[wg] = bv;
        part_ids[wg]  = bi;
    }
}
