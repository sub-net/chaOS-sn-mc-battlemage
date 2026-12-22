/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 Full-Vocab NVFP4 LM Head + Softcap + Gumbel.
 *
 * Reads Xe2-native `Tile16x32` `lm_head` (`[202048/16, 6656/32, 4, 16]`):
 *   - 16 SIMD16 subgroups per WG (`local = (256, 1, 1)`), 2 N-tiles/SG = 512 vocab rows/WG/iter
 *   - **512-byte contiguous hardware block loads (`intel_sub_group_block_read8`) + 2x MLP pipelining!**
 *   - Broadcast `s_x[3328]` `half2` (13 KiB, 0 bank conflicts) + **ZERO `sub_group_reduce_add` in loop!**
 *   - Each lane maintains its own `(best_v, best_id)` across all ~789 vocab rows; 1 final WG reduction!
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

static inline float dot_u32x2_bcast(
    uint wlo, uint whi, __local const half2 *s_e2m1, __local const half2 *sx
) {
    half2 s = s_e2m1[wlo & 0xFFu] * sx[0];
    s = fma(s_e2m1[(wlo >>  8) & 0xFFu], sx[1], s);
    s = fma(s_e2m1[(wlo >> 16) & 0xFFu], sx[2], s);
    s = fma(s_e2m1[(wlo >> 24) & 0xFFu], sx[3], s);
    s = fma(s_e2m1[whi & 0xFFu],         sx[4], s);
    s = fma(s_e2m1[(whi >>  8) & 0xFFu], sx[5], s);
    s = fma(s_e2m1[(whi >> 16) & 0xFFu], sx[6], s);
    s = fma(s_e2m1[(whi >> 24) & 0xFFu], sx[7], s);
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
    __global float *part_vals     = (__global float *)desc[0];
    __global uint *part_ids       = (__global uint *)desc[1];
    __global const float *xr      = (__global const float *)desc[2];
    __global const uint *w_data   = (__global const uint *)desc[3];
    __global const uint *w_scales = (__global const uint *)desc[4];
    uint vocab_size               = (uint)(desc[5] & 0xFFFFFFFFul);
    uint hidden_size              = (uint)(desc[5] >> 32);
    uint grid_x                   = (uint)(desc[6] & 0xFFFFFFFFul);
    float w_s2                    = as_float((uint)(desc[6] >> 32));
    float out_mult                = as_float((uint)(desc[7] & 0xFFFFFFFFul));
    float softcap                 = as_float((uint)(desc[7] >> 32));
    float inv_temp                = as_float((uint)(desc[8] & 0xFFFFFFFFul));
    ulong seed                    = desc[9];

    float scale_mul = w_s2 * out_mult;

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..255

    __local half2 s_x[3328];    // 13,312 B
    __local half2 s_e2m1[256];  //  1,024 B
    __local float s_v[256];     //  1,024 B
    __local uint  s_i[256];     //  1,024 B -> 16,384 B exact!

    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));

    uint n4 = hidden_size >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = vload4(i, xr);
        s_x[i * 2u + 0u] = (half2)((half)v.s0, (half)v.s1);
        s_x[i * 2u + 1u] = (half2)((half)v.s2, (half)v.s3);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint v_tiles     = vocab_size >> 4;
    uint k64_tot     = hidden_size >> 6;
    uint tile_stride = grid_x * 32u; // 16 SGs x 2 N-tiles/SG = 32 N-tiles = 512 vocab rows/WG/iter

    float best_v = -1.0e30f;
    uint  best_id = 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint nt0 = (wg * 16u + sg) * 2u; nt0 < v_tiles; nt0 += tile_stride) {
        uint nt1_raw = nt0 + 1u;
        bool nt1_ok  = (nt1_raw < v_tiles);
        uint nt1     = nt1_ok ? nt1_raw : nt0;

        __global const uint *wt0 = w_data   + (ulong)nt0 * (ulong)(hidden_size * 2u);
        __global const uint *wt1 = w_data   + (ulong)nt1 * (ulong)(hidden_size * 2u);
        __global const uint *st0 = w_scales + (ulong)nt0 * (ulong)(hidden_size >> 2);
        __global const uint *st1 = w_scales + (ulong)nt1 * (ulong)(hidden_size >> 2);

        uint8 pw0 = intel_sub_group_block_read8(wt0);
        uint  ps0 = intel_sub_group_block_read(st0);

        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint k64 = 0u; k64 < k64_tot; ++k64) {
            uint8 pw1 = intel_sub_group_block_read8(wt1 + (ulong)(k64 * 128u));
            uint  ps1 = intel_sub_group_block_read(st1 + (ulong)(k64 * 16u));

            uint xoff = k64 * 32u;
            acc0 = fma(dot_u32x2_bcast(pw0.s0, pw0.s1, s_e2m1, s_x + xoff +  0u), ue4m3_to_f32( ps0        & 0xFFu), acc0);
            acc0 = fma(dot_u32x2_bcast(pw0.s2, pw0.s3, s_e2m1, s_x + xoff +  8u), ue4m3_to_f32((ps0 >>  8) & 0xFFu), acc0);
            acc0 = fma(dot_u32x2_bcast(pw0.s4, pw0.s5, s_e2m1, s_x + xoff + 16u), ue4m3_to_f32((ps0 >> 16) & 0xFFu), acc0);
            acc0 = fma(dot_u32x2_bcast(pw0.s6, pw0.s7, s_e2m1, s_x + xoff + 24u), ue4m3_to_f32((ps0 >> 24) & 0xFFu), acc0);

            if (k64 + 1u < k64_tot) {
                uint nk = k64 + 1u;
                pw0 = intel_sub_group_block_read8(wt0 + (ulong)(nk * 128u));
                ps0 = intel_sub_group_block_read(st0 + (ulong)(nk * 16u));
            }

            acc1 = fma(dot_u32x2_bcast(pw1.s0, pw1.s1, s_e2m1, s_x + xoff +  0u), ue4m3_to_f32( ps1        & 0xFFu), acc1);
            acc1 = fma(dot_u32x2_bcast(pw1.s2, pw1.s3, s_e2m1, s_x + xoff +  8u), ue4m3_to_f32((ps1 >>  8) & 0xFFu), acc1);
            acc1 = fma(dot_u32x2_bcast(pw1.s4, pw1.s5, s_e2m1, s_x + xoff + 16u), ue4m3_to_f32((ps1 >> 16) & 0xFFu), acc1);
            acc1 = fma(dot_u32x2_bcast(pw1.s6, pw1.s7, s_e2m1, s_x + xoff + 24u), ue4m3_to_f32((ps1 >> 24) & 0xFFu), acc1);
        }

        uint r0 = nt0 * 16u + lane;
        float v0 = score_logit(acc0, r0, scale_mul, softcap, inv_temp, seed);
        if (v0 > best_v) { best_v = v0; best_id = r0; }

        if (nt1_ok) {
            uint r1 = nt1_raw * 16u + lane;
            float v1 = score_logit(acc1, r1, scale_mul, softcap, inv_temp, seed);
            if (v1 > best_v) { best_v = v1; best_id = r1; }
        }
    }

    s_v[tid] = best_v;
    s_i[tid] = best_id;
    barrier(CLK_LOCAL_MEM_FENCE);

    // 256 -> 16 -> 1 reduction.
    if (sg == 0u) {
        float bv = s_v[lane];
        uint  bi = s_i[lane];
        #pragma unroll
        for (uint j = 1u; j < 16u; ++j) {
            float vj = s_v[j * 16u + lane];
            uint  ij = s_i[j * 16u + lane];
            if (vj > bv) { bv = vj; bi = ij; }
        }
        s_v[lane] = bv;
        s_i[lane] = bi;
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        if (lane == 0u) {
            float fbv = s_v[0];
            uint  fbi = s_i[0];
            #pragma unroll
            for (uint k = 1u; k < 16u; ++k) {
                if (s_v[k] > fbv) { fbv = s_v[k]; fbi = s_i[k]; }
            }
            part_vals[wg] = fbv;
            part_ids[wg]  = fbi;
        }
    }
}
