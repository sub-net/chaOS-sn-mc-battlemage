/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 2x-MLP Ping-Pong M=1..16 Batched LM Head.
 *
 * Streams the 756 MB NVFP4 `lm_head` (`[202048, 6656]`) in Xe2-native `Tile16x32` layout:
 *   - 16 SIMD16 subgroups per WG (`local = (256, 1, 1)`), **2 N-tiles/SG = 512 vocab cols/WG/iter**!
 *   - **2x MLP Ping-Pong (`intel_sub_group_block_read8` = 1 KiB in flight/SG, matching `m16_gu_swi`'s
 *     505 GB/s!)** + **HALF the WG barriers** across the 202K vocab!
 *   - **ZERO barriers inside the K-loop** (`19.5 KiB` SLM, `128-GRF`, `0` spill, `DPAS=True`)
 *
 * Launch grid: groups_x = grid_x (128 on B70, 80 on B60), groups_y = 1, groups_z = 1, local = (256, 1, 1).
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

static inline float gumbel_noise(ulong seed, uint idx) {
    ulong z = seed + (ulong)idx * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= (z >> 31);
    float u = fmax((float)(z >> 40) * (1.0f / 16777216.0f), 1.0e-7f);
    u = fmin(u, 1.0f - 1.0e-7f);
    return -log(-log(u));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_lm_head_m16_part(
    __global const ulong * restrict desc
) {
    __global float *out_vals      = (__global float *)desc[0];
    __global uint *out_ids        = (__global uint *)desc[1];
    __global const ushort *x_f16  = (__global const ushort *)desc[2];
    __global const uint *w_data   = (__global const uint *)desc[3];
    __global const uint *w_scales = (__global const uint *)desc[4];
    uint vocab_size               = (uint)(desc[5] & 0xFFFFFFFFul);
    uint K                        = (uint)(desc[5] >> 32);
    uint grid_x                   = (uint)(desc[6] & 0xFFFFFFFFul);
    float w_s2                    = as_float((uint)(desc[6] >> 32));
    float out_mult                = as_float((uint)(desc[7] & 0xFFFFFFFFul));
    float softcap                 = as_float((uint)(desc[7] >> 32));
    float inv_temp                = as_float((uint)(desc[8] & 0xFFFFFFFFul));
    uint M                        = (uint)(desc[8] >> 32);
    ulong base_seed               = desc[9];
    uint mode                     = (uint)(desc[10] & 0xFFFFFFFFul);

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    __local float s_tile[16 * 256];
    __local half2 s_e2m1[256];
    __local float s_topv[16 * 16];
    __local uint  s_topi[16 * 16];

    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_topv[tid] = -1.0e30f;
    s_topi[tid] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);

    uint v_tiles = vocab_size >> 4;
    uint k64_tot = K >> 6;
    int xb       = (int)(K * 2u);
    int m_i      = (int)M;

    float best_v0   = -1.0e30f;
    uint  best_i0   = 0u;
    ulong slot_seed = base_seed ^ ((ulong)sg * 0x517CC1B727220A95ul);

    uint tile_stride = grid_x * 512u; // 256 cols (pass 0) + 256 cols (pass 1) = 512 cols/WG/iter!
    __attribute__((opencl_unroll_hint(1)))
    for (uint n_base = wg * 512u; n_base < vocab_size; n_base += tile_stride) {
        uint nt0_raw = (n_base >> 4) + sg;
        uint nt1_raw = ((n_base + 256u) >> 4) + sg;
        uint nt0     = min(nt0_raw, v_tiles - 1u);
        uint nt1     = min(nt1_raw, v_tiles - 1u);

        __global const uint *wt0 = w_data   + (ulong)nt0 * (ulong)(K * 2u);
        __global const uint *wt1 = w_data   + (ulong)nt1 * (ulong)(K * 2u);
        __global const uint *st0 = w_scales + (ulong)nt0 * (ulong)(K >> 2);
        __global const uint *st1 = w_scales + (ulong)nt1 * (ulong)(K >> 2);

        uint8 pw0 = intel_sub_group_block_read8(wt0);
        uint  ps0 = intel_sub_group_block_read(st0);

        float8 c00 = (float8)(0.0f), c01 = (float8)(0.0f);
        float8 c10 = (float8)(0.0f), c11 = (float8)(0.0f);

        __attribute__((opencl_unroll_hint(1)))
        for (uint k64 = 0u; k64 < k64_tot; ++k64) {
            uint8 pw1 = intel_sub_group_block_read8(wt1 + (ulong)(k64 * 128u));
            uint  ps1 = intel_sub_group_block_read(st1 + (ulong)(k64 * 16u));

            int kx0 = (int)(k64 << 6);
            ushort ab0[16], ab1[16];
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx0, 0), ab0);
            intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)(kx0, 8), ab1);

            short8 a0l = as_short8(vload8(0, &ab0[0])), a0h = as_short8(vload8(0, &ab0[8]));
            short8 a1l = as_short8(vload8(0, &ab1[0])), a1h = as_short8(vload8(0, &ab1[8]));

            half s0a = (half)ue4m3_to_f32(ps0 & 0xFFu);
            half s0b = (half)ue4m3_to_f32((ps0 >> 8) & 0xFFu);
            int8 b0a = unpack_u32x2_to_dpas_b(pw0.s0, pw0.s1, (half2)(s0a, s0a), s_e2m1);
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, b0a, c00);
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, b0a, c01);
            int8 b0b = unpack_u32x2_to_dpas_b(pw0.s2, pw0.s3, (half2)(s0b, s0b), s_e2m1);
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, b0b, c00);
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, b0b, c01);

            half s1a = (half)ue4m3_to_f32(ps1 & 0xFFu);
            half s1b = (half)ue4m3_to_f32((ps1 >> 8) & 0xFFu);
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

            half s0c = (half)ue4m3_to_f32((ps0 >> 16) & 0xFFu);
            half s0d = (half)ue4m3_to_f32((ps0 >> 24) & 0xFFu);
            int8 b0c = unpack_u32x2_to_dpas_b(pw0.s4, pw0.s5, (half2)(s0c, s0c), s_e2m1);
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, b0c, c00);
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, b0c, c01);
            int8 b0d = unpack_u32x2_to_dpas_b(pw0.s6, pw0.s7, (half2)(s0d, s0d), s_e2m1);
            c00 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, b0d, c00);
            c01 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, b0d, c01);

            if (k64 + 1u < k64_tot) {
                uint nk = k64 + 1u;
                pw0 = intel_sub_group_block_read8(wt0 + (ulong)(nk * 128u));
                ps0 = intel_sub_group_block_read(st0 + (ulong)(nk * 16u));
            }

            half s1c = (half)ue4m3_to_f32((ps1 >> 16) & 0xFFu);
            half s1d = (half)ue4m3_to_f32((ps1 >> 24) & 0xFFu);
            int8 b1c = unpack_u32x2_to_dpas_b(pw1.s4, pw1.s5, (half2)(s1c, s1c), s_e2m1);
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(a0l, b1c, c10);
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1l, b1c, c11);
            int8 b1d = unpack_u32x2_to_dpas_b(pw1.s6, pw1.s7, (half2)(s1d, s1d), s_e2m1);
            c10 = intel_sub_group_f16_f16_matrix_mad_k16(a0h, b1d, c10);
            c11 = intel_sub_group_f16_f16_matrix_mad_k16(a1h, b1d, c11);
        }

        __attribute__((opencl_unroll_hint(1)))
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint base_col = n_base + pass * 256u;
            if (base_col >= vocab_size) break;
            float8 pa0 = (pass == 0u) ? c00 : c10;
            float8 pa1 = (pass == 0u) ? c01 : c11;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_tile[(uint)r * 256u + tid]       = pa0[r] * w_s2;
                s_tile[(uint)(r + 8) * 256u + tid] = pa1[r] * w_s2;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (sg < M) {
                uint row_off = sg * 256u;
                if (mode == 0u) {
                    __attribute__((opencl_unroll_hint(1)))
                    for (uint c16 = 0u; c16 < 256u; c16 += 16u) {
                        uint col = c16 + lane;
                        uint gid = base_col + col;
                        if (gid < vocab_size) {
                            float val = s_tile[row_off + col] * out_mult;
                            if (softcap > 0.0f) val = softcap * tanh(val / softcap);
                            if (inv_temp > 0.0f) val = val * inv_temp + gumbel_noise(slot_seed, gid);
                            if (val > best_v0) { best_v0 = val; best_i0 = gid; }
                        }
                    }
                } else {
                    uint tb = sg * 16u;
                    float thresh = s_topv[tb + 15u];
                    __attribute__((opencl_unroll_hint(1)))
                    for (uint c16 = 0u; c16 < 256u; c16 += 16u) {
                        uint col = c16 + lane;
                        uint gid = base_col + col;
                        float raw = (gid < vocab_size) ? s_tile[row_off + col] : -1.0e30f;
                        if (sub_group_any(raw > thresh)) {
                            if (lane == 0u) {
                                __attribute__((opencl_unroll_hint(1)))
                                for (uint j = 0u; j < 16u; ++j) {
                                    uint gj = base_col + c16 + j;
                                    float vj = s_tile[row_off + c16 + j];
                                    if (gj < vocab_size && vj > s_topv[tb + 15u]) {
                                        int pos = 15;
                                        while (pos > 0 && vj > s_topv[tb + (uint)(pos - 1)]) {
                                            s_topv[tb + (uint)pos] = s_topv[tb + (uint)(pos - 1)];
                                            s_topi[tb + (uint)pos] = s_topi[tb + (uint)(pos - 1)];
                                            --pos;
                                        }
                                        s_topv[tb + (uint)pos] = vj;
                                        s_topi[tb + (uint)pos] = gj;
                                    }
                                }
                            }
                            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
                            thresh = s_topv[tb + 15u];
                        }
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    if (sg < M) {
        if (mode == 0u) {
            uint tb = sg * 16u;
            s_topv[tb + lane] = best_v0;
            s_topi[tb + lane] = best_i0;
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            if (lane == 0u) {
                float bv = s_topv[tb];
                uint  bi = s_topi[tb];
                #pragma unroll
                for (uint k = 1u; k < 16u; ++k) {
                    if (s_topv[tb + k] > bv) {
                        bv = s_topv[tb + k];
                        bi = s_topi[tb + k];
                    }
                }
                out_vals[(ulong)sg * (ulong)grid_x + (ulong)wg] = bv;
                out_ids[(ulong)sg * (ulong)grid_x + (ulong)wg]  = bi;
            }
        } else {
            uint tb = sg * 16u;
            ulong oidx = ((ulong)sg * (ulong)grid_x + (ulong)wg) * 16ul + (ulong)lane;
            out_vals[oidx] = s_topv[tb + lane];
            out_ids[oidx]  = s_topi[tb + lane];
        }
    }
}
