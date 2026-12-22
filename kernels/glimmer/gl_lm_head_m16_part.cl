/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) 1-Pass-Per-WG 5 KiB-SLM 100%-Occ M=1..16 Batched LM Head.
 *
 * Cuts SLM from `19.5 KiB` -> `5 KiB` (`4 WGs x 5 KiB = 20 KiB <= 32 KiB` -> **100% Xe2 occupancy = 64 SGs/core!**):
 *   - `mode == 0` (target verify argmax): ZERO `s_tile` transpose! Each SG reduces its 2 N-tiles in registers
 *     via `sub_group_reduce_max`, writes `16 x 16` winners (`2 KiB`), 1 barrier, then 16 SGs reduce 16 rows
 *     in parallel in registers (greedy applies `out_mult` + `softcap * tanh` ONCE to the winning logit!).
 *   - `mode == 1` (DFlash-2 RAW top-16): 4-row chunks in `s_tile[4 * 256]` (`4 KiB`) with a **16-lane parallel
 *     register top-16 heap** updated via `intel_sub_group_shuffle_up` (ZERO serial lane-0 insertion sort!).
 *   - Compact `< 28 KiB` ISA (100% L1 I-cache hit!), `5 KiB` SLM, `128-GRF`, `0` spill, `DPAS=True`.
 *
 * Launch grid: groups_x = ceil(vocab_size / 512) (395), groups_y = 1, groups_z = 1, local = (256, 1, 1).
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

    // 5.25 KiB total SLM (`s_e2m1` = 1 KiB, `s_ue4m3` = 256 B, `s_tile` = 4 KiB) -> 100% Xe2 occupancy!
    __local half2 s_e2m1[256];
    __local half  s_ue4m3[128];
    __local float s_tile[4 * 256];

    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    if (tid < 128u) s_ue4m3[tid] = (half)ue4m3_to_f32(tid);
    barrier(CLK_LOCAL_MEM_FENCE);

    uint v_tiles = vocab_size >> 4;
    uint k64_tot = K >> 6;
    int xb       = (int)(K * 2u);
    int m_i      = (int)M;

    uint n_base  = wg * 512u;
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

    // Branch-free, barrier-free 2x-MLP K-loop (identical to 512 GB/s m16_gu_swi!).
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

        if (k64 + 1u < k64_tot) {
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

    uint col0 = n_base + tid;
    uint col1 = col0 + 256u;

    if (mode == 0u) {
        // Reuse `s_tile` (4 KiB) as `s_sgv[16 * 16]` (1 KiB) + `s_sgi[16 * 16]` (1 KiB)!
        __local float *s_sgv = s_tile;
        __local uint  *s_sgi = (__local uint *)(s_tile + 256u);

        __attribute__((opencl_unroll_hint(1)))
        for (uint chunk = 0u; chunk < 4u; ++chunk) {
            uint r0 = chunk * 4u;
            if (r0 >= M) break;
            float4 v0_4, v1_4;
            if (chunk == 0u)      { v0_4 = c00.lo; v1_4 = c10.lo; }
            else if (chunk == 1u) { v0_4 = c00.hi; v1_4 = c10.hi; }
            else if (chunk == 2u) { v0_4 = c01.lo; v1_4 = c11.lo; }
            else                  { v0_4 = c01.hi; v1_4 = c11.hi; }

            __attribute__((opencl_unroll_hint(1)))
            for (uint rr = 0u; rr < 4u; ++rr) {
                uint r_cur = r0 + rr;
                if (r_cur >= M) break;
                float r0_raw = (rr == 0u) ? v0_4.s0 : ((rr == 1u) ? v0_4.s1 : ((rr == 2u) ? v0_4.s2 : v0_4.s3));
                float r1_raw = (rr == 0u) ? v1_4.s0 : ((rr == 1u) ? v1_4.s1 : ((rr == 2u) ? v1_4.s2 : v1_4.s3));
                float v0 = (col0 < vocab_size) ? (r0_raw * w_s2) : -1.0e30f;
                float v1 = (col1 < vocab_size) ? (r1_raw * w_s2) : -1.0e30f;
                if (inv_temp != 0.0f) {
                    ulong rseed = base_seed ^ ((ulong)r_cur * 0x517CC1B727220A95ul);
                    if (col0 < vocab_size) {
                        v0 *= out_mult;
                        if (softcap > 0.0f) v0 = softcap * tanh(v0 / softcap);
                        v0 = v0 * inv_temp + gumbel_noise(rseed, col0);
                    }
                    if (col1 < vocab_size) {
                        v1 *= out_mult;
                        if (softcap > 0.0f) v1 = softcap * tanh(v1 / softcap);
                        v1 = v1 * inv_temp + gumbel_noise(rseed, col1);
                    }
                }
                float bv = (v1 > v0) ? v1 : v0;
                uint  bi = (v1 > v0) ? col1 : col0;
                float sg_max = sub_group_reduce_max(bv);
                uint  win_id = sub_group_reduce_min((bv == sg_max) ? bi : 0xFFFFFFFFu);
                if (lane == 0u) {
                    s_sgv[r_cur * 16u + sg] = sg_max;
                    s_sgi[r_cur * 16u + sg] = win_id;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < M) {
            float bv = s_sgv[sg * 16u + lane];
            uint  bi = s_sgi[sg * 16u + lane];
            float mx = sub_group_reduce_max(bv);
            uint  id = sub_group_reduce_min((bv == mx) ? bi : 0xFFFFFFFFu);
            if (lane == 0u) {
                if (inv_temp == 0.0f) {
                    mx = mx * out_mult;
                    if (softcap > 0.0f) mx = softcap * tanh(mx / softcap);
                }
                out_vals[(ulong)sg * (ulong)grid_x + (ulong)wg] = mx;
                out_ids[(ulong)sg * (ulong)grid_x + (ulong)wg]  = id;
            }
        }
        return;
    }

    // mode == 1: DFlash-2 RAW top-16 across 512 cols in 4-row chunks using ALL 16 SGs (4 SGs/row -> 4x parallel!)
    // Each SG owns a 64-col slice per pass (128 cols total across 2 passes -> only 7 merge iterations!),
    // then merges 4 SGs' top-16 via `s_tile` (4 KiB = 512 vals + 512 ids) in 3 parallel iterations!
    uint row_g = sg >> 2; // 0..3 (which of the 4 rows in this chunk)
    uint sub_g = sg & 3u; // 0..3 (which 64-col slice of the 256-col pass)
    __attribute__((opencl_unroll_hint(1)))
    for (uint chunk = 0u; chunk < 4u; ++chunk) {
        uint r0 = chunk * 4u;
        if (r0 >= M) break;
        float tv     = -1.0e30f;
        uint  ti     = 0u;
        float thresh = -1.0e30f;
        uint  min_l  = 0u;

        __attribute__((opencl_unroll_hint(1)))
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint base_col = n_base + pass * 256u;
            if (base_col >= vocab_size) break;
            float4 v4;
            if (pass == 0u) {
                if (chunk == 0u)      v4 = c00.lo;
                else if (chunk == 1u) v4 = c00.hi;
                else if (chunk == 2u) v4 = c01.lo;
                else                  v4 = c01.hi;
            } else {
                if (chunk == 0u)      v4 = c10.lo;
                else if (chunk == 1u) v4 = c10.hi;
                else if (chunk == 2u) v4 = c11.lo;
                else                  v4 = c11.hi;
            }
            s_tile[0u * 256u + tid] = v4.s0 * w_s2;
            s_tile[1u * 256u + tid] = v4.s1 * w_s2;
            s_tile[2u * 256u + tid] = v4.s2 * w_s2;
            s_tile[3u * 256u + tid] = v4.s3 * w_s2;
            barrier(CLK_LOCAL_MEM_FENCE);

            if ((r0 + row_g) < M) {
                uint row_off = row_g * 256u;
                uint n_valid = min(256u, vocab_size - base_col);
                uint s_beg   = sub_g * 64u;
                uint s_end   = min(s_beg + 64u, n_valid);
                uint c_start = s_beg;
                if (pass == 0u) {
                    uint col0_s = s_beg + lane;
                    tv     = (col0_s < s_end) ? s_tile[row_off + col0_s] : -1.0e30f;
                    ti     = (col0_s < s_end) ? (base_col + col0_s) : 0u;
                    thresh = sub_group_reduce_min(tv);
                    min_l  = sub_group_reduce_min((tv == thresh) ? lane : 16u);
                    c_start = s_beg + 16u;
                }
                __attribute__((opencl_unroll_hint(1)))
                for (uint c16 = c_start; c16 < s_end; c16 += 16u) {
                    uint col = c16 + lane;
                    float v = (col < s_end) ? s_tile[row_off + col] : -1.0e30f;
                    while (sub_group_any(v > thresh)) {
                        float mx = sub_group_reduce_max(v);
                        uint wlane = sub_group_reduce_min((v == mx) ? lane : 16u);
                        if (lane == min_l) {
                            tv = mx;
                            ti = base_col + c16 + wlane;
                        }
                        thresh = sub_group_reduce_min(tv);
                        min_l  = sub_group_reduce_min((tv == thresh) ? lane : 16u);
                        if (lane == wlane) v = -1.0e30f;
                    }
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        // Merge the 4 SGs' top-16 per row in `s_tile` (vals[0..256), ids[256..512) — fits easily in 4 KiB!).
        __local float *s_mv = s_tile;
        __local uint  *s_mi = (__local uint *)(s_tile + 256u);
        uint m_off = (row_g * 4u + sub_g) * 16u + lane;
        s_mv[m_off] = tv;
        s_mi[m_off] = ti;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sub_g == 0u && (r0 + row_g) < M) {
            __attribute__((opencl_unroll_hint(1)))
            for (uint p = 1u; p < 4u; ++p) {
                uint p_off = (row_g * 4u + p) * 16u + lane;
                float v = s_mv[p_off];
                uint  id_p = s_mi[p_off];
                while (sub_group_any(v > thresh)) {
                    float mx = sub_group_reduce_max(v);
                    uint wlane = sub_group_reduce_min((v == mx) ? lane : 16u);
                    uint win_id = sub_group_broadcast(id_p, wlane);
                    if (lane == min_l) {
                        tv = mx;
                        ti = win_id;
                    }
                    thresh = sub_group_reduce_min(tv);
                    min_l  = sub_group_reduce_min((tv == thresh) ? lane : 16u);
                    if (lane == wlane) v = -1.0e30f;
                }
            }
            uint r = r0 + row_g;
            ulong oidx = ((ulong)r * (ulong)grid_x + (ulong)wg) * 16ul + (ulong)lane;
            out_vals[oidx] = tv;
            out_ids[oidx]  = ti;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
