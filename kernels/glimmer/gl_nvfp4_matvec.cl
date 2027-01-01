/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 2-Tile-Per-SG (`256N/WG`) Direct-FP16 Split-K Decode Matvec.
 *
 * Mirrors the `566 GB/s` `gl_lm_head_part.cl` staggered `pw0`/`pw1` architecture:
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)`), 2 contiguous N-tiles (`nt0`, `nt1`) per SG (`256` rows/WG).
 *   - Shares ONE `vload4(0, xp)` / `vload4(1, xp)` (`d32x4` uniform broadcast) across BOTH `nt0` and `nt1`
 *     (cuts `x_u32` L1 traffic in half!).
 *   - Staggered `pw0`/`pw1` 2x-MLP overlap with ZERO `cur` register copies (16 GRFs weights -> 0 spills).
 *   - `1,536 B` SLM (`s_e2m1` + `s_ue4m3`), supports any `N` multiple of 16 and any `split_k >= 1`.
 *
 * Launch grid: groups_x = ceil(N / 256), groups_y = B, groups_z = split_k, local = (128, 1, 1).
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

static inline float dot_u32x2_u4(
    uint wlo, uint whi, __local const half2 *s_e2m1, uint4 u0, uint4 u1
) {
    half2 s = s_e2m1[wlo & 0xFFu] * as_half2(u0.s0);
    s = fma(s_e2m1[(wlo >>  8) & 0xFFu], as_half2(u0.s1), s);
    s = fma(s_e2m1[(wlo >> 16) & 0xFFu], as_half2(u0.s2), s);
    s = fma(s_e2m1[(wlo >> 24) & 0xFFu], as_half2(u0.s3), s);
    s = fma(s_e2m1[whi & 0xFFu],         as_half2(u1.s0), s);
    s = fma(s_e2m1[(whi >>  8) & 0xFFu], as_half2(u1.s1), s);
    s = fma(s_e2m1[(whi >> 16) & 0xFFu], as_half2(u1.s2), s);
    s = fma(s_e2m1[(whi >> 24) & 0xFFu], as_half2(u1.s3), s);
    return (float)s.s0 + (float)s.s1;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_nvfp4_matvec(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const uint *x_u32    = (__global const uint *)desc[1];
    __global const uint *w_data   = (__global const uint *)desc[2];
    __global const uint *w_scales = (__global const uint *)desc[3];
    uint N                        = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                        = (uint)(desc[4] >> 32);
    float w_s2                    = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    uint grid_x                   = (uint)(desc[5] >> 32);
    uint split_k                  = (uint)(desc[6] & 0xFFFFFFFFul);
    uint B                        = (uint)(desc[6] >> 32);

    uint wg   = get_group_id(0);
    uint r    = get_group_id(1);
    uint sk   = get_group_id(2);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..127

    __local half2 s_e2m1[256];   // 1,024 B
    __local float s_ue4m3[128];  //   512 B -> 1,536 B exact!
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    s_ue4m3[tid]       = ue4m3_to_f32(tid);
    barrier(CLK_LOCAL_MEM_FENCE);

    uint k64_tot   = K >> 6;
    uint k64_start = (sk * k64_tot) / split_k;
    uint k64_end   = ((sk + 1u) * k64_tot) / split_k;

    __global const uint *xr = x_u32 + (ulong)r * (ulong)(K >> 1);
    __global uint *orow     = (__global uint *)(out_f32 + ((ulong)sk * (ulong)B + (ulong)r) * (ulong)N);

    uint n_tiles = N >> 4;

    __attribute__((opencl_unroll_hint(1)))
    for (uint wg_t = wg; wg_t * 16u < n_tiles; wg_t += grid_x) {
        uint nt0_raw = wg_t * 16u + sg;
        uint nt1_raw = nt0_raw + 8u;
        bool nt0_ok  = (nt0_raw < n_tiles);
        bool nt1_ok  = (nt1_raw < n_tiles);
        uint nt0     = nt0_ok ? nt0_raw : (n_tiles - 1u);
        uint nt1     = nt1_ok ? nt1_raw : nt0;

        __global const uint *wt0 = w_data   + (ulong)nt0 * (ulong)(K * 2u);
        __global const uint *wt1 = w_data   + (ulong)nt1 * (ulong)(K * 2u);
        __global const uint *st0 = w_scales + (ulong)nt0 * (ulong)(K >> 2);
        __global const uint *st1 = w_scales + (ulong)nt1 * (ulong)(K >> 2);

        uint8 pw0 = intel_sub_group_block_read8(wt0 + (ulong)(k64_start * 128u));
        uint  ps0 = intel_sub_group_block_read(st0 + (ulong)(k64_start * 16u));

        float acc0 = 0.0f, acc1 = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint k64 = k64_start; k64 < k64_end; ++k64) {
            uint8 pw1 = intel_sub_group_block_read8(wt1 + (ulong)(k64 * 128u));
            uint  ps1 = intel_sub_group_block_read(st1 + (ulong)(k64 * 16u));

            __global const uint *xp = xr + (ulong)(k64 << 5);
            #define PAIR16(UOFF, W0A, W0B, W1A, W1B, S0, S1) do { \
                uint4 _u0 = vload4(0, xp + (UOFF)); \
                uint4 _u1 = vload4(1, xp + (UOFF)); \
                acc0 = fma(dot_u32x2_u4((W0A), (W0B), s_e2m1, _u0, _u1), s_ue4m3[(S0) & 0x7Fu], acc0); \
                acc1 = fma(dot_u32x2_u4((W1A), (W1B), s_e2m1, _u0, _u1), s_ue4m3[(S1) & 0x7Fu], acc1); \
            } while (0)

            PAIR16( 0u, pw0.s0, pw0.s1, pw1.s0, pw1.s1,  ps0,       ps1);
            PAIR16( 8u, pw0.s2, pw0.s3, pw1.s2, pw1.s3,  ps0 >>  8, ps1 >>  8);
            PAIR16(16u, pw0.s4, pw0.s5, pw1.s4, pw1.s5,  ps0 >> 16, ps1 >> 16);

            uint w0l = pw0.s6, w0h = pw0.s7, s0l = ps0 >> 24;
            if (k64 + 1u < k64_end) {
                uint nk = k64 + 1u;
                pw0 = intel_sub_group_block_read8(wt0 + (ulong)(nk * 128u));
                ps0 = intel_sub_group_block_read(st0 + (ulong)(nk * 16u));
            }
            PAIR16(24u, w0l, w0h, pw1.s6, pw1.s7, s0l, ps1 >> 24);
            #undef PAIR16
        }

        if (nt0_ok) {
            intel_sub_group_block_write(orow + nt0_raw * 16u, as_uint(acc0 * w_s2));
        }
        if (nt1_ok) {
            intel_sub_group_block_write(orow + nt1_raw * 16u, as_uint(acc1 * w_s2));
        }
    }
}
