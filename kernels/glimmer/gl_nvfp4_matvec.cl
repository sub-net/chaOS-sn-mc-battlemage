/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 Direct-FP16 (`uint4` Broadcast) Split-K Decode Matvec.
 *
 * Reads Xe2-native `Tile16x32` weights (`[N/16, K/32, 4, 16]`), scales (`[N/16, K/64, 16]`), and L1-resident FP16 `x_f16`:
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)` -> 100% Xe2 occupancy = 64 SGs/core!)
 *   - `1,536 B` SLM (`s_e2m1[256]` + `s_ue4m3[128]` float) + ZERO barriers inside or after K-loop!
 *   - `vload4(0, (__global const uint *)xp)` (`1` single `d32x4` uniform broadcast load per 8 FP16s, ZERO `f32->f16`!)
 *   - 512-byte contiguous hardware block loads (`intel_sub_group_block_read8`) + `block_write` store!
 *
 * Launch grid: groups_x = ceil(N / 128), groups_y = B, groups_z = split_k, local = (128, 1, 1).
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

static inline float dot_u32x2_f16(
    uint wlo, uint whi, __local const half2 *s_e2m1, __global const uint *xp_u32
) {
    uint4 u0 = vload4(0, xp_u32);
    uint4 u1 = vload4(1, xp_u32);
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

    uint n_tiles     = N >> 4;
    uint tile_stride = grid_x * 8u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint nt = wg * 8u + sg; nt < n_tiles; nt += tile_stride) {
        __global const uint *wt = w_data   + (ulong)nt * (ulong)(K * 2u);
        __global const uint *st = w_scales + (ulong)nt * (ulong)(K >> 2);

        uint8 pw  = intel_sub_group_block_read8(wt + (ulong)(k64_start * 128u));
        uint  psc = intel_sub_group_block_read(st + (ulong)(k64_start * 16u));

        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint k64 = k64_start; k64 < k64_end; ++k64) {
            uint8 cur = pw;
            uint  csc = psc;
            if (k64 + 1u < k64_end) {
                uint nk = k64 + 1u;
                pw  = intel_sub_group_block_read8(wt + (ulong)(nk * 128u));
                psc = intel_sub_group_block_read(st + (ulong)(nk * 16u));
            }
            __global const uint *xp = xr + (ulong)(k64 << 5); // 64 FP16 = 32 uint
            acc = fma(dot_u32x2_f16(cur.s0, cur.s1, s_e2m1, xp +  0u), s_ue4m3[ csc        & 0x7Fu], acc);
            acc = fma(dot_u32x2_f16(cur.s2, cur.s3, s_e2m1, xp +  8u), s_ue4m3[(csc >>  8) & 0x7Fu], acc);
            acc = fma(dot_u32x2_f16(cur.s4, cur.s5, s_e2m1, xp + 16u), s_ue4m3[(csc >> 16) & 0x7Fu], acc);
            acc = fma(dot_u32x2_f16(cur.s6, cur.s7, s_e2m1, xp + 24u), s_ue4m3[(csc >> 24) & 0x7Fu], acc);
        }
        intel_sub_group_block_write(orow + nt * 16u, as_uint(acc * w_s2));
    }
}
