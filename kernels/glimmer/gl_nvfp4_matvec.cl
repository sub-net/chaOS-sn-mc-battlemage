/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 Zero-s_x L1-Broadcast Split-K Decode Matvec.
 *
 * Reads Xe2-native `Tile16x32` weights (`[N/16, K/32, 4, 16]`) and scales (`[N/16, K/64, 16]`):
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)` -> **100% Xe2 occupancy = 64 SGs/core!**)
 *   - **ONLY `1 KiB` SLM** (`s_e2m1[256]`): ZERO `s_x` SLM fill! Streams `26 KiB` `x_f32` directly
 *     from Xe2's 256 KiB L1 cache via hardware uniform broadcast (`float4` -> `half2`)!
 *   - **512-byte contiguous hardware block loads (`intel_sub_group_block_read8`) + 2-stage pipelining!**
 *   - **ZERO `sub_group_reduce_add`!** Each lane owns 1 output row -> 1 coalesced 64-byte store!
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

static inline float dot_u32x2_l1(
    uint wlo, uint whi, __local const half2 *s_e2m1, __global const float *xp
) {
    float4 x0 = vload4(0, xp);
    float4 x1 = vload4(1, xp);
    float4 x2 = vload4(2, xp);
    float4 x3 = vload4(3, xp);
    half2 s = s_e2m1[wlo & 0xFFu] * (half2)((half)x0.s0, (half)x0.s1);
    s = fma(s_e2m1[(wlo >>  8) & 0xFFu], (half2)((half)x0.s2, (half)x0.s3), s);
    s = fma(s_e2m1[(wlo >> 16) & 0xFFu], (half2)((half)x1.s0, (half)x1.s1), s);
    s = fma(s_e2m1[(wlo >> 24) & 0xFFu], (half2)((half)x1.s2, (half)x1.s3), s);
    s = fma(s_e2m1[whi & 0xFFu],         (half2)((half)x2.s0, (half)x2.s1), s);
    s = fma(s_e2m1[(whi >>  8) & 0xFFu], (half2)((half)x2.s2, (half)x2.s3), s);
    s = fma(s_e2m1[(whi >> 16) & 0xFFu], (half2)((half)x3.s0, (half)x3.s1), s);
    s = fma(s_e2m1[(whi >> 24) & 0xFFu], (half2)((half)x3.s2, (half)x3.s3), s);
    return (float)s.s0 + (float)s.s1;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_nvfp4_matvec(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const float *x_f32   = (__global const float *)desc[1];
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

    __local half2 s_e2m1[256];
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint k64_tot    = K >> 6;
    uint k64_per_sk = k64_tot / split_k;
    uint k64_start  = sk * k64_per_sk;
    uint k64_end    = k64_start + k64_per_sk;

    __global const float *xr = x_f32 + (ulong)r * (ulong)K;
    __global float *orow     = out_f32 + ((ulong)sk * (ulong)B + (ulong)r) * (ulong)N;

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
            __global const float *xp = xr + (ulong)(k64 << 6);
            acc = fma(dot_u32x2_l1(cur.s0, cur.s1, s_e2m1, xp +  0u), ue4m3_to_f32( csc        & 0xFFu), acc);
            acc = fma(dot_u32x2_l1(cur.s2, cur.s3, s_e2m1, xp + 16u), ue4m3_to_f32((csc >>  8) & 0xFFu), acc);
            acc = fma(dot_u32x2_l1(cur.s4, cur.s5, s_e2m1, xp + 32u), ue4m3_to_f32((csc >> 16) & 0xFFu), acc);
            acc = fma(dot_u32x2_l1(cur.s6, cur.s7, s_e2m1, xp + 48u), ue4m3_to_f32((csc >> 24) & 0xFFu), acc);
        }
        orow[nt * 16u + lane] = acc * w_s2;
    }
}
