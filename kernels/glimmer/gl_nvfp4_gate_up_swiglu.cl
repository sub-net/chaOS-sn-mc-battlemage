/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 Zero-s_x Ping-Pong Gate+Up+SwiGLU Decode.
 *
 * Reads Xe2-native `Tile16x32` weights (`[2*inter/16, K/32, 4, 16]`) and scales (`[2*inter/16, K/64, 16]`):
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)` -> **100% Xe2 occupancy = 64 SGs/core!**)
 *   - **ONLY `1 KiB` SLM** (`s_e2m1[256]`): ZERO `s_x` SLM fill! Streams `26 KiB` `x_f32` directly
 *     from Xe2's 256 KiB L1 cache, matching `m16_gu_swi`'s `505 GB/s` architecture!
 *   - **512-byte contiguous hardware block loads (`intel_sub_group_block_read8`) + Gate<->Up Ping-Pong!**
 *   - `156` WGs = **97.5% wave balance** on both 32-core B70 and 20-core B60!
 *
 * Launch grid: groups_x = ceil(inter / 128), groups_y = B, groups_z = 1, local = (128, 1, 1).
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

static inline float dot_u32x2_h2(
    uint wlo, uint whi, __local const half2 *s_e2m1,
    half2 h0, half2 h1, half2 h2, half2 h3,
    half2 h4, half2 h5, half2 h6, half2 h7
) {
    half2 s = s_e2m1[wlo & 0xFFu] * h0;
    s = fma(s_e2m1[(wlo >>  8) & 0xFFu], h1, s);
    s = fma(s_e2m1[(wlo >> 16) & 0xFFu], h2, s);
    s = fma(s_e2m1[(wlo >> 24) & 0xFFu], h3, s);
    s = fma(s_e2m1[whi & 0xFFu],         h4, s);
    s = fma(s_e2m1[(whi >>  8) & 0xFFu], h5, s);
    s = fma(s_e2m1[(whi >> 16) & 0xFFu], h6, s);
    s = fma(s_e2m1[(whi >> 24) & 0xFFu], h7, s);
    return (float)s.s0 + (float)s.s1;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_nvfp4_gate_up_swiglu(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const float *x_f32   = (__global const float *)desc[1];
    __global const uint *w_data   = (__global const uint *)desc[2];
    __global const uint *w_scales = (__global const uint *)desc[3];
    uint inter                    = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                        = (uint)(desc[4] >> 32);
    float w_s2                    = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    uint grid_x                   = (uint)(desc[5] >> 32);

    uint wg   = get_group_id(0);
    uint r    = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..127

    __local half2 s_e2m1[256];
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    barrier(CLK_LOCAL_MEM_FENCE);

    uint inter_tiles = inter >> 4;
    uint k64_tot     = K >> 6;
    uint tile_stride = grid_x * 8u;
    __global const float *xr = x_f32 + (ulong)r * (ulong)K;
    __global float *orow     = out_f32 + (ulong)r * (ulong)inter;

    __attribute__((opencl_unroll_hint(1)))
    for (uint nt = wg * 8u + sg; nt < inter_tiles; nt += tile_stride) {
        __global const uint *wt_g = w_data   + (ulong)nt * (ulong)(K * 2u);
        __global const uint *wt_u = w_data   + (ulong)(nt + inter_tiles) * (ulong)(K * 2u);
        __global const uint *st_g = w_scales + (ulong)nt * (ulong)(K >> 2);
        __global const uint *st_u = w_scales + (ulong)(nt + inter_tiles) * (ulong)(K >> 2);

        uint8 pwg  = intel_sub_group_block_read8(wt_g);
        uint  pscg = intel_sub_group_block_read(st_g);

        float acc_g = 0.0f, acc_u = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint k64 = 0u; k64 < k64_tot; ++k64) {
            uint8 pwu  = intel_sub_group_block_read8(wt_u + (ulong)(k64 * 128u));
            uint  pscu = intel_sub_group_block_read(st_u + (ulong)(k64 * 16u));

            __global const float *xp = xr + (ulong)(k64 << 6);
            #define BLOCK16_PAIR(OFF, WG0, WG1, WU0, WU1, SG_B, SU_B) do { \
                float4 _v0 = vload4(0, xp + (OFF)); \
                float4 _v1 = vload4(1, xp + (OFF)); \
                float4 _v2 = vload4(2, xp + (OFF)); \
                float4 _v3 = vload4(3, xp + (OFF)); \
                half2 _h0 = (half2)((half)_v0.s0, (half)_v0.s1); \
                half2 _h1 = (half2)((half)_v0.s2, (half)_v0.s3); \
                half2 _h2 = (half2)((half)_v1.s0, (half)_v1.s1); \
                half2 _h3 = (half2)((half)_v1.s2, (half)_v1.s3); \
                half2 _h4 = (half2)((half)_v2.s0, (half)_v2.s1); \
                half2 _h5 = (half2)((half)_v2.s2, (half)_v2.s3); \
                half2 _h6 = (half2)((half)_v3.s0, (half)_v3.s1); \
                half2 _h7 = (half2)((half)_v3.s2, (half)_v3.s3); \
                acc_g = fma(dot_u32x2_h2((WG0), (WG1), s_e2m1, _h0,_h1,_h2,_h3,_h4,_h5,_h6,_h7), ue4m3_to_f32(SG_B), acc_g); \
                acc_u = fma(dot_u32x2_h2((WU0), (WU1), s_e2m1, _h0,_h1,_h2,_h3,_h4,_h5,_h6,_h7), ue4m3_to_f32(SU_B), acc_u); \
            } while (0)

            BLOCK16_PAIR( 0u, pwg.s0, pwg.s1, pwu.s0, pwu.s1,  pscg        & 0xFFu,  pscu        & 0xFFu);
            BLOCK16_PAIR(16u, pwg.s2, pwg.s3, pwu.s2, pwu.s3, (pscg >>  8) & 0xFFu, (pscu >>  8) & 0xFFu);
            BLOCK16_PAIR(32u, pwg.s4, pwg.s5, pwu.s4, pwu.s5, (pscg >> 16) & 0xFFu, (pscu >> 16) & 0xFFu);

            uint wgl = pwg.s6, wgh = pwg.s7, sgl = (pscg >> 24) & 0xFFu;
            if (k64 + 1u < k64_tot) {
                uint nk = k64 + 1u;
                pwg  = intel_sub_group_block_read8(wt_g + (ulong)(nk * 128u));
                pscg = intel_sub_group_block_read(st_g + (ulong)(nk * 16u));
            }
            BLOCK16_PAIR(48u, wgl, wgh, pwu.s6, pwu.s7, sgl, (pscu >> 24) & 0xFFu);
            #undef BLOCK16_PAIR
        }

        float gv = acc_g * w_s2;
        float uv = acc_u * w_s2;
        orow[nt * 16u + lane] = (gv / (1.0f + native_exp(-gv))) * uv;
    }
}
