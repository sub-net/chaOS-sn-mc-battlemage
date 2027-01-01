/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 Direct-FP16 (`uint4` Broadcast) Gate+Up+SwiGLU Decode.
 *
 * Reads L1-resident FP16 `x_f16` via `vload4(uint)` (`d32x4` uniform broadcast!) and writes FP16 `out_f16` (`FFN_ACT`):
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)`), `1,536 B` SLM (`s_e2m1` + `s_ue4m3`), ZERO epilogue barriers!
 *   - 512-byte contiguous hardware block loads (`intel_sub_group_block_read8`) + Gate<->Up Ping-Pong!
 *   - `156` WGs = 97.5% wave balance on both 32-core B70 and 20-core B60!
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
__kernel void gl_nvfp4_gate_up_swiglu(
    __global const ulong * restrict desc
) {
    __global ushort *out_f16      = (__global ushort *)desc[0];
    __global const uint *x_u32    = (__global const uint *)desc[1];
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

    __local half2 s_e2m1[256];   // 1,024 B
    __local float s_ue4m3[128];  //   512 B -> 1,536 B exact!
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    s_ue4m3[tid]       = ue4m3_to_f32(tid);
    barrier(CLK_LOCAL_MEM_FENCE);

    uint inter_tiles = inter >> 4;
    uint k64_tot     = K >> 6;
    uint tile_stride = grid_x * 8u;
    __global const uint *xr = x_u32 + (ulong)r * (ulong)(K >> 1);
    __global ushort *orow   = out_f16 + (ulong)r * (ulong)inter;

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

            __global const uint *xp = xr + (ulong)(k64 << 5); // 64 FP16 = 32 uint
            #define BLOCK16_PAIR(UOFF, WG0, WG1, WU0, WU1, SG_B, SU_B) do { \
                uint4 _u0 = vload4(0, xp + (UOFF)); \
                uint4 _u1 = vload4(1, xp + (UOFF)); \
                acc_g = fma(dot_u32x2_u4((WG0), (WG1), s_e2m1, _u0, _u1), s_ue4m3[(SG_B) & 0x7Fu], acc_g); \
                acc_u = fma(dot_u32x2_u4((WU0), (WU1), s_e2m1, _u0, _u1), s_ue4m3[(SU_B) & 0x7Fu], acc_u); \
            } while (0)

            BLOCK16_PAIR( 0u, pwg.s0, pwg.s1, pwu.s0, pwu.s1,  pscg,        pscu);
            BLOCK16_PAIR( 8u, pwg.s2, pwg.s3, pwu.s2, pwu.s3,  pscg >>  8,  pscu >>  8);
            BLOCK16_PAIR(16u, pwg.s4, pwg.s5, pwu.s4, pwu.s5,  pscg >> 16,  pscu >> 16);

            uint wgl = pwg.s6, wgh = pwg.s7, sgl = pscg >> 24;
            if (k64 + 1u < k64_tot) {
                uint nk = k64 + 1u;
                pwg  = intel_sub_group_block_read8(wt_g + (ulong)(nk * 128u));
                pscg = intel_sub_group_block_read(st_g + (ulong)(nk * 16u));
            }
            BLOCK16_PAIR(24u, wgl, wgh, pwu.s6, pwu.s7, sgl, pscu >> 24);
            #undef BLOCK16_PAIR
        }

        float gv = acc_g * w_s2;
        float uv = acc_u * w_s2;
        ushort hv = as_ushort((half)((gv / (1.0f + native_exp(-gv))) * uv));
        intel_sub_group_block_write_us(orow + nt * 16u, hv);
    }
}
