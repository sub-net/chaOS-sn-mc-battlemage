/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Tile16x32 2x-MLP Ping-Pong M=1..16 NVFP4 XMX DPAS.
 *
 * 100%-occupancy `128N` linear kernel for `w_qkvg` (`68` WGs), `df_qkv`, `df_kv`, `fc`:
 *   - 8 SIMD16 subgroups per WG (`local = (128, 1, 1)` -> **100% Xe2 occupancy = 64 SGs/core!**)
 *   - 2x-MLP ping-pong (`K_STEP = 128`, 2x `block_read8` = `1 KiB` in flight/SG!)
 *   - ZERO `s_w` SLM + ZERO barriers inside K-loop (`1 KiB` SLM total, `128-GRF`, `0` spill)
 *
 * Launch grid: groups_x = ceil(N / 128), groups_y = split_k, groups_z = 1, local = (128, 1, 1).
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

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_nvfp4_gemm_m16(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const ushort *x_f16  = (__global const ushort *)desc[1];
    __global const uint *w_data   = (__global const uint *)desc[2];
    __global const uint *w_scales = (__global const uint *)desc[3];
    uint M                        = (uint)(desc[4] & 0xFFFFFFFFul);
    uint N                        = (uint)(desc[4] >> 32);
    uint K                        = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                    = as_float((uint)(desc[5] >> 32));
    uint split_k                  = (uint)(desc[6] & 0xFFFFFFFFul);

    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..127

    __local half2 s_e2m1[256];
    __local half  s_ue4m3[128];
    s_e2m1[tid]        = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    s_e2m1[tid + 128u] = (half2)(e2m1_1x_f16((tid + 128u) & 0xFu), e2m1_1x_f16((tid + 128u) >> 4));
    s_ue4m3[tid]       = (half)ue4m3_to_f32(tid);
    barrier(CLK_LOCAL_MEM_FENCE);

    uint wg_n    = get_group_id(0);
    uint sk      = get_group_id(1);
    uint n_tiles = N >> 4;
    uint nt_raw  = wg_n * 8u + sg;
    if (nt_raw >= n_tiles) return;

    uint k128_tot    = K >> 7;
    uint k128_per_sk = k128_tot / split_k;
    uint k128_start  = sk * k128_per_sk;
    uint k128_end    = k128_start + k128_per_sk;

    int xb  = (int)(K * 2u);
    int m_i = (int)M;

    __global const uint *wt = w_data   + (ulong)nt_raw * (ulong)(K * 2u);
    __global const uint *st = w_scales + (ulong)nt_raw * (ulong)(K >> 2);

    uint8 pw0 = intel_sub_group_block_read8(wt + (ulong)(k128_start * 256u));
    uint  ps0 = intel_sub_group_block_read(st + (ulong)(k128_start * 32u));

    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);

    #define DPAS_K64(KX, W, SC) do { \
        ushort _ab0[16], _ab1[16]; \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), 0), _ab0); \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), 8), _ab1); \
        half _s0 = s_ue4m3[(SC) & 0x7Fu]; \
        half _s1 = s_ue4m3[((SC) >> 8) & 0x7Fu]; \
        int8 _b0 = unpack_u32x2_to_dpas_b((W).s0, (W).s1, (half2)(_s0, _s0), s_e2m1); \
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[0])), _b0, c0); \
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[0])), _b0, c1); \
        int8 _b1 = unpack_u32x2_to_dpas_b((W).s2, (W).s3, (half2)(_s1, _s1), s_e2m1); \
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[8])), _b1, c0); \
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[8])), _b1, c1); \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX) + 32, 0), _ab0); \
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX) + 32, 8), _ab1); \
        half _s2 = s_ue4m3[((SC) >> 16) & 0x7Fu]; \
        half _s3 = s_ue4m3[((SC) >> 24) & 0x7Fu]; \
        int8 _b2 = unpack_u32x2_to_dpas_b((W).s4, (W).s5, (half2)(_s2, _s2), s_e2m1); \
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[0])), _b2, c0); \
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[0])), _b2, c1); \
        int8 _b3 = unpack_u32x2_to_dpas_b((W).s6, (W).s7, (half2)(_s3, _s3), s_e2m1); \
        c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[8])), _b3, c0); \
        c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[8])), _b3, c1); \
    } while (0)

    __attribute__((opencl_unroll_hint(1)))
    for (uint k128 = k128_start; k128 < k128_end; ++k128) {
        uint8 pw1 = intel_sub_group_block_read8(wt + (ulong)(k128 * 256u + 128u));
        uint  ps1 = intel_sub_group_block_read(st + (ulong)(k128 * 32u + 16u));

        int kx0 = (int)(k128 << 7);
        DPAS_K64(kx0, pw0, ps0);

        if (k128 + 1u < k128_end) {
            uint nk = k128 + 1u;
            pw0 = intel_sub_group_block_read8(wt + (ulong)(nk * 256u));
            ps0 = intel_sub_group_block_read(st + (ulong)(nk * 32u));
        }

        DPAS_K64(kx0 + 64, pw1, ps1);
    }
    #undef DPAS_K64

    ulong c_base = (ulong)(nt_raw * 16u);
    __global uint *out_sk = (__global uint *)(out_f32 + (ulong)sk * (ulong)M * (ulong)N);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if ((uint)r < M) intel_sub_group_block_write(out_sk + (ulong)r * (ulong)N + c_base, as_uint(c0[r] * w_s2));
        if ((uint)(r + 8) < M) intel_sub_group_block_write(out_sk + (ulong)(r + 8) * (ulong)N + c_base, as_uint(c1[r] * w_s2));
    }
}
