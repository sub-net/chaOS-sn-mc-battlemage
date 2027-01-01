/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Dual-Tile 2x-MLP B=1 Basalt Q2 LM-Head Screener.
 *
 * Scans `384.6 MiB` `Tile16x256` Q2 LM-head proxy (`46.2%` less GDDR6 traffic than `714.4 MiB` IQ4_XS!)
 * using zero-LUT `0x64006400u` FP16-magic unpacking and emits top-4 `(val, id)` candidates per WG
 * (`395 * 4 = 1,580` candidates) for exact `IQ4_XS` Stage-2 rescore!
 *
 * Launch grid: groups_x = ceil(vocab_size / 512) (395), groups_y = 1, groups_z = 1, local = (256, 1, 1).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define Q2_TILE_BYTES 1280ul

static inline float q2_dot_sub32(uint w0, uint w1, float dl, __global const uint *xp_u32) {
    const half2 c1025h = (half2)(1025.5h, 1025.5h);
    half2 sub = (half2)(0.0h, 0.0h);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint sh = g * 2u;
        uint qa0 = (w0 >> sh) & 0x03030303u;
        uint qa1 = (w1 >> sh) & 0x03030303u;
        uint2 xu0 = vload2(0, xp_u32 + g * 2u);
        uint2 xu1 = vload2(0, xp_u32 + 8u + g * 2u);
        sub = fma(as_half2(0x64006400u | (qa0 & 3u) | ((qa0 & 0x300u) << 8)) - c1025h, as_half2(xu0.s0), sub);
        sub = fma(as_half2(0x64006400u | ((qa0 >> 16) & 3u) | ((qa0 >> 8) & 0x00030000u)) - c1025h, as_half2(xu0.s1), sub);
        sub = fma(as_half2(0x64006400u | (qa1 & 3u) | ((qa1 & 0x300u) << 8)) - c1025h, as_half2(xu1.s0), sub);
        sub = fma(as_half2(0x64006400u | ((qa1 >> 16) & 3u) | ((qa1 >> 8) & 0x00030000u)) - c1025h, as_half2(xu1.s1), sub);
    }
    return ((float)sub.s0 + (float)sub.s1) * dl;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_rco_lm_q2_screen_b1(
    __global const ulong * restrict desc
) {
    __global float *cand_vals    = (__global float *)desc[0];
    __global uint *cand_ids      = (__global uint *)desc[1];
    __global const uint *x_u32   = (__global const uint *)desc[2];
    __global const uchar *w_q2   = (__global const uchar *)desc[3];
    uint vocab_size              = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                       = (uint)(desc[4] >> 32);

    uint wg   = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15

    uint v_tiles = vocab_size >> 4;
    uint nb_tot  = K >> 8;
    ulong row_tile_bytes = (ulong)nb_tot * Q2_TILE_BYTES;

    uint n_base  = wg * 512u;
    uint nt0_raw = (n_base >> 4) + sg;
    uint nt1_raw = ((n_base + 256u) >> 4) + sg;
    uint nt0     = min(nt0_raw, v_tiles - 1u);
    uint nt1     = min(nt1_raw, v_tiles - 1u);

    __global const uchar *wt0 = w_q2 + (ulong)nt0 * row_tile_bytes;
    __global const uchar *wt1 = w_q2 + (ulong)nt1 * row_tile_bytes;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    __attribute__((opencl_unroll_hint(1)))
    for (uint nb = 0u; nb < nb_tot; ++nb) {
        __global const uint *xp = x_u32 + nb * 128u;
        __global const uint *wp0 = (__global const uint *)(wt0 + (ulong)nb * Q2_TILE_BYTES);
        __global const uint *wp1 = (__global const uint *)(wt1 + (ulong)nb * Q2_TILE_BYTES);
        uint4 dv0 = intel_sub_group_block_read4(wp0);
        uint4 dv1 = intel_sub_group_block_read4(wp1);

        __attribute__((opencl_unroll_hint(1)))
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint2 q0 = intel_sub_group_block_read2(wp0 + (4u + ib * 2u) * 16u);
            uint2 q1 = intel_sub_group_block_read2(wp1 + (4u + ib * 2u) * 16u);
            uint d0w = (ib < 4u) ? ((ib < 2u) ? dv0.s0 : dv0.s1) : ((ib < 6u) ? dv0.s2 : dv0.s3);
            uint d1w = (ib < 4u) ? ((ib < 2u) ? dv1.s0 : dv1.s1) : ((ib < 6u) ? dv1.s2 : dv1.s3);
            float s0 = (float)as_half((ushort)((ib & 1u) ? (d0w >> 16) : (d0w & 0xFFFFu)));
            float s1 = (float)as_half((ushort)((ib & 1u) ? (d1w >> 16) : (d1w & 0xFFFFu)));
            acc0 += q2_dot_sub32(q0.s0, q0.s1, s0, xp + ib * 16u);
            acc1 += q2_dot_sub32(q1.s0, q1.s1, s1, xp + ib * 16u);
        }
    }

    uint id0 = nt0_raw * 16u + lane;
    uint id1 = nt1_raw * 16u + lane;
    float v0 = (id0 < vocab_size) ? acc0 : -1.0e30f;
    float v1 = (id1 < vocab_size) ? acc1 : -1.0e30f;

    __local float s_v[64];
    __local uint  s_i[64];

    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0u; k < 4u; ++k) {
        float m0 = sub_group_reduce_max(v0);
        float m1 = sub_group_reduce_max(v1);
        if (m0 >= m1) {
            uint wl = sub_group_reduce_min((v0 == m0) ? lane : 16u);
            uint wi = sub_group_broadcast(id0, wl);
            if (lane == 0u) {
                s_v[sg * 4u + k] = m0;
                s_i[sg * 4u + k] = wi;
            }
            if (lane == wl) v0 = -1.0e30f;
        } else {
            uint wl = sub_group_reduce_min((v1 == m1) ? lane : 16u);
            uint wi = sub_group_broadcast(id1, wl);
            if (lane == 0u) {
                s_v[sg * 4u + k] = m1;
                s_i[sg * 4u + k] = wi;
            }
            if (lane == wl) v1 = -1.0e30f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        float l0 = s_v[ 0u + lane], l1 = s_v[16u + lane], l2 = s_v[32u + lane], l3 = s_v[48u + lane];
        uint  i0 = s_i[ 0u + lane], i1 = s_i[16u + lane], i2 = s_i[32u + lane], i3 = s_i[48u + lane];
        __attribute__((opencl_unroll_hint(1)))
        for (uint k = 0u; k < 4u; ++k) {
            float bval = l0; uint bid = i0; uint bidx = 0u;
            if (l1 > bval) { bval = l1; bid = i1; bidx = 1u; }
            if (l2 > bval) { bval = l2; bid = i2; bidx = 2u; }
            if (l3 > bval) { bval = l3; bid = i3; bidx = 3u; }
            float mx = sub_group_reduce_max(bval);
            uint  wl = sub_group_reduce_min((bval == mx) ? lane : 16u);
            uint  wi = sub_group_broadcast(bid, wl);
            if (lane == 0u) {
                cand_vals[(ulong)wg * 4ul + (ulong)k] = mx;
                cand_ids[(ulong)wg * 4ul + (ulong)k]  = wi;
            }
            if (lane == wl) {
                if (bidx == 0u) l0 = -1.0e30f;
                else if (bidx == 1u) l1 = -1.0e30f;
                else if (bidx == 2u) l2 = -1.0e30f;
                else l3 = -1.0e30f;
            }
        }
    }
}
