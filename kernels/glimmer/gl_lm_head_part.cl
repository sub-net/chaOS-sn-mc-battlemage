/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 1-Pass-Per-WG 1.5 KiB-SLM Direct-FP16 (`uint4` Broadcast) LM Head.
 *
 * Cuts SLM >10x from `16,384 B` -> **`1,536 B`** (`4 KiB` HW bucket -> **100% occupancy = 64 SGs/core!**):
 *   - Drops `13 KiB` `s_x` SLM: streams `13.3 KiB` L1-resident `x_f16` via `vload4(uint)` (`d32x4` uniform broadcast!)
 *     shared across 2 contiguous 16-SG bursts (`nt0 = wg*32 + sg`, `nt1 = nt0 + 16`) with 2x-MLP `block_read8`!
 *   - Greedy fast path (`inv_temp == 0.0f`): tracks raw `argmax` in registers and applies `out_mult` +
 *     `softcap * tanh` ONCE to the single WG winner (instead of 202,048 `tanh` calls!).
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
    __global const uint *x_u32    = (__global const uint *)desc[2];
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

    // 1,536 B exact SLM (`4 KiB` HW bucket): LUTs in K-loop, reused as `s_v[16]`/`s_i[16]` in epilogue!
    __local uint s_mem[384];
    __local half2 *s_e2m1  = (__local half2 *)s_mem;
    __local float *s_ue4m3 = (__local float *)(s_mem + 256u);
    s_e2m1[tid] = (half2)(e2m1_1x_f16(tid & 0xFu), e2m1_1x_f16(tid >> 4));
    if (tid < 128u) {
        s_ue4m3[tid] = ue4m3_to_f32(tid);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint v_tiles = vocab_size >> 4;
    uint k64_tot = hidden_size >> 6;

    float best_v  = -1.0e30f;
    uint  best_id = 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint wg_t = wg; wg_t * 32u < v_tiles; wg_t += grid_x) {
        uint nt0_raw = wg_t * 32u + sg;
        uint nt1_raw = nt0_raw + 16u;
        bool nt0_ok  = (nt0_raw < v_tiles);
        bool nt1_ok  = (nt1_raw < v_tiles);
        uint nt0     = nt0_ok ? nt0_raw : (v_tiles - 1u);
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

            __global const uint *xp = x_u32 + (ulong)(k64 << 5); // 64 FP16 = 32 uint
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
            if (k64 + 1u < k64_tot) {
                uint nk = k64 + 1u;
                pw0 = intel_sub_group_block_read8(wt0 + (ulong)(nk * 128u));
                ps0 = intel_sub_group_block_read(st0 + (ulong)(nk * 16u));
            }
            PAIR16(24u, w0l, w0h, pw1.s6, pw1.s7, s0l, ps1 >> 24);
            #undef PAIR16
        }

        if (nt0_ok) {
            uint r0 = nt0_raw * 16u + lane;
            float v0 = (inv_temp == 0.0f) ? acc0 : score_logit(acc0, r0, scale_mul, softcap, inv_temp, seed);
            if (v0 > best_v) { best_v = v0; best_id = r0; }
        }
        if (nt1_ok) {
            uint r1 = nt1_raw * 16u + lane;
            float v1 = (inv_temp == 0.0f) ? acc1 : score_logit(acc1, r1, scale_mul, softcap, inv_temp, seed);
            if (v1 > best_v) { best_v = v1; best_id = r1; }
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);
    __local float *s_v = (__local float *)s_mem;
    __local uint  *s_i = (__local uint *)(s_mem + 16u);

    float sg_max = sub_group_reduce_max(best_v);
    uint  sg_win = sub_group_reduce_min((best_v == sg_max) ? best_id : 0xFFFFFFFFu);
    if (lane == 0u) {
        s_v[sg] = sg_max;
        s_i[sg] = sg_win;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg == 0u) {
        float lv = s_v[lane];
        uint  li = s_i[lane];
        float wg_max = sub_group_reduce_max(lv);
        uint  wg_win = sub_group_reduce_min((lv == wg_max) ? li : 0xFFFFFFFFu);
        if (lane == 0u) {
            float final_v = (inv_temp == 0.0f)
                ? score_logit(wg_max, wg_win, scale_mul, softcap, 0.0f, seed)
                : wg_max;
            part_vals[wg] = final_v;
            part_ids[wg]  = wg_win;
        }
    }
}
