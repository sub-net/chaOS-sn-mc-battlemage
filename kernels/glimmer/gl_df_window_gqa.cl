/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 2-Barrier Pipelined Split-K XMX FP16 DPAS Q=16 DFlash-2 Window GQA.
 *
 * Cuts WG barriers in HALF (`4 -> 2` per 16 tokens), overlaps K+V ring/block loads behind XMX DPAS +
 * softmax via double-buffered `s_v[2][8*128]`, and supports Split-K (`groups_z = n_splits`) over long
 * `T >= 512` windows (`21,216 B` SLM <= 32 KiB, `128-GRF`, `0` spills, `0` scratch, `DPAS=True`)!
 *
 * Launch grid: groups_x = 32 (Q heads), groups_y = 1, groups_z = n_splits (1 or 4/5/8/10), local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 6 or 7 x u64):
 *   desc[0]: attn_out_ptr (float/ushort [B, 4096] when n_splits == 1; float partial buffer when n_splits > 1)
 *   desc[1]: q_rot_ptr    (float [B, 4096])
 *   desc[2]: k_blk_ptr    (float [B, 1024])
 *   desc[3]: v_blk_ptr    (float [B, 1024])
 *   desc[4]: ring_ptr     (ushort BF16 [4096, 2048])
 *   desc[5]: (ulong)ctx_len | ((ulong)(block_size | (out_is_f16 << 31)) << 32)
 *   desc[6]: (ulong)n_splits (optional; 0 or 1 = single-pass)
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

static inline ushort8 bf16x8_to_f16u8(ushort8 kr) {
    half8 hv = (half8)(
        (half)bf16_to_f32(kr.s0), (half)bf16_to_f32(kr.s1),
        (half)bf16_to_f32(kr.s2), (half)bf16_to_f32(kr.s3),
        (half)bf16_to_f32(kr.s4), (half)bf16_to_f32(kr.s5),
        (half)bf16_to_f32(kr.s6), (half)bf16_to_f32(kr.s7)
    );
    return as_ushort8(hv);
}

static inline ushort8 f32x8_to_f16u8(float8 v) {
    return as_ushort8(convert_half8(v));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_df_window_gqa(
    __global const ulong * restrict desc
) {
    __global float *attn_out        = (__global float *)desc[0];
    __global ushort *attn_out_f16   = (__global ushort *)desc[0];
    __global const float *q_rot     = (__global const float *)desc[1];
    __global const float *k_blk     = (__global const float *)desc[2];
    __global const float *v_blk     = (__global const float *)desc[3];
    __global const ushort *ring     = (__global const ushort *)desc[4];
    uint ctx_len                    = (uint)(desc[5] & 0xFFFFFFFFul);
    uint blk_raw                    = (uint)(desc[5] >> 32);
    uint out_is_f16                 = blk_raw >> 31;
    uint block_size                 = blk_raw & 0x7FFFFFFFu;
    uint n_splits_raw               = (uint)(desc[6] & 0xFFFFFFFFul);
    uint n_splits                   = (n_splits_raw > 1u) ? n_splits_raw : 1u;

    uint qh   = get_group_id(0);          // 0..31
    uint sp   = get_group_id(2);          // 0..n_splits-1
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint kvh  = qh >> 2;                  // 0..7
    uint d    = sg * 16u + lane;          // 0..127

    const float scale_log2e = 0.12751744f;

    ushort q0_arr[8], q1_arr[8];
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        float v0 = (rr < block_size) ? (q_rot[(ulong)rr * 4096ul + (ulong)(qh * 128u + d)] * scale_log2e) : 0.0f;
        float v1 = (rr + 8u < block_size) ? (q_rot[(ulong)(rr + 8u) * 4096ul + (ulong)(qh * 128u + d)] * scale_log2e) : 0.0f;
        q0_arr[rr] = as_ushort((half)v0);
        q1_arr[rr] = as_ushort((half)v1);
    }
    short8 qa0 = as_short8(vload8(0, q0_arr));
    short8 qa1 = as_short8(vload8(0, q1_arr));

    __local ushort s_k[16 * 130];    // 4,160 B
    __local uint   s_v[2][8 * 128];  // 8,192 B (ping-pong)
    __local float  s_red[8 * 256];   // 8,192 B (also staged O output -> 0 scratch!)
    __local ushort s_p[16 * 17];     //   544 B
    __local float  s_corr[16];       //    64 B
    __local float  s_inv_l[16];      //    64 B

    float8 o0 = (float8)(0.0f);
    float8 o1 = (float8)(0.0f);

    uint r_a = sg * 2u;
    uint r_b = r_a + 1u;
    float m_a = -1.0e30f, l_a = 0.0f;
    float m_b = -1.0e30f, l_b = 0.0f;

    uint start_t     = (ctx_len > 2048u) ? (ctx_len - 2048u) : 0u;
    uint total_ctx   = ctx_len - start_t;
    uint total_tiles = ((total_ctx + 15u) >> 4) + 1u;

    uint ti_start = (sp * total_tiles) / n_splits;
    uint ti_end   = ((sp + 1u) * total_tiles) / n_splits;

    uint tk0 = sg * 2u;
    uint tk1 = tk0 + 1u;

    #define LOAD_DF_KV(TI_IDX, V_BUF) do { \
        bool _is_blk = ((TI_IDX) + 1u == total_tiles); \
        uint _t0 = start_t + (TI_IDX) * 16u; \
        ushort8 _ku0 = (ushort8)(0u), _ku1 = (ushort8)(0u); \
        ushort8 _vu0 = (ushort8)(0u), _vu1 = (ushort8)(0u); \
        if (!_is_blk) { \
            if (_t0 + tk0 < ctx_len) { \
                uint _cp0 = (_t0 + tk0) & 4095u; \
                __global const ushort *_p0 = ring + (ulong)_cp0 * 2048ul + (ulong)(kvh * 128u); \
                _ku0 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(_p0)); \
                _vu0 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(_p0 + 1024ul)); \
            } \
            if (_t0 + tk1 < ctx_len) { \
                uint _cp1 = (_t0 + tk1) & 4095u; \
                __global const ushort *_p1 = ring + (ulong)_cp1 * 2048ul + (ulong)(kvh * 128u); \
                _ku1 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(_p1)); \
                _vu1 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(_p1 + 1024ul)); \
            } \
        } else { \
            if (tk0 < block_size) { \
                _ku0 = f32x8_to_f16u8(as_float8(intel_sub_group_block_read8((__global const uint *)(k_blk + (ulong)tk0 * 1024ul + (ulong)(kvh * 128u))))); \
                _vu0 = f32x8_to_f16u8(as_float8(intel_sub_group_block_read8((__global const uint *)(v_blk + (ulong)tk0 * 1024ul + (ulong)(kvh * 128u))))); \
            } \
            if (tk1 < block_size) { \
                _ku1 = f32x8_to_f16u8(as_float8(intel_sub_group_block_read8((__global const uint *)(k_blk + (ulong)tk1 * 1024ul + (ulong)(kvh * 128u))))); \
                _vu1 = f32x8_to_f16u8(as_float8(intel_sub_group_block_read8((__global const uint *)(v_blk + (ulong)tk1 * 1024ul + (ulong)(kvh * 128u))))); \
            } \
        } \
        __local ushort *_sk0 = s_k + tk0 * 130u; \
        __local ushort *_sk1 = s_k + tk1 * 130u; \
        _sk0[  0u + lane] = _ku0.s0; _sk0[ 16u + lane] = _ku0.s1; _sk0[ 32u + lane] = _ku0.s2; _sk0[ 48u + lane] = _ku0.s3; \
        _sk0[ 64u + lane] = _ku0.s4; _sk0[ 80u + lane] = _ku0.s5; _sk0[ 96u + lane] = _ku0.s6; _sk0[112u + lane] = _ku0.s7; \
        _sk1[  0u + lane] = _ku1.s0; _sk1[ 16u + lane] = _ku1.s1; _sk1[ 32u + lane] = _ku1.s2; _sk1[ 48u + lane] = _ku1.s3; \
        _sk1[ 64u + lane] = _ku1.s4; _sk1[ 80u + lane] = _ku1.s5; _sk1[ 96u + lane] = _ku1.s6; _sk1[112u + lane] = _ku1.s7; \
        __local uint *_sv = s_v[(V_BUF)] + sg * 128u; \
        _sv[  0u + lane] = (uint)_vu0.s0 | ((uint)_vu1.s0 << 16); \
        _sv[ 16u + lane] = (uint)_vu0.s1 | ((uint)_vu1.s1 << 16); \
        _sv[ 32u + lane] = (uint)_vu0.s2 | ((uint)_vu1.s2 << 16); \
        _sv[ 48u + lane] = (uint)_vu0.s3 | ((uint)_vu1.s3 << 16); \
        _sv[ 64u + lane] = (uint)_vu0.s4 | ((uint)_vu1.s4 << 16); \
        _sv[ 80u + lane] = (uint)_vu0.s5 | ((uint)_vu1.s5 << 16); \
        _sv[ 96u + lane] = (uint)_vu0.s6 | ((uint)_vu1.s6 << 16); \
        _sv[112u + lane] = (uint)_vu0.s7 | ((uint)_vu1.s7 << 16); \
    } while (0)

    if (ti_start < ti_end) {
        LOAD_DF_KV(ti_start, 0u);
        barrier(CLK_LOCAL_MEM_FENCE);

        __attribute__((opencl_unroll_hint(1)))
        for (uint ti = ti_start; ti < ti_end; ++ti) {
            bool is_blk = (ti + 1u == total_tiles);
            uint t0   = start_t + ti * 16u;
            uint buf  = (ti - ti_start) & 1u;
            uint nbuf = buf ^ 1u;

            __local const uint *k_lane = (__local const uint *)(s_k + lane * 130u) + sg * 8u;
            int8 kb = (int8)(
                (int)k_lane[0], (int)k_lane[1], (int)k_lane[2], (int)k_lane[3],
                (int)k_lane[4], (int)k_lane[5], (int)k_lane[6], (int)k_lane[7]
            );
            float8 s0 = intel_sub_group_f16_f16_matrix_mad_k16(qa0, kb, (float8)(0.0f));
            float8 s1 = intel_sub_group_f16_f16_matrix_mad_k16(qa1, kb, (float8)(0.0f));

            uint rb = sg * 256u + lane;
            s_red[rb +  0u * 16u] = s0.s0; s_red[rb +  1u * 16u] = s0.s1;
            s_red[rb +  2u * 16u] = s0.s2; s_red[rb +  3u * 16u] = s0.s3;
            s_red[rb +  4u * 16u] = s0.s4; s_red[rb +  5u * 16u] = s0.s5;
            s_red[rb +  6u * 16u] = s0.s6; s_red[rb +  7u * 16u] = s0.s7;
            s_red[rb +  8u * 16u] = s1.s0; s_red[rb +  9u * 16u] = s1.s1;
            s_red[rb + 10u * 16u] = s1.s2; s_red[rb + 11u * 16u] = s1.s3;
            s_red[rb + 12u * 16u] = s1.s4; s_red[rb + 13u * 16u] = s1.s5;
            s_red[rb + 14u * 16u] = s1.s6; s_red[rb + 15u * 16u] = s1.s7;
            barrier(CLK_LOCAL_MEM_FENCE);

            bool col_valid = is_blk ? (lane < block_size) : (t0 + lane < ctx_len);
            {
                uint o_a = r_a * 16u + lane;
                float sc = s_red[o_a] + s_red[256u + o_a] + s_red[512u + o_a] + s_red[768u + o_a]
                         + s_red[1024u + o_a] + s_red[1280u + o_a] + s_red[1536u + o_a] + s_red[1792u + o_a];
                bool valid = (r_a < block_size) && col_valid;
                sc = valid ? sc : -1.0e30f;
                float tmax = sub_group_reduce_max(sc);
                float corr = 1.0f;
                float pv   = 0.0f;
                if (tmax > -1.0e20f) {
                    float m_new = fmax(m_a, tmax);
                    corr = (l_a > 0.0f) ? native_exp2(m_a - m_new) : 0.0f;
                    pv = valid ? native_exp2(sc - m_new) : 0.0f;
                    l_a = l_a * corr + sub_group_reduce_add(pv);
                    m_a = m_new;
                }
                s_p[r_a * 17u + lane] = as_ushort((half)pv);
                if (lane == 0u) s_corr[r_a] = corr;
            }
            {
                uint o_b = r_b * 16u + lane;
                float sc = s_red[o_b] + s_red[256u + o_b] + s_red[512u + o_b] + s_red[768u + o_b]
                         + s_red[1024u + o_b] + s_red[1280u + o_b] + s_red[1536u + o_b] + s_red[1792u + o_b];
                bool valid = (r_b < block_size) && col_valid;
                sc = valid ? sc : -1.0e30f;
                float tmax = sub_group_reduce_max(sc);
                float corr = 1.0f;
                float pv   = 0.0f;
                if (tmax > -1.0e20f) {
                    float m_new = fmax(m_b, tmax);
                    corr = (l_b > 0.0f) ? native_exp2(m_b - m_new) : 0.0f;
                    pv = valid ? native_exp2(sc - m_new) : 0.0f;
                    l_b = l_b * corr + sub_group_reduce_add(pv);
                    m_b = m_new;
                }
                s_p[r_b * 17u + lane] = as_ushort((half)pv);
                if (lane == 0u) s_corr[r_b] = corr;
            }

            if (ti + 1u < ti_end) {
                LOAD_DF_KV(ti + 1u, nbuf);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            o0 *= (float8)(s_corr[0], s_corr[1], s_corr[2], s_corr[3], s_corr[4], s_corr[5], s_corr[6], s_corr[7]);
            o1 *= (float8)(s_corr[8], s_corr[9], s_corr[10], s_corr[11], s_corr[12], s_corr[13], s_corr[14], s_corr[15]);

            short8 pa0 = as_short8((ushort8)(
                s_p[0u * 17u + lane], s_p[1u * 17u + lane], s_p[2u * 17u + lane], s_p[3u * 17u + lane],
                s_p[4u * 17u + lane], s_p[5u * 17u + lane], s_p[6u * 17u + lane], s_p[7u * 17u + lane]
            ));
            short8 pa1 = as_short8((ushort8)(
                s_p[ 8u * 17u + lane], s_p[ 9u * 17u + lane], s_p[10u * 17u + lane], s_p[11u * 17u + lane],
                s_p[12u * 17u + lane], s_p[13u * 17u + lane], s_p[14u * 17u + lane], s_p[15u * 17u + lane]
            ));
            __local const uint *sv_cur = s_v[buf];
            int8 vb = (int8)(
                (int)sv_cur[0u * 128u + d], (int)sv_cur[1u * 128u + d],
                (int)sv_cur[2u * 128u + d], (int)sv_cur[3u * 128u + d],
                (int)sv_cur[4u * 128u + d], (int)sv_cur[5u * 128u + d],
                (int)sv_cur[6u * 128u + d], (int)sv_cur[7u * 128u + d]
            );
            o0 = intel_sub_group_f16_f16_matrix_mad_k16(pa0, vb, o0);
            o1 = intel_sub_group_f16_f16_matrix_mad_k16(pa1, vb, o1);
        }
    }
    #undef LOAD_DF_KV

    // Stage O into dead `s_red[0..16*128)` -> zero scratch, compact <19 KiB ISA!
    s_red[ 0u * 128u + d] = o0.s0; s_red[ 1u * 128u + d] = o0.s1;
    s_red[ 2u * 128u + d] = o0.s2; s_red[ 3u * 128u + d] = o0.s3;
    s_red[ 4u * 128u + d] = o0.s4; s_red[ 5u * 128u + d] = o0.s5;
    s_red[ 6u * 128u + d] = o0.s6; s_red[ 7u * 128u + d] = o0.s7;
    s_red[ 8u * 128u + d] = o1.s0; s_red[ 9u * 128u + d] = o1.s1;
    s_red[10u * 128u + d] = o1.s2; s_red[11u * 128u + d] = o1.s3;
    s_red[12u * 128u + d] = o1.s4; s_red[13u * 128u + d] = o1.s5;
    s_red[14u * 128u + d] = o1.s6; s_red[15u * 128u + d] = o1.s7;

    if (n_splits > 1u) {
        if (lane == 0u) {
            s_corr[r_a]  = m_a;
            s_corr[r_b]  = m_b;
            s_inv_l[r_a] = l_a;
            s_inv_l[r_b] = l_b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        ulong ms_base = (ulong)n_splits * (ulong)block_size * 32ul * 128ul;
        __attribute__((opencl_unroll_hint(1)))
        for (uint rr = 0u; rr < block_size; ++rr) {
            ulong idx = ((ulong)sp * (ulong)block_size + (ulong)rr) * 32ul + (ulong)qh;
            attn_out[idx * 128ul + (ulong)d] = s_red[rr * 128u + d];
            if (d == 0u) {
                attn_out[ms_base + idx * 2ul + 0ul] = s_corr[rr];
                attn_out[ms_base + idx * 2ul + 1ul] = s_inv_l[rr];
            }
        }
        return;
    }

    if (lane == 0u) {
        s_inv_l[r_a] = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
        s_inv_l[r_b] = (l_b > 0.0f) ? (1.0f / l_b) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (uint rr = 0u; rr < block_size; ++rr) {
        float out_v = s_red[rr * 128u + d] * s_inv_l[rr];
        ulong out_off = (ulong)rr * 4096ul + (ulong)(qh * 128u + d);
        if (out_is_f16 != 0u) {
            attn_out_f16[out_off] = as_ushort((half)out_v);
        } else {
            attn_out[out_off] = out_v;
        }
    }
}
