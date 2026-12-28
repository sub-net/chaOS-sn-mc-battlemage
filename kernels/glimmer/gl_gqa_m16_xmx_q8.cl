/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Native INT8 XMX DPAS (`i8_i8_matrix_mad_k32`) Q=16 Causal GQA
 * FlashAttention-2 + Split-K on Q8_0 Global-NoPE KV Cache (`Q=32, KV=2, D=128`, `528 B/row`).
 *
 * Key upgrades over FP16-dequant Q8_0 GQA:
 *   - Quantizes `Q[0..15, 0..127]` once per head to symmetric per-row `int8` (`q_amax / 127.0f`).
 *   - Streams raw `Q8_0` `K` bytes directly into VNNI4-native SLM `s_k[16 * 34]` (ZERO `K` FP16 dequant!).
 *   - Computes `Q @ K^T` with ONE native Xe2 INT8 XMX DPAS (`intel_sub_group_i8_i8_matrix_mad_k32`) per SG
 *     (`sg_k = sg & 3` splits `D=128` into 4x32 slices, `sg_m = sg >> 2` splits `Q=16` into 2x8 row halves)
 *     -> 2x fewer DPAS, 2x fewer `s_red` reductions (4 SGs instead of 8), and 2x smaller `s_k` SLM!
 *   - Keeps `P @ V` in FP16 XMX DPAS (`s_v` double-buffered) so softmax weights stay full FP16 precision.
 *
 * ABI-identical to `gl_gqa_m16_xmx.cl` (for Global layers where `is_swa == 0`, `desc[5] & 0xFFFFFFFF` carries
 * `max_seq_len` so `kv_scales = kv_data + max_seq_len * 512`).
 *
 * Launch grid: groups_x = 32, groups_y = ceil(B / 16), groups_z = n_splits, local = (128, 1, 1).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline ushort4 i8x4_to_f16u4(uint packed, half sc) {
    char4 c = as_char4(packed);
    half4 h = (half4)((half)c.s0 * sc, (half)c.s1 * sc, (half)c.s2 * sc, (half)c.s3 * sc);
    return as_ushort4(h);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_gqa_m16_xmx_q8(
    __global const ulong * restrict desc
) {
    __global float *attn_out        = (__global float *)desc[0];
    __global ushort *attn_out_f16   = (__global ushort *)desc[0];
    __global const float *q_rot     = (__global const float *)desc[1];
    __global const char *kv_data    = (__global const char *)desc[2];
    __global const float *qkvg_in   = (__global const float *)desc[3];
    uint base_pos                   = (uint)(desc[4] & 0xFFFFFFFFul);
    uint flags                      = (uint)(desc[4] >> 32);
    uint max_seq_len                = (uint)(desc[5] & 0xFFFFFFFFul);
    float attn_scale_log2e          = as_float((uint)(desc[5] >> 32));
    uint B                          = (uint)(desc[6] & 0xFFFFFFFFul);
    uint n_splits_raw               = (uint)(desc[6] >> 32);
    uint n_splits                   = (n_splits_raw > 1u) ? n_splits_raw : 1u;

    uint out_is_f16 = (flags >> 1) & 1u;
    uint is_tree    = (flags >> 2) & 1u;
    __global const uint *tree_anc = (is_tree != 0u) ? (__global const uint *)desc[7] : 0;
    __global const float *kv_scales = (__global const float *)(kv_data + (ulong)max_seq_len * 512ul);

    uint qh   = get_group_id(0);          // 0..31
    uint r0   = get_group_id(1) * 16u;    // 0, 16, ...
    uint sp   = get_group_id(2);          // 0..n_splits-1
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    if (r0 >= B) return;

    uint m_blk = min(16u, B - r0);
    uint kvh   = qh >> 4;                 // 0..1
    uint d     = sg * 16u + lane;         // 0..127 (used for P@V and epilogue)
    uint sg_k  = sg & 3u;                 // 0..3 -> 32-dim slice of D=128
    uint sg_m  = sg >> 2;                 // 0..1 -> query row half (0..7 or 8..15)

    __local uint   s_k[16 * 34];          // 2,176 B (raw i8 VNNI4 K, bank-conflict-free stride 34)
    __local uint   s_v[2][8 * 128];       // 8,192 B (ping-pong FP16 VNNI V)
    __local float  s_red[16 * 128];       // 8,192 B (shared: 4*256 int s_red_i in loop, 16*128 float out in epilogue)
    __local ushort s_p[16 * 17];          //   544 B
    __local float  s_ksc[16];             //    64 B
    __local float  s_qsc[16];             //    64 B (q_scale * attn_scale_log2e)
    __local float  s_qinv[16];            //    64 B (127.0f / q_amax)
    __local float  s_corr[16];            //    64 B
    __local float  s_inv_l[16];           //    64 B
    __local int *s_red_i = (__local int *)s_red;

    // 1. Symmetric per-row INT8 quantization of Q[0..m_blk-1, 0..127] once per head.
    uint r_a = sg * 2u;
    uint r_b = r_a + 1u;
    {
        float amax_a = 0.0f;
        if (r_a < m_blk) {
            __global const float *qp = q_rot + (ulong)(r0 + r_a) * 4096ul + (ulong)(qh * 128u);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                amax_a = fmax(amax_a, fabs(qp[k * 16u + lane]));
            }
        }
        amax_a = sub_group_reduce_max(amax_a);
        if (lane == 0u) {
            s_qsc[r_a]  = (amax_a > 0.0f) ? ((amax_a * (1.0f / 127.0f)) * attn_scale_log2e) : 0.0f;
            s_qinv[r_a] = (amax_a > 0.0f) ? (127.0f / amax_a) : 0.0f;
        }

        float amax_b = 0.0f;
        if (r_b < m_blk) {
            __global const float *qp = q_rot + (ulong)(r0 + r_b) * 4096ul + (ulong)(qh * 128u);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                amax_b = fmax(amax_b, fabs(qp[k * 16u + lane]));
            }
        }
        amax_b = sub_group_reduce_max(amax_b);
        if (lane == 0u) {
            s_qsc[r_b]  = (amax_b > 0.0f) ? ((amax_b * (1.0f / 127.0f)) * attn_scale_log2e) : 0.0f;
            s_qinv[r_b] = (amax_b > 0.0f) ? (127.0f / amax_b) : 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    ushort q_arr[8];
    uint q_koff = sg_k * 32u + lane * 2u;
    uint r_half = sg_m * 8u;
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint row_l = r_half + rr;
        if (row_l < m_blk) {
            __global const float *qp = q_rot + (ulong)(r0 + row_l) * 4096ul + (ulong)(qh * 128u + q_koff);
            float qinv = s_qinv[row_l];
            int q0 = clamp((int)rint(qp[0] * qinv), -127, 127);
            int q1 = clamp((int)rint(qp[1] * qinv), -127, 127);
            q_arr[rr] = (ushort)(((uint)q0 & 0xFFu) | (((uint)q1 & 0xFFu) << 8));
        } else {
            q_arr[rr] = 0u;
        }
    }
    short8 qa_i8 = as_short8(vload8(0, q_arr));
    float qsc_a  = s_qsc[r_a];
    float qsc_b  = s_qsc[r_b];

    float8 o0 = (float8)(0.0f);
    float8 o1 = (float8)(0.0f);

    uint qpos_a = base_pos + r0 + r_a;
    uint qpos_b = base_pos + r0 + r_b;
    uint anc_a  = (is_tree != 0u && r_a < m_blk) ? tree_anc[r_a] : 0u;
    uint anc_b  = (is_tree != 0u && r_b < m_blk) ? tree_anc[r_b] : 0u;

    float m_a = -1.0e30f, l_a = 0.0f;
    float m_b = -1.0e30f, l_b = 0.0f;

    uint last_qpos = base_pos + r0 + m_blk - 1u;
    uint max_end_t = last_qpos + 1u;
    uint n_tiles   = (max_end_t + 15u) >> 4;

    uint tk0 = sg * 2u;
    uint tk1 = tk0 + 1u;
    uint d4  = lane * 4u;

    #define LOAD_KV_TILE(T_BASE, V_BUF) do { \
        uint _te = (T_BASE) + tk0; \
        uint _to = (T_BASE) + tk1; \
        uint2 _ku0 = (uint2)(0u, 0u), _ku1 = (uint2)(0u, 0u); \
        float _ks0 = 0.0f, _ks1 = 0.0f; \
        ushort4 _v0a = (ushort4)(0u), _v0b = (ushort4)(0u); \
        ushort4 _v1a = (ushort4)(0u), _v1b = (ushort4)(0u); \
        if (_te < max_end_t) { \
            __global const char *_p0 = kv_data + (ulong)_te * 512ul + (ulong)(kvh * 128u); \
            _ku0 = intel_sub_group_block_read2((__global const uint *)_p0); \
            uint2 _vu0 = intel_sub_group_block_read2((__global const uint *)(_p0 + 256ul)); \
            _ks0 = kv_scales[(ulong)_te * 4ul + (ulong)kvh]; \
            half _vs0 = (half)kv_scales[(ulong)_te * 4ul + 2ul + (ulong)kvh]; \
            _v0a = i8x4_to_f16u4(_vu0.s0, _vs0); _v0b = i8x4_to_f16u4(_vu0.s1, _vs0); \
        } \
        if (_to < max_end_t) { \
            __global const char *_p1 = kv_data + (ulong)_to * 512ul + (ulong)(kvh * 128u); \
            _ku1 = intel_sub_group_block_read2((__global const uint *)_p1); \
            uint2 _vu1 = intel_sub_group_block_read2((__global const uint *)(_p1 + 256ul)); \
            _ks1 = kv_scales[(ulong)_to * 4ul + (ulong)kvh]; \
            half _vs1 = (half)kv_scales[(ulong)_to * 4ul + 2ul + (ulong)kvh]; \
            _v1a = i8x4_to_f16u4(_vu1.s0, _vs1); _v1b = i8x4_to_f16u4(_vu1.s1, _vs1); \
        } \
        s_k[tk0 * 34u + lane]       = _ku0.s0; \
        s_k[tk0 * 34u + 16u + lane] = _ku0.s1; \
        s_k[tk1 * 34u + lane]       = _ku1.s0; \
        s_k[tk1 * 34u + 16u + lane] = _ku1.s1; \
        if (lane == 0u) { \
            s_ksc[tk0] = _ks0; \
            s_ksc[tk1] = _ks1; \
        } \
        __local uint *_sv = s_v[(V_BUF)] + sg * 128u; \
        _sv[d4 + 0u] = (uint)_v0a.s0 | ((uint)_v1a.s0 << 16); \
        _sv[d4 + 1u] = (uint)_v0a.s1 | ((uint)_v1a.s1 << 16); \
        _sv[d4 + 2u] = (uint)_v0a.s2 | ((uint)_v1a.s2 << 16); \
        _sv[d4 + 3u] = (uint)_v0a.s3 | ((uint)_v1a.s3 << 16); \
        _sv[64u + d4 + 0u] = (uint)_v0b.s0 | ((uint)_v1b.s0 << 16); \
        _sv[64u + d4 + 1u] = (uint)_v0b.s1 | ((uint)_v1b.s1 << 16); \
        _sv[64u + d4 + 2u] = (uint)_v0b.s2 | ((uint)_v1b.s2 << 16); \
        _sv[64u + d4 + 3u] = (uint)_v0b.s3 | ((uint)_v1b.s3 << 16); \
    } while (0)

    uint tiles_per_sp = (n_tiles + n_splits - 1u) / n_splits;
    uint ti_start     = (n_splits > 1u) ? (sp * tiles_per_sp) : 0u;
    uint ti_end       = (n_splits > 1u) ? min(ti_start + tiles_per_sp, n_tiles) : n_tiles;

    if (ti_start < ti_end) {
        LOAD_KV_TILE(ti_start * 16u, 0u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint rb_i = sg_k * 256u + r_half * 16u + lane;

    __attribute__((opencl_unroll_hint(1)))
    for (uint ti = ti_start; ti < ti_end; ++ti) {
        uint t0   = ti * 16u;
        uint buf  = (ti - ti_start) & 1u;
        uint nbuf = buf ^ 1u;

        // Native Xe2 INT8 XMX DPAS: ONE i8_i8_k32 per SG, ZERO K dequantization!
        __local const uint *k_lane = s_k + lane * 34u + sg_k * 8u;
        int8 kb = (int8)(
            (int)k_lane[0], (int)k_lane[1], (int)k_lane[2], (int)k_lane[3],
            (int)k_lane[4], (int)k_lane[5], (int)k_lane[6], (int)k_lane[7]
        );
        int8 si = intel_sub_group_i8_i8_matrix_mad_k32(qa_i8, kb, (int8)(0));

        s_red_i[rb_i + 0u * 16u] = si.s0; s_red_i[rb_i + 1u * 16u] = si.s1;
        s_red_i[rb_i + 2u * 16u] = si.s2; s_red_i[rb_i + 3u * 16u] = si.s3;
        s_red_i[rb_i + 4u * 16u] = si.s4; s_red_i[rb_i + 5u * 16u] = si.s5;
        s_red_i[rb_i + 6u * 16u] = si.s6; s_red_i[rb_i + 7u * 16u] = si.s7;
        barrier(CLK_LOCAL_MEM_FENCE);

        uint t_col = t0 + lane;
        float ksc_t = s_ksc[lane];
        {
            uint o_a = r_a * 16u + lane;
            int acc_i = s_red_i[o_a] + s_red_i[256u + o_a] + s_red_i[512u + o_a] + s_red_i[768u + o_a];
            float sc = (float)acc_i * (qsc_a * ksc_t);
            bool valid;
            if (is_tree != 0u) {
                if (r_a >= m_blk || t_col >= max_end_t) {
                    valid = false;
                } else if (t_col < base_pos) {
                    valid = true;
                } else {
                    valid = ((anc_a >> (t_col - base_pos)) & 1u) != 0u;
                }
            } else {
                valid = (r_a < m_blk) && (t_col <= qpos_a);
            }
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
            int acc_i = s_red_i[o_b] + s_red_i[256u + o_b] + s_red_i[512u + o_b] + s_red_i[768u + o_b];
            float sc = (float)acc_i * (qsc_b * ksc_t);
            bool valid;
            if (is_tree != 0u) {
                if (r_b >= m_blk || t_col >= max_end_t) {
                    valid = false;
                } else if (t_col < base_pos) {
                    valid = true;
                } else {
                    valid = ((anc_b >> (t_col - base_pos)) & 1u) != 0u;
                }
            } else {
                valid = (r_b < m_blk) && (t_col <= qpos_b);
            }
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
            LOAD_KV_TILE(t0 + 16u, nbuf);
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
    #undef LOAD_KV_TILE

    // Ensure all SGs finished reading s_red_i before reusing s_red for epilogue output.
    barrier(CLK_LOCAL_MEM_FENCE);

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

        ulong ms_base = (ulong)n_splits * (ulong)B * 32ul * 128ul;
        __attribute__((opencl_unroll_hint(1)))
        for (uint rr = 0u; rr < m_blk; ++rr) {
            uint row = r0 + rr;
            ulong idx = ((ulong)sp * (ulong)B + (ulong)row) * 32ul + (ulong)qh;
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
    for (uint rr = 0u; rr < m_blk; ++rr) {
        uint row = r0 + rr;
        float ov = s_red[rr * 128u + d] * s_inv_l[rr];
        float g  = qkvg_in[(ulong)row * 8704ul + 4608ul + (ulong)(qh * 128u + d)];
        float out_v = ov / (1.0f + native_exp(-g));
        ulong out_off = (ulong)row * 4096ul + (ulong)(qh * 128u + d);
        if (out_is_f16 != 0u) {
            attn_out_f16[out_off] = as_ushort((half)out_v);
        } else {
            attn_out[out_off] = out_v;
        }
    }
}
