/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 2-Barrier Pipelined 4-Way-Red XMX FP16 DPAS Q=16 Causal GQA.
 *
 * Upgrades over v34 `gl_gqa_m16_xmx.cl`:
 *   - Splits `Q @ K^T` across `sg_m = sg >> 2` (2x8 query rows) x `sg_k = sg & 3` (4x32 dims of D=128):
 *     cuts `s_red` SLM in HALF (`8,192 -> 4,096 B`), cuts `s_red` SLM writes 2x (`16 -> 8/lane`),
 *     cuts softmax reduction sums 2x (`8-way -> 4-way`), and reuses dead `s_v` for epilogue staging!
 *   - Interior-tile fast path (`t0 + 15 < base_pos && t0 >= max_rstart`) eliminates per-row causal/SWA/tree
 *     branching on 99%+ of tiles while keeping compact `< 19 KiB ok` L1-I for hot 39-layer SWA execution!
 *
 * Launch grid: groups_x = 32, groups_y = ceil(B / 16), groups_z = n_splits, local = (128, 1, 1).
 * Descriptor: unchanged ABI.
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

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_gqa_m16_xmx(
    __global const ulong * restrict desc
) {
    __global float *attn_out        = (__global float *)desc[0];
    __global ushort *attn_out_f16   = (__global ushort *)desc[0];
    __global const float *q_rot     = (__global const float *)desc[1];
    __global const ushort *kv_layer = (__global const ushort *)desc[2];
    __global const float *qkvg_in   = (__global const float *)desc[3];
    uint base_pos                   = (uint)(desc[4] & 0xFFFFFFFFul);
    uint flags                      = (uint)(desc[4] >> 32);
    uint swa_window                 = (uint)(desc[5] & 0xFFFFFFFFul);
    float attn_scale_log2e          = as_float((uint)(desc[5] >> 32));
    uint B                          = (uint)(desc[6] & 0xFFFFFFFFul);
    uint n_splits_raw               = (uint)(desc[6] >> 32);
    uint n_splits                   = (n_splits_raw > 1u) ? n_splits_raw : 1u;

    uint is_swa     = flags & 1u;
    uint out_is_f16 = (flags >> 1) & 1u;
    uint is_tree    = (flags >> 2) & 1u;
    __global const uint *tree_anc   = (is_tree != 0u) ? (__global const uint *)desc[7] : 0;
    __global const uint *tree_depth = (is_tree != 0u) ? (__global const uint *)desc[8] : 0;

    uint qh   = get_group_id(0);          // 0..31
    uint r0   = get_group_id(1) * 16u;    // 0, 16, ...
    uint sp   = get_group_id(2);          // 0..n_splits-1
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    if (r0 >= B) return;

    uint m_blk  = min(16u, B - r0);
    uint kvh    = qh >> 4;                // 0..1
    uint d      = sg * 16u + lane;        // 0..127 (for P@V and epilogue)
    uint sg_k   = sg & 3u;                // 0..3 -> 32-dim slice of D=128
    uint sg_m   = sg >> 2;                // 0..1 -> query row half (0..7 or 8..15)
    uint r_half = sg_m * 8u;
    uint mask   = (swa_window << 1) - 1u;

    // Each SG owns 8 query rows x 32 dims (`qa0` = dims +0..15, `qa1` = dims +16..31) — SAME 2 short8 regs!
    uint q_d0 = sg_k * 32u + lane;
    uint q_d1 = q_d0 + 16u;
    ushort q0_arr[8], q1_arr[8];
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        uint rl = r_half + rr;
        float v0 = (rl < m_blk) ? (q_rot[(ulong)(r0 + rl) * 4096ul + (ulong)(qh * 128u + q_d0)] * attn_scale_log2e) : 0.0f;
        float v1 = (rl < m_blk) ? (q_rot[(ulong)(r0 + rl) * 4096ul + (ulong)(qh * 128u + q_d1)] * attn_scale_log2e) : 0.0f;
        q0_arr[rr] = as_ushort((half)v0);
        q1_arr[rr] = as_ushort((half)v1);
    }
    short8 qa0 = as_short8(vload8(0, q0_arr));
    short8 qa1 = as_short8(vload8(0, q1_arr));

    // 17,056 B total SLM (`-4,160 B` vs v34 `21,216 B`!): 4-way `s_red`, epilogue reuses dead `s_v`!
    __local ushort s_k[16 * 130];    // 4,160 B
    __local uint   s_v[2][8 * 128];  // 8,192 B (ping-pong; reused as `float[16*128]` in epilogue!)
    __local float  s_red[4 * 256];   // 4,096 B (HALF of v34 `8 * 256`!)
    __local ushort s_p[16 * 17];     //   544 B
    __local float  s_corr[16];       //    64 B

    float8 o0 = (float8)(0.0f);
    float8 o1 = (float8)(0.0f);

    uint r_a = sg * 2u;
    uint r_b = r_a + 1u;
    uint qpos_a = (is_tree != 0u && r_a < m_blk) ? (base_pos + tree_depth[r_a]) : (base_pos + r0 + r_a);
    uint qpos_b = (is_tree != 0u && r_b < m_blk) ? (base_pos + tree_depth[r_b]) : (base_pos + r0 + r_b);
    uint anc_a  = (is_tree != 0u && r_a < m_blk) ? tree_anc[r_a] : 0u;
    uint anc_b  = (is_tree != 0u && r_b < m_blk) ? tree_anc[r_b] : 0u;
    uint rstart_a = (is_swa != 0u && qpos_a >= swa_window) ? (qpos_a - swa_window + 1u) : 0u;
    uint rstart_b = (is_swa != 0u && qpos_b >= swa_window) ? (qpos_b - swa_window + 1u) : 0u;

    float m_a = -1.0e30f, l_a = 0.0f;
    float m_b = -1.0e30f, l_b = 0.0f;

    uint first_qpos  = base_pos + r0;
    uint last_qpos   = base_pos + r0 + m_blk - 1u;
    uint min_start_t = (is_swa != 0u && first_qpos >= swa_window) ? (first_qpos - swa_window + 1u) : 0u;
    uint max_rstart  = (is_swa != 0u && last_qpos >= swa_window) ? (last_qpos - swa_window + 1u) : 0u;
    uint max_end_t   = last_qpos + 1u;
    uint n_tiles     = (max_end_t > min_start_t) ? ((max_end_t - min_start_t + 15u) >> 4) : 0u;

    uint tk0 = sg * 2u;
    uint tk1 = tk0 + 1u;

    #define LOAD_KV_TILE(T_BASE, V_BUF) do { \
        uint _te = (T_BASE) + tk0; \
        uint _to = (T_BASE) + tk1; \
        ushort8 _ku0 = (ushort8)(0u), _ku1 = (ushort8)(0u); \
        ushort8 _vu0 = (ushort8)(0u), _vu1 = (ushort8)(0u); \
        if (_te < max_end_t) { \
            uint _cp0 = (is_swa != 0u) ? (_te & mask) : _te; \
            __global const ushort *_p0 = kv_layer + (ulong)_cp0 * 512ul + (ulong)(kvh * 128u); \
            _ku0 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(_p0)); \
            _vu0 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(_p0 + 256ul)); \
        } \
        if (_to < max_end_t) { \
            uint _cp1 = (is_swa != 0u) ? (_to & mask) : _to; \
            __global const ushort *_p1 = kv_layer + (ulong)_cp1 * 512ul + (ulong)(kvh * 128u); \
            _ku1 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(_p1)); \
            _vu1 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(_p1 + 256ul)); \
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

    uint tiles_per_sp = (n_tiles + n_splits - 1u) / n_splits;
    uint ti_start     = (n_splits > 1u) ? (sp * tiles_per_sp) : 0u;
    uint ti_end       = (n_splits > 1u) ? min(ti_start + tiles_per_sp, n_tiles) : n_tiles;

    if (ti_start < ti_end) {
        LOAD_KV_TILE(min_start_t + ti_start * 16u, 0u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint rb = sg_k * 256u + r_half * 16u + lane;

    __attribute__((opencl_unroll_hint(1)))
    for (uint ti = ti_start; ti < ti_end; ++ti) {
        uint t0   = min_start_t + ti * 16u;
        uint buf  = (ti - ti_start) & 1u;
        uint nbuf = buf ^ 1u;

        // Phase A: 2x FP16 DPAS over 32 dims -> ONLY 8 floats/lane written to `s_red` (2x less SLM traffic!).
        __local const uint *k_lane = (__local const uint *)(s_k + lane * 130u) + sg_k * 16u;
        int8 kb0 = (int8)(
            (int)k_lane[0], (int)k_lane[1], (int)k_lane[2], (int)k_lane[3],
            (int)k_lane[4], (int)k_lane[5], (int)k_lane[6], (int)k_lane[7]
        );
        int8 kb1 = (int8)(
            (int)k_lane[ 8], (int)k_lane[ 9], (int)k_lane[10], (int)k_lane[11],
            (int)k_lane[12], (int)k_lane[13], (int)k_lane[14], (int)k_lane[15]
        );
        float8 s = intel_sub_group_f16_f16_matrix_mad_k16(qa0, kb0, (float8)(0.0f));
        s        = intel_sub_group_f16_f16_matrix_mad_k16(qa1, kb1, s);

        s_red[rb + 0u * 16u] = s.s0; s_red[rb + 1u * 16u] = s.s1;
        s_red[rb + 2u * 16u] = s.s2; s_red[rb + 3u * 16u] = s.s3;
        s_red[rb + 4u * 16u] = s.s4; s_red[rb + 5u * 16u] = s.s5;
        s_red[rb + 6u * 16u] = s.s6; s_red[rb + 7u * 16u] = s.s7;
        barrier(CLK_LOCAL_MEM_FENCE);

        // Phase B: 4-way softmax reduction (HALF of v34's 8-way reads!) + overlapped next-tile prefetch!
        uint t_col = t0 + lane;
        bool interior = (t0 + 15u < base_pos) && (is_swa == 0u || t0 >= max_rstart);
        {
            uint o_a = r_a * 16u + lane;
            float sc = (s_red[o_a] + s_red[256u + o_a]) + (s_red[512u + o_a] + s_red[768u + o_a]);
            bool valid;
            if (interior) {
                valid = (r_a < m_blk);
            } else if (is_tree != 0u) {
                if (r_a >= m_blk || t_col >= max_end_t) valid = false;
                else if (t_col < base_pos) valid = (t_col >= rstart_a);
                else valid = ((anc_a >> (t_col - base_pos)) & 1u) != 0u;
            } else {
                valid = (r_a < m_blk) && (t_col >= rstart_a) && (t_col <= qpos_a);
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
            float sc = (s_red[o_b] + s_red[256u + o_b]) + (s_red[512u + o_b] + s_red[768u + o_b]);
            bool valid;
            if (interior) {
                valid = (r_b < m_blk);
            } else if (is_tree != 0u) {
                if (r_b >= m_blk || t_col >= max_end_t) valid = false;
                else if (t_col < base_pos) valid = (t_col >= rstart_b);
                else valid = ((anc_b >> (t_col - base_pos)) & 1u) != 0u;
            } else {
                valid = (r_b < m_blk) && (t_col >= rstart_b) && (t_col <= qpos_b);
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

        // Phase C: Rescale `o0, o1` and accumulate `O += P @ V`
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

    // Ensure all SGs finished reading `s_v` before reusing `s_v` (`8,192 B`) for epilogue output staging!
    barrier(CLK_LOCAL_MEM_FENCE);
    __local float *s_out = (__local float *)&s_v[0][0];
    __local float *s_inv_l = s_red; // dead after K-loop!

    s_out[ 0u * 128u + d] = o0.s0; s_out[ 1u * 128u + d] = o0.s1;
    s_out[ 2u * 128u + d] = o0.s2; s_out[ 3u * 128u + d] = o0.s3;
    s_out[ 4u * 128u + d] = o0.s4; s_out[ 5u * 128u + d] = o0.s5;
    s_out[ 6u * 128u + d] = o0.s6; s_out[ 7u * 128u + d] = o0.s7;
    s_out[ 8u * 128u + d] = o1.s0; s_out[ 9u * 128u + d] = o1.s1;
    s_out[10u * 128u + d] = o1.s2; s_out[11u * 128u + d] = o1.s3;
    s_out[12u * 128u + d] = o1.s4; s_out[13u * 128u + d] = o1.s5;
    s_out[14u * 128u + d] = o1.s6; s_out[15u * 128u + d] = o1.s7;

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
            attn_out[idx * 128ul + (ulong)d] = s_out[rr * 128u + d];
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
        float ov = s_out[rr * 128u + d] * s_inv_l[rr];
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
