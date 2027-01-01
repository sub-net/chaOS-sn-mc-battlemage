/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Zero-Barrier-In-Loop 2D-Block-IO Native INT8 QK + FP16 PV XMX DPAS
 * Q=16 Causal GQA FlashAttention-2 + Split-K on Q8_0 Global-NoPE KV Cache (`Q=32, KV=2, D=128`, `528 B/row`).
 *
 * Splits 8 SGs into `sg_m = sg >> 2` (2x8 Q-rows) x `sg_d = (sg >> 1) & 1` (2x64 D-halves) x `sg_t = sg & 1`
 * (2-way contiguous K_TILE=32 split):
 *   - ZERO WG barriers and ZERO SLM traffic inside the entire 64K-token loop!
 *   - Hardware `2d_block_read_transpose_32b_16r8x1c` streams K into INT8 XMX DPAS (`k32`) with auto OOB zero-pad.
 *   - Hardware `2d_block_read_transform_8b_32r16x1c` streams 32 tokens of V directly in VNNI4; tile-max `v_sc`
 *     factoring eliminates all per-element V multiplies (exact FP16 `char -> half`!).
 *   - `8,512 B` total SLM (<= 16 KiB Xe2 bucket -> 2x occupancy!), 1 single final merge barrier, `128-GRF`, 0 spill!
 *
 * Launch grid: groups_x = 32, groups_y = ceil(B / 16), groups_z = n_splits, local = (128, 1, 1).
 * Descriptor: unchanged ABI.
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline int2 i8x4_to_f16_int2(uint packed) {
    return as_int2(convert_half4(as_char4(packed)));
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
    __global const uint *tree_anc   = (is_tree != 0u) ? (__global const uint *)desc[7] : 0;
    __global const float *kv_scales = (__global const float *)(kv_data + (ulong)max_seq_len * 512ul);

    uint qh   = get_group_id(0);          // 0..31
    uint r0   = get_group_id(1) * 16u;    // 0, 16, ...
    uint sp   = get_group_id(2);          // 0..n_splits-1
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    if (r0 >= B) return;

    uint m_blk  = min(16u, B - r0);
    uint kvh    = qh >> 4;                // 0..1
    uint sg_m   = sg >> 2;                // 0..1 (rows 0..7 or 8..15)
    uint sg_d   = (sg >> 1) & 1u;         // 0..1 (dims 0..63 or 64..127)
    uint sg_t   = sg & 1u;                // 0..1 (2-way K-tile split)
    uint r_half = sg_m * 8u;

    // 10,560 B total SLM (strictly <= 16 KiB Xe2 bucket -> max occupancy; dedicated `sq_u16` removes prologue barrier #2!)
    __local float  s_merge[4 * 8 * 64];   // 8,192 B (epilogue: sg_t=1 O merge)
    __local ushort sq_u16[16 * 64];       // 2,048 B (prologue: Q staging, disjoint from s_merge!)
    __local float  s_m[2 * 2 * 8];        //   128 B
    __local float  s_l[2 * 2 * 8];        //   128 B
    __local float  s_qsc[16];             //    64 B

    // 1. Symmetric per-row INT8 quantization of Q[0..m_blk-1, 0..127] (8 SGs x 2 rows each -> 1 barrier).
    {
        uint ra = sg * 2u;
        uint rb = ra + 1u;
        __attribute__((opencl_unroll_hint(1)))
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint rl = (pass == 0u) ? ra : rb;
            ushort pq0 = 0u, pq1 = 0u, pq2 = 0u, pq3 = 0u;
            float qsc = 0.0f;
            if (rl < m_blk) {
                __global const float *qp = q_rot + (ulong)(r0 + rl) * 4096ul + (ulong)(qh * 128u);
                float v0 = qp[  0u + lane * 2u], v1 = qp[  1u + lane * 2u];
                float v2 = qp[ 32u + lane * 2u], v3 = qp[ 33u + lane * 2u];
                float v4 = qp[ 64u + lane * 2u], v5 = qp[ 65u + lane * 2u];
                float v6 = qp[ 96u + lane * 2u], v7 = qp[ 97u + lane * 2u];
                float am = fmax(fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3))),
                                fmax(fmax(fabs(v4), fabs(v5)), fmax(fabs(v6), fabs(v7))));
                am = sub_group_reduce_max(am);
                float qinv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                qsc        = (am > 0.0f) ? ((am * (1.0f / 127.0f)) * attn_scale_log2e) : 0.0f;
                int a0 = clamp((int)rint(v0 * qinv), -127, 127);
                int a1 = clamp((int)rint(v1 * qinv), -127, 127);
                int a2 = clamp((int)rint(v2 * qinv), -127, 127);
                int a3 = clamp((int)rint(v3 * qinv), -127, 127);
                int a4 = clamp((int)rint(v4 * qinv), -127, 127);
                int a5 = clamp((int)rint(v5 * qinv), -127, 127);
                int a6 = clamp((int)rint(v6 * qinv), -127, 127);
                int a7 = clamp((int)rint(v7 * qinv), -127, 127);
                pq0 = (ushort)(((uint)a0 & 0xFFu) | (((uint)a1 & 0xFFu) << 8));
                pq1 = (ushort)(((uint)a2 & 0xFFu) | (((uint)a3 & 0xFFu) << 8));
                pq2 = (ushort)(((uint)a4 & 0xFFu) | (((uint)a5 & 0xFFu) << 8));
                pq3 = (ushort)(((uint)a6 & 0xFFu) | (((uint)a7 & 0xFFu) << 8));
            }
            if (lane == 0u) s_qsc[rl] = qsc;
            sq_u16[rl * 64u +  0u + lane] = pq0;
            sq_u16[rl * 64u + 16u + lane] = pq1;
            sq_u16[rl * 64u + 32u + lane] = pq2;
            sq_u16[rl * 64u + 48u + lane] = pq3;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    #define LD_Q(OFF) as_short8((ushort8)( \
        sq_u16[(r_half + 0u) * 64u + (OFF) + lane], sq_u16[(r_half + 1u) * 64u + (OFF) + lane], \
        sq_u16[(r_half + 2u) * 64u + (OFF) + lane], sq_u16[(r_half + 3u) * 64u + (OFF) + lane], \
        sq_u16[(r_half + 4u) * 64u + (OFF) + lane], sq_u16[(r_half + 5u) * 64u + (OFF) + lane], \
        sq_u16[(r_half + 6u) * 64u + (OFF) + lane], sq_u16[(r_half + 7u) * 64u + (OFF) + lane]))
    short8 q0 = LD_Q(0u), q1 = LD_Q(16u), q2 = LD_Q(32u), q3 = LD_Q(48u);
    #undef LD_Q

    float qsc0 = s_qsc[r_half + 0u], qsc1 = s_qsc[r_half + 1u], qsc2 = s_qsc[r_half + 2u], qsc3 = s_qsc[r_half + 3u];
    float qsc4 = s_qsc[r_half + 4u], qsc5 = s_qsc[r_half + 5u], qsc6 = s_qsc[r_half + 6u], qsc7 = s_qsc[r_half + 7u];

    // Only 4 float8 O accumulators (32 GRFs) per SG -> easily fits 128-GRF with 0 spill!
    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float m0 = -1.0e30f, m1 = -1.0e30f, m2 = -1.0e30f, m3 = -1.0e30f;
    float m4 = -1.0e30f, m5 = -1.0e30f, m6 = -1.0e30f, m7 = -1.0e30f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;

    uint last_qpos    = base_pos + r0 + m_blk - 1u;
    uint max_end_t    = last_qpos + 1u;
    uint n_tiles      = (max_end_t + 31u) >> 5;
    uint tiles_per_sp = (n_tiles + n_splits - 1u) / n_splits;
    uint sp_start     = (n_splits > 1u) ? (sp * tiles_per_sp) : 0u;
    uint sp_end       = (n_splits > 1u) ? min(sp_start + tiles_per_sp, n_tiles) : n_tiles;
    uint sp_cnt       = (sp_end > sp_start) ? (sp_end - sp_start) : 0u;
    uint sg_per       = (sp_cnt + 1u) >> 1;
    uint ti_beg       = sp_start + sg_t * sg_per;
    uint ti_end_sg    = min(ti_beg + sg_per, sp_end);

    int h_rows  = (int)max_end_t;
    int kx_base = (int)(kvh * 32u);
    int vx_base = (int)(256u + kvh * 128u + sg_d * 64u);

    // 2. ZERO-BARRIER, ZERO-SLM 32-TOKEN TILE LOOP!
    __attribute__((opencl_unroll_hint(1)))
    for (uint ti = ti_beg; ti < ti_end_sg; ++ti) {
        uint t0 = ti * 32u;
        int ty0 = (int)t0;
        int ty1 = (int)(t0 + 16u);

        int8 si0 = (int8)(0);
        int8 si1 = (int8)(0);
        {
            uint kb0[8], kb1[8];
            #define QK_2D(QREG, DK_OFF) do { \
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)kv_data, 512, h_rows, 512, (int2)(kx_base + (DK_OFF), ty0), kb0); \
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)kv_data, 512, h_rows, 512, (int2)(kx_base + (DK_OFF), ty1), kb1); \
                si0 = intel_sub_group_i8_i8_matrix_mad_k32((QREG), as_int8(vload8(0, kb0)), si0); \
                si1 = intel_sub_group_i8_i8_matrix_mad_k32((QREG), as_int8(vload8(0, kb1)), si1); \
            } while (0)
            QK_2D(q0,  0);
            QK_2D(q1,  8);
            QK_2D(q2, 16);
            QK_2D(q3, 24);
            #undef QK_2D
        }

        uint k0_idx = t0 + lane;
        uint k1_idx = t0 + 16u + lane;
        float ksc0  = (k0_idx < max_end_t) ? kv_scales[(ulong)k0_idx * 4ul + (ulong)kvh] : 0.0f;
        float ksc1  = (k1_idx < max_end_t) ? kv_scales[(ulong)k1_idx * 4ul + (ulong)kvh] : 0.0f;
        float vsc0  = (k0_idx < max_end_t) ? kv_scales[(ulong)k0_idx * 4ul + 2ul + (ulong)kvh] : 0.0f;
        float vsc1  = (k1_idx < max_end_t) ? kv_scales[(ulong)k1_idx * 4ul + 2ul + (ulong)kvh] : 0.0f;

        float vsc_max = fmax(sub_group_reduce_max(vsc0), sub_group_reduce_max(vsc1));
        float inv_vsc = (vsc_max > 0.0f) ? (1.0f / vsc_max) : 0.0f;
        float vr0     = vsc0 * inv_vsc;
        float vr1     = vsc1 * inv_vsc;

        uint vm0 = 0u, vm1 = 0u;
        if (t0 + 31u < base_pos) {
            uint row_mask = (r_half < m_blk) ? ((m_blk - r_half >= 8u) ? 0xFFu : ((1u << (m_blk - r_half)) - 1u)) : 0u;
            vm0 = row_mask;
            vm1 = row_mask;
        } else {
            __attribute__((opencl_unroll_hint(1)))
            for (uint ri = 0u; ri < 8u; ++ri) {
                uint rl = r_half + ri;
                if (rl < m_blk) {
                    bool b0, b1;
                    if (is_tree != 0u) {
                        uint av = tree_anc[rl];
                        b0 = (k0_idx < max_end_t) && ((k0_idx < base_pos) || (((av >> (k0_idx - base_pos)) & 1u) != 0u));
                        b1 = (k1_idx < max_end_t) && ((k1_idx < base_pos) || (((av >> (k1_idx - base_pos)) & 1u) != 0u));
                    } else {
                        uint qp = base_pos + r0 + rl;
                        b0 = (k0_idx <= qp);
                        b1 = (k1_idx <= qp);
                    }
                    if (b0) vm0 |= (1u << ri);
                    if (b1) vm1 |= (1u << ri);
                }
            }
        }
        ushort pa0_arr[8], pa1_arr[8];

        #define SOFTMAX_R(RI, SC, QSCV, MV, LV) do { \
            bool _v0 = ((vm0 >> (RI)) & 1u) != 0u; \
            bool _v1 = ((vm1 >> (RI)) & 1u) != 0u; \
            float _x0 = _v0 ? ((float)si0.SC * ((QSCV) * ksc0)) : -1.0e30f; \
            float _x1 = _v1 ? ((float)si1.SC * ((QSCV) * ksc1)) : -1.0e30f; \
            float _rmax = fmax(sub_group_reduce_max(_x0), sub_group_reduce_max(_x1)); \
            if (_rmax > -1.0e20f) { \
                float _mnew  = fmax((MV), _rmax); \
                float _alpha = ((LV) > 0.0f) ? native_exp2((MV) - _mnew) : 0.0f; \
                float _p0    = _v0 ? native_exp2(_x0 - _mnew) : 0.0f; \
                float _p1    = _v1 ? native_exp2(_x1 - _mnew) : 0.0f; \
                (LV) = (LV) * _alpha + sub_group_reduce_add(_p0) + sub_group_reduce_add(_p1); \
                (MV) = _mnew; \
                o0.SC *= _alpha; o1.SC *= _alpha; o2.SC *= _alpha; o3.SC *= _alpha; \
                pa0_arr[(RI)] = as_ushort((half)(_p0 * vr0)); \
                pa1_arr[(RI)] = as_ushort((half)(_p1 * vr1)); \
            } else { \
                pa0_arr[(RI)] = 0u; \
                pa1_arr[(RI)] = 0u; \
            } \
        } while (0)

        SOFTMAX_R(0u, s0, qsc0, m0, l0); SOFTMAX_R(1u, s1, qsc1, m1, l1);
        SOFTMAX_R(2u, s2, qsc2, m2, l2); SOFTMAX_R(3u, s3, qsc3, m3, l3);
        SOFTMAX_R(4u, s4, qsc4, m4, l4); SOFTMAX_R(5u, s5, qsc5, m5, l5);
        SOFTMAX_R(6u, s6, qsc6, m6, l6); SOFTMAX_R(7u, s7, qsc7, m7, l7);
        #undef SOFTMAX_R

        short8 pa0 = as_short8((ushort8)(
            pa0_arr[0], pa0_arr[1], pa0_arr[2], pa0_arr[3],
            pa0_arr[4], pa0_arr[5], pa0_arr[6], pa0_arr[7]));
        short8 pa1 = as_short8((ushort8)(
            pa1_arr[0], pa1_arr[1], pa1_arr[2], pa1_arr[3],
            pa1_arr[4], pa1_arr[5], pa1_arr[6], pa1_arr[7]));

        float8 vsc_v = (float8)(vsc_max);
        // 2x-MLP ping-pong on 2D-Block-Read V loads to hide L2/DRAM latency behind FP16 DPAS!
        {
            uint vrA[8], vrB[8];
            intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void *)kv_data, 512, h_rows, 512, (int2)(vx_base +  0, ty0), vrA);
            intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void *)kv_data, 512, h_rows, 512, (int2)(vx_base + 16, ty0), vrB);
            #define PV_RUN(OREG, VBUF) do { \
                int2 _a0 = i8x4_to_f16_int2((VBUF)[0]); int2 _a1 = i8x4_to_f16_int2((VBUF)[1]); \
                int2 _a2 = i8x4_to_f16_int2((VBUF)[2]); int2 _a3 = i8x4_to_f16_int2((VBUF)[3]); \
                int8 _vb0 = (int8)(_a0.s0, _a0.s1, _a1.s0, _a1.s1, _a2.s0, _a2.s1, _a3.s0, _a3.s1); \
                float8 _pv = intel_sub_group_f16_f16_matrix_mad_k16(pa0, _vb0, (float8)(0.0f)); \
                int2 _b0 = i8x4_to_f16_int2((VBUF)[4]); int2 _b1 = i8x4_to_f16_int2((VBUF)[5]); \
                int2 _b2 = i8x4_to_f16_int2((VBUF)[6]); int2 _b3 = i8x4_to_f16_int2((VBUF)[7]); \
                int8 _vb1 = (int8)(_b0.s0, _b0.s1, _b1.s0, _b1.s1, _b2.s0, _b2.s1, _b3.s0, _b3.s1); \
                _pv = intel_sub_group_f16_f16_matrix_mad_k16(pa1, _vb1, _pv); \
                (OREG) = fma(vsc_v, _pv, (OREG)); \
            } while (0)
            PV_RUN(o0, vrA);
            intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void *)kv_data, 512, h_rows, 512, (int2)(vx_base + 32, ty0), vrA);
            PV_RUN(o1, vrB);
            intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void *)kv_data, 512, h_rows, 512, (int2)(vx_base + 48, ty0), vrB);
            PV_RUN(o2, vrA);
            PV_RUN(o3, vrB);
            #undef PV_RUN
        }
    }

    // 3. ONE single final merge barrier across `sg_t = 0, 1`!
    if (sg_d == 0u && lane == 0u) {
        uint mb = (sg_m * 2u + sg_t) * 8u;
        s_m[mb + 0u] = m0; s_m[mb + 1u] = m1; s_m[mb + 2u] = m2; s_m[mb + 3u] = m3;
        s_m[mb + 4u] = m4; s_m[mb + 5u] = m5; s_m[mb + 6u] = m6; s_m[mb + 7u] = m7;
        s_l[mb + 0u] = l0; s_l[mb + 1u] = l1; s_l[mb + 2u] = l2; s_l[mb + 3u] = l3;
        s_l[mb + 4u] = l4; s_l[mb + 5u] = l5; s_l[mb + 6u] = l6; s_l[mb + 7u] = l7;
    }
    if (sg_t == 1u) {
        __local float *sm = s_merge + (sg_m * 2u + sg_d) * 512u;
        #define ST_ROW(R, SC) do { \
            sm[(R) * 64u +  0u + lane] = o0.SC; \
            sm[(R) * 64u + 16u + lane] = o1.SC; \
            sm[(R) * 64u + 32u + lane] = o2.SC; \
            sm[(R) * 64u + 48u + lane] = o3.SC; \
        } while (0)
        ST_ROW(0u, s0); ST_ROW(1u, s1); ST_ROW(2u, s2); ST_ROW(3u, s3);
        ST_ROW(4u, s4); ST_ROW(5u, s5); ST_ROW(6u, s6); ST_ROW(7u, s7);
        #undef ST_ROW
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg_t == 0u) {
        __local const float *sm = s_merge + (sg_m * 2u + sg_d) * 512u;
        uint mb0 = sg_m * 16u;
        ulong ms_base = (ulong)n_splits * (ulong)B * 32ul * 128ul;
        #define PICK_R(V, R) ( \
            ((R) == 0u) ? (V).s0 : ((R) == 1u) ? (V).s1 : ((R) == 2u) ? (V).s2 : ((R) == 3u) ? (V).s3 : \
            ((R) == 4u) ? (V).s4 : ((R) == 5u) ? (V).s5 : ((R) == 6u) ? (V).s6 : (V).s7)

        __attribute__((opencl_unroll_hint(1)))
        for (uint r = 0u; r < 8u; ++r) {
            uint rl = r_half + r;
            if (rl >= m_blk) continue;
            uint row = r0 + rl;
            float ma = s_m[mb0 + 0u + r], la = s_l[mb0 + 0u + r];
            float mb = s_m[mb0 + 8u + r], lb = s_l[mb0 + 8u + r];
            float mx = -1.0e30f;
            if (la > 0.0f) mx = fmax(mx, ma);
            if (lb > 0.0f) mx = fmax(mx, mb);
            float wa = (la > 0.0f) ? native_exp2(ma - mx) : 0.0f;
            float wb = (lb > 0.0f) ? native_exp2(mb - mx) : 0.0f;
            float lt = la * wa + lb * wb;
            float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;

            float ov0 = PICK_R(o0, r) * wa + sm[r * 64u +  0u + lane] * wb;
            float ov1 = PICK_R(o1, r) * wa + sm[r * 64u + 16u + lane] * wb;
            float ov2 = PICK_R(o2, r) * wa + sm[r * 64u + 32u + lane] * wb;
            float ov3 = PICK_R(o3, r) * wa + sm[r * 64u + 48u + lane] * wb;

            uint d_base = sg_d * 64u + lane;
            if (n_splits > 1u) {
                ulong idx = ((ulong)sp * (ulong)B + (ulong)row) * 32ul + (ulong)qh;
                attn_out[idx * 128ul + (ulong)(d_base +  0u)] = ov0;
                attn_out[idx * 128ul + (ulong)(d_base + 16u)] = ov1;
                attn_out[idx * 128ul + (ulong)(d_base + 32u)] = ov2;
                attn_out[idx * 128ul + (ulong)(d_base + 48u)] = ov3;
                if (sg_d == 0u && lane == 0u) {
                    attn_out[ms_base + idx * 2ul + 0ul] = mx;
                    attn_out[ms_base + idx * 2ul + 1ul] = lt;
                }
            } else {
                ulong gb = (ulong)row * 8704ul + 4608ul + (ulong)(qh * 128u + d_base);
                ulong ob = (ulong)row * 4096ul + (ulong)(qh * 128u + d_base);
                __attribute__((opencl_unroll_hint(1)))
                for (uint dk = 0u; dk < 4u; ++dk) {
                    uint doff = dk * 16u;
                    float ov = (dk == 0u) ? ov0 : (dk == 1u) ? ov1 : (dk == 2u) ? ov2 : ov3;
                    float y  = (ov * inv_l) / (1.0f + native_exp(-qkvg_in[gb + (ulong)doff]));
                    if (out_is_f16 != 0u) {
                        attn_out_f16[ob + (ulong)doff] = as_ushort((half)y);
                    } else {
                        attn_out[ob + (ulong)doff] = y;
                    }
                }
            }
        }
        #undef PICK_R
    }
}
