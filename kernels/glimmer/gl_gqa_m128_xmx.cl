/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Q_TILE=128, K_TILE=32 Pipelined Native BF16 XMX DPAS
 * Causal GQA FlashAttention-2 + Split-K + Fused Output Gate + FP16/FP32 Output (`Q=32, KV=2, D=128`).
 *
 * Compact L1-I (<32 KiB ok vs 38.9 KiB OVER):
 *   - Contiguous-K SLM layouts `smem_k[32 * 65]` and `smem_v[2][128 * 17]` replace 256 scalar SLM loads
 *     with 32 coalesced vector `vload8` (`load.slm.d32x8t`) instructions (zero bank conflicts, coprime strides)!
 *   - Single-copy software-pipelined `LOAD_KV_TILE` loop keeps full 2-barrier overlap with PV XMX DPAS.
 *
 * Launch grid: groups_x = 32, groups_y = ceil(B / 128), groups_z = n_splits, local = (256, 1, 1).
 * Descriptor: unchanged ABI.
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_gqa_m128_xmx(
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

    uint qh        = get_group_id(0);         // 0..31
    uint q_wg_base = get_group_id(1) * 128u;  // 0, 128, ...
    uint sp        = get_group_id(2);         // 0..n_splits-1
    uint sg        = get_sub_group_id();      // 0..15
    uint lane      = get_sub_group_local_id();// 0..15
    if (q_wg_base >= B) {
        return;
    }

    uint kvh        = qh >> 4;                // 0..1
    uint m_blk      = min(128u, B - q_wg_base);
    uint q_row_base = q_wg_base + sg * 8u;
    uint mask       = (swa_window << 1) - 1u;

    uint first_qpos   = base_pos + q_wg_base;
    uint last_qpos    = base_pos + q_wg_base + m_blk - 1u;
    uint min_start_t  = (is_swa != 0u && first_qpos >= swa_window) ? (first_qpos - swa_window + 1u) : 0u;
    uint max_end_t    = last_qpos + 1u;
    uint n_tiles      = (max_end_t > min_start_t) ? ((max_end_t - min_start_t + 31u) >> 5) : 0u;
    uint tiles_per_sp = (n_tiles + n_splits - 1u) / n_splits;
    uint ti_start     = (n_splits > 1u) ? (sp * tiles_per_sp) : 0u;
    uint ti_end       = (n_splits > 1u) ? min(ti_start + tiles_per_sp, n_tiles) : n_tiles;

    // 25,728 B SLM (<= 32 KiB, bank-conflict-free coprime strides 65 & 17 -> 1 vload8 per DPAS B-tile!)
    __local uint smem_k[32 * 65];
    __local uint smem_v[2][128 * 17];

    ulong q_head_off = (ulong)(qh * 128u + lane);
    short8 q0, q1, q2, q3, q4, q5, q6, q7;
    {
        ushort qr[8][8];
        for (uint r = 0u; r < 8u; ++r) {
            uint row = q_row_base + r;
            if (row < B) {
                ulong base = (ulong)row * 4096ul + q_head_off;
                qr[0][r] = f32_to_bf16(q_rot[base +   0ul]);
                qr[1][r] = f32_to_bf16(q_rot[base +  16ul]);
                qr[2][r] = f32_to_bf16(q_rot[base +  32ul]);
                qr[3][r] = f32_to_bf16(q_rot[base +  48ul]);
                qr[4][r] = f32_to_bf16(q_rot[base +  64ul]);
                qr[5][r] = f32_to_bf16(q_rot[base +  80ul]);
                qr[6][r] = f32_to_bf16(q_rot[base +  96ul]);
                qr[7][r] = f32_to_bf16(q_rot[base + 112ul]);
            } else {
                for (uint dk = 0u; dk < 8u; ++dk) qr[dk][r] = 0u;
            }
        }
        #define MK_S8(IDX) as_short8((ushort8)( \
            qr[IDX][0], qr[IDX][1], qr[IDX][2], qr[IDX][3], \
            qr[IDX][4], qr[IDX][5], qr[IDX][6], qr[IDX][7]))
        q0 = MK_S8(0); q1 = MK_S8(1); q2 = MK_S8(2); q3 = MK_S8(3);
        q4 = MK_S8(4); q5 = MK_S8(5); q6 = MK_S8(6); q7 = MK_S8(7);
        #undef MK_S8
    }

    float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
    float8 o4 = (float8)(0.0f), o5 = (float8)(0.0f), o6 = (float8)(0.0f), o7 = (float8)(0.0f);

    float m0 = -1.0e30f, m1 = -1.0e30f, m2 = -1.0e30f, m3 = -1.0e30f;
    float m4 = -1.0e30f, m5 = -1.0e30f, m6 = -1.0e30f, m7 = -1.0e30f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;

    ulong k_head_off = (ulong)(kvh * 128u);
    ulong v_head_off = 256ul + (ulong)(kvh * 128u);
    uint kr0_loc = sg * 2u;
    uint kr1_loc = kr0_loc + 1u;
    uint d0_l    = lane * 2u;

    short8 pa0 = (short8)(0);
    short8 pa1 = (short8)(0);

    if (ti_start < ti_end) {
        __attribute__((opencl_unroll_hint(1)))
        for (uint step = ti_start; step <= ti_end; ++step) {
            uint buf      = (step - ti_start) & 1u;
            uint prev_buf = buf ^ 1u;

            if (step < ti_end) {
                uint t_base = min_start_t + step * 32u;
                uint gk0 = t_base + kr0_loc;
                uint gk1 = t_base + kr1_loc;
                uint cp0 = (is_swa != 0u) ? (gk0 & mask) : gk0;
                uint cp1 = (is_swa != 0u) ? (gk1 & mask) : gk1;
                uint4 k0 = (gk0 < max_end_t) ? intel_sub_group_block_read4((__global const uint *)(kv_layer + (ulong)cp0 * 512ul + k_head_off)) : (uint4)(0u);
                uint4 k1 = (gk1 < max_end_t) ? intel_sub_group_block_read4((__global const uint *)(kv_layer + (ulong)cp1 * 512ul + k_head_off)) : (uint4)(0u);
                __local uint *sk0 = smem_k + kr0_loc * 65u;
                __local uint *sk1 = smem_k + kr1_loc * 65u;
                sk0[ 0u + lane] = k0.s0; sk0[16u + lane] = k0.s1; sk0[32u + lane] = k0.s2; sk0[48u + lane] = k0.s3;
                sk1[ 0u + lane] = k1.s0; sk1[16u + lane] = k1.s1; sk1[32u + lane] = k1.s2; sk1[48u + lane] = k1.s3;
                uint4 v0 = (gk0 < max_end_t) ? intel_sub_group_block_read4((__global const uint *)(kv_layer + (ulong)cp0 * 512ul + v_head_off)) : (uint4)(0u);
                uint4 v1 = (gk1 < max_end_t) ? intel_sub_group_block_read4((__global const uint *)(kv_layer + (ulong)cp1 * 512ul + v_head_off)) : (uint4)(0u);
                __local uint *sv = smem_v[buf] + sg;
                sv[(  0u + d0_l     ) * 17u] = (v0.s0 & 0xFFFFu) | ((v1.s0 & 0xFFFFu) << 16);
                sv[(  0u + d0_l + 1u) * 17u] = (v0.s0 >> 16)     | (v1.s0 & 0xFFFF0000u);
                sv[( 32u + d0_l     ) * 17u] = (v0.s1 & 0xFFFFu) | ((v1.s1 & 0xFFFFu) << 16);
                sv[( 32u + d0_l + 1u) * 17u] = (v0.s1 >> 16)     | (v1.s1 & 0xFFFF0000u);
                sv[( 64u + d0_l     ) * 17u] = (v0.s2 & 0xFFFFu) | ((v1.s2 & 0xFFFFu) << 16);
                sv[( 64u + d0_l + 1u) * 17u] = (v0.s2 >> 16)     | (v1.s2 & 0xFFFF0000u);
                sv[( 96u + d0_l     ) * 17u] = (v0.s3 & 0xFFFFu) | ((v1.s3 & 0xFFFFu) << 16);
                sv[( 96u + d0_l + 1u) * 17u] = (v0.s3 >> 16)     | (v1.s3 & 0xFFFF0000u);
            }

            if (step > ti_start) {
                __local const uint *sv_cur = smem_v[prev_buf];
                #define PV_STEP(OREG, COL_BASE) do { \
                    __local const uint *_vp = sv_cur + ((COL_BASE) + lane) * 17u; \
                    int8 _v0 = as_int8(vload8(0, _vp)); \
                    int8 _v1 = as_int8(vload8(1, _vp)); \
                    (OREG) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa0, _v0, (OREG)); \
                    (OREG) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa1, _v1, (OREG)); \
                } while (0)

                PV_STEP(o0,   0u);
                PV_STEP(o1,  16u);
                PV_STEP(o2,  32u);
                PV_STEP(o3,  48u);
                PV_STEP(o4,  64u);
                PV_STEP(o5,  80u);
                PV_STEP(o6,  96u);
                PV_STEP(o7, 112u);
                #undef PV_STEP
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            if (step < ti_end) {
                uint k_tile = min_start_t + step * 32u;

                float8 s0 = (float8)(0.0f);
                float8 s1 = (float8)(0.0f);
                __local const uint *k_lo = smem_k + lane * 65u;
                __local const uint *k_hi = smem_k + (16u + lane) * 65u;
                #define QK_STEP(QREG, IDX) do { \
                    int8 _b0 = as_int8(vload8((IDX), k_lo)); \
                    int8 _b1 = as_int8(vload8((IDX), k_hi)); \
                    s0 = intel_sub_group_bf16_bf16_matrix_mad_k16((QREG), _b0, s0); \
                    s1 = intel_sub_group_bf16_bf16_matrix_mad_k16((QREG), _b1, s1); \
                } while (0)

                QK_STEP(q0, 0); QK_STEP(q1, 1); QK_STEP(q2, 2); QK_STEP(q3, 3);
                QK_STEP(q4, 4); QK_STEP(q5, 5); QK_STEP(q6, 6); QK_STEP(q7, 7);
                #undef QK_STEP

                s0 *= attn_scale_log2e;
                s1 *= attn_scale_log2e;

                uint k0_idx = k_tile + lane;
                uint k1_idx = k_tile + 16u + lane;
                ushort pa0_arr[8], pa1_arr[8];

                #define SOFTMAX_ROW(R_IDX, SCOMP, MVAR, LVAR) do { \
                    uint _row = q_row_base + (R_IDX); \
                    uint _qpos = base_pos + _row; \
                    uint _rstart = (is_swa != 0u && _qpos >= swa_window) ? (_qpos - swa_window + 1u) : 0u; \
                    bool _v0 = (_row < B) && (k0_idx >= _rstart) && (k0_idx <= _qpos); \
                    bool _v1 = (_row < B) && (k1_idx >= _rstart) && (k1_idx <= _qpos); \
                    float _x0 = _v0 ? s0.SCOMP : -1.0e30f; \
                    float _x1 = _v1 ? s1.SCOMP : -1.0e30f; \
                    float _rmax = fmax(sub_group_reduce_max(_x0), sub_group_reduce_max(_x1)); \
                    if (_rmax > -1.0e20f) { \
                        float _mnew = fmax((MVAR), _rmax); \
                        float _alpha = ((LVAR) > 0.0f) ? native_exp2((MVAR) - _mnew) : 0.0f; \
                        float _p0 = _v0 ? native_exp2(_x0 - _mnew) : 0.0f; \
                        float _p1 = _v1 ? native_exp2(_x1 - _mnew) : 0.0f; \
                        (LVAR) = (LVAR) * _alpha + sub_group_reduce_add(_p0) + sub_group_reduce_add(_p1); \
                        (MVAR) = _mnew; \
                        o0.SCOMP *= _alpha; o1.SCOMP *= _alpha; o2.SCOMP *= _alpha; o3.SCOMP *= _alpha; \
                        o4.SCOMP *= _alpha; o5.SCOMP *= _alpha; o6.SCOMP *= _alpha; o7.SCOMP *= _alpha; \
                        pa0_arr[(R_IDX)] = f32_to_bf16(_p0); \
                        pa1_arr[(R_IDX)] = f32_to_bf16(_p1); \
                    } else { \
                        pa0_arr[(R_IDX)] = 0u; \
                        pa1_arr[(R_IDX)] = 0u; \
                    } \
                } while (0)

                SOFTMAX_ROW(0u, s0, m0, l0); SOFTMAX_ROW(1u, s1, m1, l1);
                SOFTMAX_ROW(2u, s2, m2, l2); SOFTMAX_ROW(3u, s3, m3, l3);
                SOFTMAX_ROW(4u, s4, m4, l4); SOFTMAX_ROW(5u, s5, m5, l5);
                SOFTMAX_ROW(6u, s6, m6, l6); SOFTMAX_ROW(7u, s7, m7, l7);
                #undef SOFTMAX_ROW

                pa0 = as_short8((ushort8)(
                    pa0_arr[0], pa0_arr[1], pa0_arr[2], pa0_arr[3],
                    pa0_arr[4], pa0_arr[5], pa0_arr[6], pa0_arr[7]));
                pa1 = as_short8((ushort8)(
                    pa1_arr[0], pa1_arr[1], pa1_arr[2], pa1_arr[3],
                    pa1_arr[4], pa1_arr[5], pa1_arr[6], pa1_arr[7]));

                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
    }

    __local float *s_row = (__local float *)smem_v[0] + sg * 128u;
    #define PICK_R(V, R) ( \
        ((R) == 0u) ? (V).s0 : ((R) == 1u) ? (V).s1 : ((R) == 2u) ? (V).s2 : ((R) == 3u) ? (V).s3 : \
        ((R) == 4u) ? (V).s4 : ((R) == 5u) ? (V).s5 : ((R) == 6u) ? (V).s6 : (V).s7)

    if (n_splits > 1u) {
        ulong ms_base = (ulong)n_splits * (ulong)B * 32ul * 128ul;
        __attribute__((opencl_unroll_hint(1)))
        for (uint r = 0u; r < 8u; ++r) {
            uint _row = q_row_base + r;
            if (_row >= B) continue;
            float _m = (r == 0u) ? m0 : (r == 1u) ? m1 : (r == 2u) ? m2 : (r == 3u) ? m3
                     : (r == 4u) ? m4 : (r == 5u) ? m5 : (r == 6u) ? m6 : m7;
            float _l = (r == 0u) ? l0 : (r == 1u) ? l1 : (r == 2u) ? l2 : (r == 3u) ? l3
                     : (r == 4u) ? l4 : (r == 5u) ? l5 : (r == 6u) ? l6 : l7;
            s_row[  0u + lane] = PICK_R(o0, r); s_row[ 16u + lane] = PICK_R(o1, r);
            s_row[ 32u + lane] = PICK_R(o2, r); s_row[ 48u + lane] = PICK_R(o3, r);
            s_row[ 64u + lane] = PICK_R(o4, r); s_row[ 80u + lane] = PICK_R(o5, r);
            s_row[ 96u + lane] = PICK_R(o6, r); s_row[112u + lane] = PICK_R(o7, r);
            ulong idx = ((ulong)sp * (ulong)B + (ulong)_row) * 32ul + (ulong)qh;
            __attribute__((opencl_unroll_hint(1)))
            for (uint dk = 0u; dk < 8u; ++dk) {
                uint d_off = dk * 16u;
                attn_out[idx * 128ul + (ulong)(d_off + lane)] = s_row[d_off + lane];
            }
            if (lane == 0u) {
                attn_out[ms_base + idx * 2ul + 0ul] = _m;
                attn_out[ms_base + idx * 2ul + 1ul] = _l;
            }
        }
        return;
    }

    ulong g_head_off = 4608ul + (ulong)(qh * 128u + lane);
    ulong o_head_off = (ulong)(qh * 128u + lane);
    __attribute__((opencl_unroll_hint(1)))
    for (uint r = 0u; r < 8u; ++r) {
        uint _row = q_row_base + r;
        if (_row >= B) continue;
        float _l = (r == 0u) ? l0 : (r == 1u) ? l1 : (r == 2u) ? l2 : (r == 3u) ? l3
                 : (r == 4u) ? l4 : (r == 5u) ? l5 : (r == 6u) ? l6 : l7;
        float _inv = (_l > 0.0f) ? (1.0f / _l) : 0.0f;
        s_row[  0u + lane] = PICK_R(o0, r) * _inv; s_row[ 16u + lane] = PICK_R(o1, r) * _inv;
        s_row[ 32u + lane] = PICK_R(o2, r) * _inv; s_row[ 48u + lane] = PICK_R(o3, r) * _inv;
        s_row[ 64u + lane] = PICK_R(o4, r) * _inv; s_row[ 80u + lane] = PICK_R(o5, r) * _inv;
        s_row[ 96u + lane] = PICK_R(o6, r) * _inv; s_row[112u + lane] = PICK_R(o7, r) * _inv;
        ulong _gb = (ulong)_row * 8704ul + g_head_off;
        ulong _ob = (ulong)_row * 4096ul + o_head_off;
        __attribute__((opencl_unroll_hint(1)))
        for (uint dk = 0u; dk < 8u; ++dk) {
            uint d_off = dk * 16u;
            float _ov = s_row[d_off + lane];
            float _g  = qkvg_in[_gb + (ulong)d_off];
            float _y  = _ov / (1.0f + native_exp(-_g));
            if (out_is_f16 != 0u) {
                attn_out_f16[_ob + (ulong)d_off] = as_ushort((half)_y);
            } else {
                attn_out[_ob + (ulong)d_off] = _y;
            }
        }
    }
    #undef PICK_R
}
