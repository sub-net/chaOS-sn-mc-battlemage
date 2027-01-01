/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Q_TILE=128, K_TILE=32 Pipelined Native INT8 QK + BF16 PV XMX DPAS
 * Causal GQA FlashAttention-2 + Split-K on Q8_0 Global-NoPE KV Cache (`Q=32, KV=2, D=128`).
 *
 * Compact L1-I (<32 KiB ok vs 44.8 KiB OVER):
 *   - Native Xe2 INT8 XMX DPAS (`i8_i8_matrix_mad_k32`) on raw Q8_0 K bytes (ZERO K dequant, 8 vs 16 QK DPAS)
 *   - Contiguous-K SLM layouts `smem_k[32 * 33]` and `smem_v[2][128 * 17]` replace 192 scalar SLM loads
 *     with 24 coalesced `vload8` instructions (`21,760 B` SLM <= 32 KiB, zero bank conflicts!)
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

static inline uint2 i8x4_to_bf16_u32x2(uint packed, float sc) {
    char4 c = as_char4(packed);
    ushort b0 = f32_to_bf16((float)c.s0 * sc);
    ushort b1 = f32_to_bf16((float)c.s1 * sc);
    ushort b2 = f32_to_bf16((float)c.s2 * sc);
    ushort b3 = f32_to_bf16((float)c.s3 * sc);
    return (uint2)((uint)b0 | ((uint)b1 << 16), (uint)b2 | ((uint)b3 << 16));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_gqa_m128_xmx_q8(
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
    __global const float *kv_scales = (__global const float *)(kv_data + (ulong)max_seq_len * 512ul);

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

    uint last_qpos    = base_pos + q_wg_base + m_blk - 1u;
    uint max_end_t    = last_qpos + 1u;
    uint n_tiles      = (max_end_t + 31u) >> 5;
    uint tiles_per_sp = (n_tiles + n_splits - 1u) / n_splits;
    uint ti_start     = (n_splits > 1u) ? (sp * tiles_per_sp) : 0u;
    uint ti_end       = (n_splits > 1u) ? min(ti_start + tiles_per_sp, n_tiles) : n_tiles;

    // 21,760 B SLM (<= 32 KiB, coprime strides 33 & 17 -> 1 vload8 per DPAS B-tile!)
    __local uint  smem_k[32 * 33];
    __local float smem_ksc[32];
    __local uint  smem_v[2][128 * 17];

    // Symmetric per-row INT8 quantization of Q[q_row_base + 0..7, 0..127] staged via dead `smem_v` (16,384/17,408 B)
    // and `smem_k` (512/4,224 B) -> 0 scratch, compact ISA!
    __local ushort *sq_base = ((__local ushort *)&smem_v[0][0]) + sg * 512u;
    __local float  *sq_sc   = ((__local float  *)smem_k) + sg * 8u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint r = 0u; r < 8u; ++r) {
        uint row = q_row_base + r;
        ushort pq0 = 0u, pq1 = 0u, pq2 = 0u, pq3 = 0u;
        float qsc = 0.0f;
        if (row < B) {
            __global const float *qp = q_rot + (ulong)row * 4096ul + (ulong)(qh * 128u);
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
        if (lane == 0u) sq_sc[r] = qsc;
        __local ushort *sq_r = sq_base + r * 64u;
        sq_r[ 0u + lane] = pq0; sq_r[16u + lane] = pq1; sq_r[32u + lane] = pq2; sq_r[48u + lane] = pq3;
    }
    #define LD_QS8(OFF) as_short8((ushort8)( \
        sq_base[0u * 64u + (OFF) + lane], sq_base[1u * 64u + (OFF) + lane], \
        sq_base[2u * 64u + (OFF) + lane], sq_base[3u * 64u + (OFF) + lane], \
        sq_base[4u * 64u + (OFF) + lane], sq_base[5u * 64u + (OFF) + lane], \
        sq_base[6u * 64u + (OFF) + lane], sq_base[7u * 64u + (OFF) + lane]))
    short8 q0 = LD_QS8(0u), q1 = LD_QS8(16u), q2 = LD_QS8(32u), q3 = LD_QS8(48u);
    #undef LD_QS8
    float qsc0 = sq_sc[0], qsc1 = sq_sc[1], qsc2 = sq_sc[2], qsc3 = sq_sc[3];
    float qsc4 = sq_sc[4], qsc5 = sq_sc[5], qsc6 = sq_sc[6], qsc7 = sq_sc[7];
    barrier(CLK_LOCAL_MEM_FENCE);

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
    uint d4_l    = lane * 4u;

    short8 pa0 = (short8)(0);
    short8 pa1 = (short8)(0);

    if (ti_start < ti_end) {
        __attribute__((opencl_unroll_hint(1)))
        for (uint step = ti_start; step <= ti_end; ++step) {
            uint buf      = (step - ti_start) & 1u;
            uint prev_buf = buf ^ 1u;

            if (step < ti_end) {
                uint t_base = step * 32u;
                uint gk0 = t_base + kr0_loc;
                uint gk1 = t_base + kr1_loc;
                uint2 ku0 = (uint2)(0u), ku1 = (uint2)(0u);
                float ks0 = 0.0f, ks1 = 0.0f;
                uint2 v0a = (uint2)(0u), v0b = (uint2)(0u);
                uint2 v1a = (uint2)(0u), v1b = (uint2)(0u);
                if (gk0 < max_end_t) {
                    ku0 = intel_sub_group_block_read2((__global const uint *)(kv_data + (ulong)gk0 * 512ul + k_head_off));
                    uint2 vu0 = intel_sub_group_block_read2((__global const uint *)(kv_data + (ulong)gk0 * 512ul + v_head_off));
                    ks0 = kv_scales[(ulong)gk0 * 4ul + (ulong)kvh];
                    float vs0 = kv_scales[(ulong)gk0 * 4ul + 2ul + (ulong)kvh];
                    v0a = i8x4_to_bf16_u32x2(vu0.s0, vs0);
                    v0b = i8x4_to_bf16_u32x2(vu0.s1, vs0);
                }
                if (gk1 < max_end_t) {
                    ku1 = intel_sub_group_block_read2((__global const uint *)(kv_data + (ulong)gk1 * 512ul + k_head_off));
                    uint2 vu1 = intel_sub_group_block_read2((__global const uint *)(kv_data + (ulong)gk1 * 512ul + v_head_off));
                    ks1 = kv_scales[(ulong)gk1 * 4ul + (ulong)kvh];
                    float vs1 = kv_scales[(ulong)gk1 * 4ul + 2ul + (ulong)kvh];
                    v1a = i8x4_to_bf16_u32x2(vu1.s0, vs1);
                    v1b = i8x4_to_bf16_u32x2(vu1.s1, vs1);
                }
                smem_k[kr0_loc * 33u +       lane] = ku0.s0;
                smem_k[kr0_loc * 33u + 16u + lane] = ku0.s1;
                smem_k[kr1_loc * 33u +       lane] = ku1.s0;
                smem_k[kr1_loc * 33u + 16u + lane] = ku1.s1;
                if (lane == 0u) {
                    smem_ksc[kr0_loc] = ks0;
                    smem_ksc[kr1_loc] = ks1;
                }
                __local uint *sv = smem_v[buf] + sg;
                sv[(d4_l +  0u) * 17u] = (v0a.s0 & 0xFFFFu) | ((v1a.s0 & 0xFFFFu) << 16);
                sv[(d4_l +  1u) * 17u] = (v0a.s0 >> 16)     | (v1a.s0 & 0xFFFF0000u);
                sv[(d4_l +  2u) * 17u] = (v0a.s1 & 0xFFFFu) | ((v1a.s1 & 0xFFFFu) << 16);
                sv[(d4_l +  3u) * 17u] = (v0a.s1 >> 16)     | (v1a.s1 & 0xFFFF0000u);
                sv[(d4_l + 64u) * 17u] = (v0b.s0 & 0xFFFFu) | ((v1b.s0 & 0xFFFFu) << 16);
                sv[(d4_l + 65u) * 17u] = (v0b.s0 >> 16)     | (v1b.s0 & 0xFFFF0000u);
                sv[(d4_l + 66u) * 17u] = (v0b.s1 & 0xFFFFu) | ((v1b.s1 & 0xFFFFu) << 16);
                sv[(d4_l + 67u) * 17u] = (v0b.s1 >> 16)     | (v1b.s1 & 0xFFFF0000u);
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

                PV_STEP(o0,   0u); PV_STEP(o1,  16u); PV_STEP(o2,  32u); PV_STEP(o3,  48u);
                PV_STEP(o4,  64u); PV_STEP(o5,  80u); PV_STEP(o6,  96u); PV_STEP(o7, 112u);
                #undef PV_STEP
            }

            barrier(CLK_LOCAL_MEM_FENCE);

            if (step < ti_end) {
                uint k_tile = step * 32u;

                int8 si0 = (int8)(0);
                int8 si1 = (int8)(0);
                __local const uint *k_lo = smem_k + lane * 33u;
                __local const uint *k_hi = smem_k + (16u + lane) * 33u;
                #define QK_STEP_I8(QREG, IDX) do { \
                    int8 _b0 = as_int8(vload8((IDX), k_lo)); \
                    int8 _b1 = as_int8(vload8((IDX), k_hi)); \
                    si0 = intel_sub_group_i8_i8_matrix_mad_k32((QREG), _b0, si0); \
                    si1 = intel_sub_group_i8_i8_matrix_mad_k32((QREG), _b1, si1); \
                } while (0)

                QK_STEP_I8(q0, 0); QK_STEP_I8(q1, 1); QK_STEP_I8(q2, 2); QK_STEP_I8(q3, 3);
                #undef QK_STEP_I8

                uint k0_idx = k_tile + lane;
                uint k1_idx = k_tile + 16u + lane;
                float ksc0  = smem_ksc[lane];
                float ksc1  = smem_ksc[16u + lane];
                ushort pa0_arr[8], pa1_arr[8];

                #define SOFTMAX_ROW(R_IDX, SCOMP, QSCV, MVAR, LVAR) do { \
                    uint _row = q_row_base + (R_IDX); \
                    uint _qpos = base_pos + _row; \
                    bool _v0 = (_row < B) && (k0_idx <= _qpos); \
                    bool _v1 = (_row < B) && (k1_idx <= _qpos); \
                    float _x0 = _v0 ? ((float)si0.SCOMP * ((QSCV) * ksc0)) : -1.0e30f; \
                    float _x1 = _v1 ? ((float)si1.SCOMP * ((QSCV) * ksc1)) : -1.0e30f; \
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

                SOFTMAX_ROW(0u, s0, qsc0, m0, l0); SOFTMAX_ROW(1u, s1, qsc1, m1, l1);
                SOFTMAX_ROW(2u, s2, qsc2, m2, l2); SOFTMAX_ROW(3u, s3, qsc3, m3, l3);
                SOFTMAX_ROW(4u, s4, qsc4, m4, l4); SOFTMAX_ROW(5u, s5, qsc5, m5, l5);
                SOFTMAX_ROW(6u, s6, qsc6, m6, l6); SOFTMAX_ROW(7u, s7, qsc7, m7, l7);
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
        ulong g_base = (ulong)_row * 8704ul + g_head_off;
        ulong o_base = (ulong)_row * 4096ul + o_head_off;
        __attribute__((opencl_unroll_hint(1)))
        for (uint dk = 0u; dk < 8u; ++dk) {
            uint d_off = dk * 16u;
            float g  = qkvg_in[g_base + (ulong)d_off];
            float ov = s_row[d_off + lane] / (1.0f + native_exp(-g));
            if (out_is_f16 != 0u) {
                attn_out_f16[o_base + (ulong)d_off] = as_ushort((half)ov);
            } else {
                attn_out[o_base + (ulong)d_off] = ov;
            }
        }
    }
    #undef PICK_R
}
