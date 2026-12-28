/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Q_TILE=128, K_TILE=32 Pipelined Native BF16 XMX DPAS
 * Causal GQA FlashAttention-2 + Split-K on Q8_0 Global-NoPE KV Cache (`Q=32, KV=2, D=128`).
 *
 * Cuts Global KV prefill DRAM reads by 48.4% (`256 B` vs `512 B` per token per KV head) while keeping
 * native Xe2 BF16 XMX DPAS throughput identical to `gl_gqa_m128_xmx.cl`.
 *
 * Launch grid: groups_x = 32, groups_y = ceil(B / 128), groups_z = n_splits, local = (256, 1, 1).
 * Descriptor: ABI-identical to `gl_gqa_m128_xmx.cl` (`desc[5] & 0xFFFFFFFF = max_seq_len` for Global layers).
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

    __local uint smem_k[64 * 33];
    __local uint smem_v[2][16 * 128];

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
    uint v_base  = sg * 128u;
    uint dp_l    = lane * 2u;
    uint d4_l    = lane * 4u;

    #define LOAD_KV_TILE(T_BASE, V_BUF) do { \
        uint _gk0 = (T_BASE) + kr0_loc; \
        uint _gk1 = (T_BASE) + kr1_loc; \
        uint2 _k0a = (uint2)(0u), _k0b = (uint2)(0u); \
        uint2 _k1a = (uint2)(0u), _k1b = (uint2)(0u); \
        uint2 _v0a = (uint2)(0u), _v0b = (uint2)(0u); \
        uint2 _v1a = (uint2)(0u), _v1b = (uint2)(0u); \
        if (_gk0 < max_end_t) { \
            uint2 _ku0 = intel_sub_group_block_read2((__global const uint *)(kv_data + (ulong)_gk0 * 512ul + k_head_off)); \
            uint2 _vu0 = intel_sub_group_block_read2((__global const uint *)(kv_data + (ulong)_gk0 * 512ul + v_head_off)); \
            float _ks0 = kv_scales[(ulong)_gk0 * 4ul + (ulong)kvh]; \
            float _vs0 = kv_scales[(ulong)_gk0 * 4ul + 2ul + (ulong)kvh]; \
            _k0a = i8x4_to_bf16_u32x2(_ku0.s0, _ks0); _k0b = i8x4_to_bf16_u32x2(_ku0.s1, _ks0); \
            _v0a = i8x4_to_bf16_u32x2(_vu0.s0, _vs0); _v0b = i8x4_to_bf16_u32x2(_vu0.s1, _vs0); \
        } \
        if (_gk1 < max_end_t) { \
            uint2 _ku1 = intel_sub_group_block_read2((__global const uint *)(kv_data + (ulong)_gk1 * 512ul + k_head_off)); \
            uint2 _vu1 = intel_sub_group_block_read2((__global const uint *)(kv_data + (ulong)_gk1 * 512ul + v_head_off)); \
            float _ks1 = kv_scales[(ulong)_gk1 * 4ul + (ulong)kvh]; \
            float _vs1 = kv_scales[(ulong)_gk1 * 4ul + 2ul + (ulong)kvh]; \
            _k1a = i8x4_to_bf16_u32x2(_ku1.s0, _ks1); _k1b = i8x4_to_bf16_u32x2(_ku1.s1, _ks1); \
            _v1a = i8x4_to_bf16_u32x2(_vu1.s0, _vs1); _v1b = i8x4_to_bf16_u32x2(_vu1.s1, _vs1); \
        } \
        smem_k[(dp_l +  0u) * 33u + kr0_loc] = _k0a.s0; \
        smem_k[(dp_l +  1u) * 33u + kr0_loc] = _k0a.s1; \
        smem_k[(dp_l + 32u) * 33u + kr0_loc] = _k0b.s0; \
        smem_k[(dp_l + 33u) * 33u + kr0_loc] = _k0b.s1; \
        smem_k[(dp_l +  0u) * 33u + kr1_loc] = _k1a.s0; \
        smem_k[(dp_l +  1u) * 33u + kr1_loc] = _k1a.s1; \
        smem_k[(dp_l + 32u) * 33u + kr1_loc] = _k1b.s0; \
        smem_k[(dp_l + 33u) * 33u + kr1_loc] = _k1b.s1; \
        __local uint *_sv = smem_v[(V_BUF)] + v_base; \
        _sv[d4_l +  0u] = (_v0a.s0 & 0xFFFFu) | ((_v1a.s0 & 0xFFFFu) << 16); \
        _sv[d4_l +  1u] = (_v0a.s0 >> 16)     | (_v1a.s0 & 0xFFFF0000u); \
        _sv[d4_l +  2u] = (_v0a.s1 & 0xFFFFu) | ((_v1a.s1 & 0xFFFFu) << 16); \
        _sv[d4_l +  3u] = (_v0a.s1 >> 16)     | (_v1a.s1 & 0xFFFF0000u); \
        _sv[d4_l + 64u] = (_v0b.s0 & 0xFFFFu) | ((_v1b.s0 & 0xFFFFu) << 16); \
        _sv[d4_l + 65u] = (_v0b.s0 >> 16)     | (_v1b.s0 & 0xFFFF0000u); \
        _sv[d4_l + 66u] = (_v0b.s1 & 0xFFFFu) | ((_v1b.s1 & 0xFFFFu) << 16); \
        _sv[d4_l + 67u] = (_v0b.s1 >> 16)     | (_v1b.s1 & 0xFFFF0000u); \
    } while (0)

    if (ti_start < ti_end) {
        LOAD_KV_TILE(ti_start * 32u, 0u);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(1)))
    for (uint ti = ti_start; ti < ti_end; ++ti) {
        uint k_tile = ti * 32u;
        uint buf    = (ti - ti_start) & 1u;
        uint nbuf   = buf ^ 1u;

        float8 s0 = (float8)(0.0f);
        float8 s1 = (float8)(0.0f);
        #define QK_STEP(QREG, DP_BASE) do { \
            int8 _b0 = as_int8((uint8)( \
                smem_k[((DP_BASE) + 0u) * 33u + lane], \
                smem_k[((DP_BASE) + 1u) * 33u + lane], \
                smem_k[((DP_BASE) + 2u) * 33u + lane], \
                smem_k[((DP_BASE) + 3u) * 33u + lane], \
                smem_k[((DP_BASE) + 4u) * 33u + lane], \
                smem_k[((DP_BASE) + 5u) * 33u + lane], \
                smem_k[((DP_BASE) + 6u) * 33u + lane], \
                smem_k[((DP_BASE) + 7u) * 33u + lane])); \
            int8 _b1 = as_int8((uint8)( \
                smem_k[((DP_BASE) + 0u) * 33u + 16u + lane], \
                smem_k[((DP_BASE) + 1u) * 33u + 16u + lane], \
                smem_k[((DP_BASE) + 2u) * 33u + 16u + lane], \
                smem_k[((DP_BASE) + 3u) * 33u + 16u + lane], \
                smem_k[((DP_BASE) + 4u) * 33u + 16u + lane], \
                smem_k[((DP_BASE) + 5u) * 33u + 16u + lane], \
                smem_k[((DP_BASE) + 6u) * 33u + 16u + lane], \
                smem_k[((DP_BASE) + 7u) * 33u + 16u + lane])); \
            s0 = intel_sub_group_bf16_bf16_matrix_mad_k16((QREG), _b0, s0); \
            s1 = intel_sub_group_bf16_bf16_matrix_mad_k16((QREG), _b1, s1); \
        } while (0)

        QK_STEP(q0,  0u);
        QK_STEP(q1,  8u);
        QK_STEP(q2, 16u);
        QK_STEP(q3, 24u);
        QK_STEP(q4, 32u);
        QK_STEP(q5, 40u);
        QK_STEP(q6, 48u);
        QK_STEP(q7, 56u);
        #undef QK_STEP

        s0 *= attn_scale_log2e;
        s1 *= attn_scale_log2e;

        uint k0_idx = k_tile + lane;
        uint k1_idx = k_tile + 16u + lane;
        ushort pa0_arr[8], pa1_arr[8];

        #define SOFTMAX_ROW(R_IDX, SCOMP, MVAR, LVAR) do { \
            uint _row = q_row_base + (R_IDX); \
            uint _qpos = base_pos + _row; \
            bool _v0 = (_row < B) && (k0_idx <= _qpos); \
            bool _v1 = (_row < B) && (k1_idx <= _qpos); \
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

        SOFTMAX_ROW(0u, s0, m0, l0);
        SOFTMAX_ROW(1u, s1, m1, l1);
        SOFTMAX_ROW(2u, s2, m2, l2);
        SOFTMAX_ROW(3u, s3, m3, l3);
        SOFTMAX_ROW(4u, s4, m4, l4);
        SOFTMAX_ROW(5u, s5, m5, l5);
        SOFTMAX_ROW(6u, s6, m6, l6);
        SOFTMAX_ROW(7u, s7, m7, l7);
        #undef SOFTMAX_ROW

        short8 pa0 = as_short8((ushort8)(
            pa0_arr[0], pa0_arr[1], pa0_arr[2], pa0_arr[3],
            pa0_arr[4], pa0_arr[5], pa0_arr[6], pa0_arr[7]));
        short8 pa1 = as_short8((ushort8)(
            pa1_arr[0], pa1_arr[1], pa1_arr[2], pa1_arr[3],
            pa1_arr[4], pa1_arr[5], pa1_arr[6], pa1_arr[7]));

        barrier(CLK_LOCAL_MEM_FENCE);

        if (ti + 1u < ti_end) {
            LOAD_KV_TILE(k_tile + 32u, nbuf);
        }

        __local const uint *sv_cur = smem_v[buf];
        #define PV_STEP(OREG, COL_BASE) do { \
            uint _col = (COL_BASE) + lane; \
            int8 _v0 = as_int8((uint8)( \
                sv_cur[ 0u * 128u + _col], sv_cur[ 1u * 128u + _col], \
                sv_cur[ 2u * 128u + _col], sv_cur[ 3u * 128u + _col], \
                sv_cur[ 4u * 128u + _col], sv_cur[ 5u * 128u + _col], \
                sv_cur[ 6u * 128u + _col], sv_cur[ 7u * 128u + _col])); \
            int8 _v1 = as_int8((uint8)( \
                sv_cur[ 8u * 128u + _col], sv_cur[ 9u * 128u + _col], \
                sv_cur[10u * 128u + _col], sv_cur[11u * 128u + _col], \
                sv_cur[12u * 128u + _col], sv_cur[13u * 128u + _col], \
                sv_cur[14u * 128u + _col], sv_cur[15u * 128u + _col])); \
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

        barrier(CLK_LOCAL_MEM_FENCE);
    }
    #undef LOAD_KV_TILE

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
            s_row[  0u + lane] = PICK_R(o0, r);
            s_row[ 16u + lane] = PICK_R(o1, r);
            s_row[ 32u + lane] = PICK_R(o2, r);
            s_row[ 48u + lane] = PICK_R(o3, r);
            s_row[ 64u + lane] = PICK_R(o4, r);
            s_row[ 80u + lane] = PICK_R(o5, r);
            s_row[ 96u + lane] = PICK_R(o6, r);
            s_row[112u + lane] = PICK_R(o7, r);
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
        s_row[  0u + lane] = PICK_R(o0, r) * _inv;
        s_row[ 16u + lane] = PICK_R(o1, r) * _inv;
        s_row[ 32u + lane] = PICK_R(o2, r) * _inv;
        s_row[ 48u + lane] = PICK_R(o3, r) * _inv;
        s_row[ 64u + lane] = PICK_R(o4, r) * _inv;
        s_row[ 80u + lane] = PICK_R(o5, r) * _inv;
        s_row[ 96u + lane] = PICK_R(o6, r) * _inv;
        s_row[112u + lane] = PICK_R(o7, r) * _inv;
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
