/* Clean-room MIT Intel Xe2-HPG (BMG-G31) BF16 XMX DPAS FlashAttention-2 kernel (D = 128).
 *
 * Implements SLM-tiled FlashAttention-2 (`arxiv:2307.08691`) on native Xe2 BF16 systolic engines
 * (`intel_sub_group_bf16_bf16_matrix_mad_k16`) with zero spills in 256-GRF mode:
 *   - Q_TILE = 32, K_TILE = 32, D = 128 across 4 SIMD16 subgroups (`local = (16, 4, 1)` = 64 threads)
 *   - Each subgroup owns 8 query rows x D=128 (Q resident in 8 short8 = 32 GRFs, O in 8 float8 = 64 GRFs)
 *   - Cooperative coalesced loads of K_tile (32x128 -> VNNI-packed K^T in 8 KiB SLM)
 *     and V_tile (32x128 -> VNNI-packed V in 8 KiB SLM); total SLM = 16 KiB, bank-conflict-free
 *   - Online softmax in base-2 (`exp2`) with per-row max/sum rescaling; P[8,32] stays in-register
 *     in exact DPAS A-operand layout (zero shuffles between softmax and P@V!)
 *   - Supports:
 *       * Qwen3 causal + right-padding-masked GQA (`Hq=32, Hkv=8, causal=1`)
 *       * FLUX.2 bidirectional MHA (`Hq=24, Hkv=24, causal=0`)
 *       * ConceptAttention one-way cross-attention (`seq_len=32, valid_kv_len=32+s_noise, causal=0`)
 *       * Arbitrary Q/K/V/O row strides and column offsets
 *
 * Launch grid: groups_x = ceil(seq_len / 32), groups_y = Hq, groups_z = 1.
 *
 * Descriptor (`__global const ulong *desc`, 11 x u64):
 *   desc[0]: Q_ptr (BF16)
 *   desc[1]: K_ptr (BF16)
 *   desc[2]: V_ptr (BF16)
 *   desc[3]: O_ptr (BF16)
 *   desc[4]: (ulong)seq_len | ((ulong)valid_kv_len << 32)
 *   desc[5]: (ulong)hq | ((ulong)hkv << 32)
 *   desc[6]: (ulong)q_stride | ((ulong)k_stride << 32)
 *   desc[7]: (ulong)v_stride | ((ulong)o_stride << 32)
 *   desc[8]: (ulong)q_col_off | ((ulong)k_col_off << 32)
 *   desc[9]: (ulong)v_col_off | ((ulong)o_col_off << 32)
 *   desc[10]: (ulong)flags    (bit 0: 1 = causal, 0 = bidirectional)
 */

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

static inline uint pack_bf16x2(ushort lo, ushort hi) {
    return (uint)lo | ((uint)hi << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void flux2_flash_attn_bf16(
    __global const ulong * restrict desc
) {
    __global const ushort *Q = (__global const ushort *)desc[0];
    __global const ushort *K = (__global const ushort *)desc[1];
    __global const ushort *V = (__global const ushort *)desc[2];
    __global ushort *O       = (__global ushort *)desc[3];

    uint seq_len      = (uint)(desc[4] & 0xFFFFFFFFul);
    uint valid_kv_len = (uint)(desc[4] >> 32);
    uint hq           = (uint)(desc[5] & 0xFFFFFFFFul);
    uint hkv          = (uint)(desc[5] >> 32);
    uint q_stride     = (uint)(desc[6] & 0xFFFFFFFFul);
    uint k_stride     = (uint)(desc[6] >> 32);
    uint v_stride     = (uint)(desc[7] & 0xFFFFFFFFul);
    uint o_stride     = (uint)(desc[7] >> 32);
    uint q_col_off    = (uint)(desc[8] & 0xFFFFFFFFul);
    uint k_col_off    = (uint)(desc[8] >> 32);
    uint v_col_off    = (uint)(desc[9] & 0xFFFFFFFFul);
    uint o_col_off    = (uint)(desc[9] >> 32);
    uint flags        = (uint)(desc[10] & 0xFFFFFFFFul);

    uint sg        = get_sub_group_id();
    uint lane      = get_sub_group_local_id();
    uint tid       = sg * 16u + lane;
    uint q_wg_base = get_group_id(0) * 32u;
    uint head      = get_group_id(1);
    if (head >= hq) {
        return;
    }

    uint kv_head    = (head * hkv) / hq;
    uint causal     = flags & 1u;
    uint q_row_base = q_wg_base + sg * 8u;
    uint kv_limit   = causal ? min(q_wg_base + 32u, valid_kv_len) : valid_kv_len;

    // 16 KiB SLM:
    //   smem_k[dp * 32 + k_loc]: packs (K[k_loc, 2*dp], K[k_loc, 2*dp+1]) for dp in 0..63, k_loc in 0..31
    //   smem_v[kp * 128 + d]:    packs (V[2*kp, d], V[2*kp+1, d])         for kp in 0..15, d in 0..127
    __local uint smem_k[64 * 32];
    __local uint smem_v[16 * 128];

    // Load Q[q_row_base + 0..7, 0..127] into 8 short8 registers (q[dk].s{r} in lane l = Q[row+r, dk*16+l])
    long q_head_off = (long)q_col_off + (long)head * 128L;
    short8 q0, q1, q2, q3, q4, q5, q6, q7;
    {
        ushort qr[8][8];
        for (uint r = 0u; r < 8u; ++r) {
            uint row = q_row_base + r;
            if (row < seq_len) {
                long base = (long)row * (long)q_stride + q_head_off + (long)lane;
                qr[0][r] = Q[base +   0L];
                qr[1][r] = Q[base +  16L];
                qr[2][r] = Q[base +  32L];
                qr[3][r] = Q[base +  48L];
                qr[4][r] = Q[base +  64L];
                qr[5][r] = Q[base +  80L];
                qr[6][r] = Q[base +  96L];
                qr[7][r] = Q[base + 112L];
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

    // 1 / sqrt(128) * log2(e)
    const float scale_log2e = 0.12751742388673044f;

    long k_head_off = (long)k_col_off + (long)kv_head * 128L;
    long v_head_off = (long)v_col_off + (long)kv_head * 128L;

    // Cooperative K load indices: 64 threads = 32 keys x 2 halves of 64 dims
    uint k_loc  = tid & 31u;
    uint k_half = tid >> 5;
    uint k_doff = k_half * 64u;
    uint k_dp0  = k_half * 32u;

    // Cooperative V load indices: 64 threads = 16 key-pairs x 4 chunks of 32 dims
    uint v_kp   = tid >> 2;
    uint v_doff = (tid & 3u) * 32u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint k_tile = 0u; k_tile < kv_limit; k_tile += 32u) {
        // 1. Load K_tile [32, 128] -> smem_k[64 * 32] (VNNI-packed K^T)
        uint gk = k_tile + k_loc;
        if (gk < valid_kv_len) {
            long kb = (long)gk * (long)k_stride + k_head_off + (long)k_doff;
            for (uint c = 0u; c < 8u; ++c) {
                ushort8 kv = vload8(0, K + kb + (long)(c * 8u));
                uint dp = k_dp0 + c * 4u;
                smem_k[(dp + 0u) * 32u + k_loc] = pack_bf16x2(kv.s0, kv.s1);
                smem_k[(dp + 1u) * 32u + k_loc] = pack_bf16x2(kv.s2, kv.s3);
                smem_k[(dp + 2u) * 32u + k_loc] = pack_bf16x2(kv.s4, kv.s5);
                smem_k[(dp + 3u) * 32u + k_loc] = pack_bf16x2(kv.s6, kv.s7);
            }
        } else {
            for (uint c = 0u; c < 32u; ++c) {
                smem_k[(k_dp0 + c) * 32u + k_loc] = 0u;
            }
        }

        // 2. Load V_tile [32, 128] -> smem_v[16 * 128] (VNNI-packed V)
        uint gv0 = k_tile + v_kp * 2u;
        uint gv1 = gv0 + 1u;
        long vb0 = (long)gv0 * (long)v_stride + v_head_off + (long)v_doff;
        long vb1 = (long)gv1 * (long)v_stride + v_head_off + (long)v_doff;
        uint v_smem_base = v_kp * 128u + v_doff;
        for (uint c = 0u; c < 4u; ++c) {
            ushort8 r0 = (gv0 < valid_kv_len) ? vload8(0, V + vb0 + (long)(c * 8u)) : (ushort8)(0u);
            ushort8 r1 = (gv1 < valid_kv_len) ? vload8(0, V + vb1 + (long)(c * 8u)) : (ushort8)(0u);
            uint o = v_smem_base + c * 8u;
            smem_v[o + 0u] = pack_bf16x2(r0.s0, r1.s0);
            smem_v[o + 1u] = pack_bf16x2(r0.s1, r1.s1);
            smem_v[o + 2u] = pack_bf16x2(r0.s2, r1.s2);
            smem_v[o + 3u] = pack_bf16x2(r0.s3, r1.s3);
            smem_v[o + 4u] = pack_bf16x2(r0.s4, r1.s4);
            smem_v[o + 5u] = pack_bf16x2(r0.s5, r1.s5);
            smem_v[o + 6u] = pack_bf16x2(r0.s6, r1.s6);
            smem_v[o + 7u] = pack_bf16x2(r0.s7, r1.s7);
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Q[8, 128] @ K_tile^T[128, 32] -> s0[8, 16], s1[8, 16] via 16 XMX BF16 DPAS ops
        float8 s0 = (float8)(0.0f);
        float8 s1 = (float8)(0.0f);
        #define QK_STEP(QREG, DP_BASE) do { \
            int8 _b0 = as_int8((uint8)( \
                smem_k[((DP_BASE) + 0u) * 32u + lane], \
                smem_k[((DP_BASE) + 1u) * 32u + lane], \
                smem_k[((DP_BASE) + 2u) * 32u + lane], \
                smem_k[((DP_BASE) + 3u) * 32u + lane], \
                smem_k[((DP_BASE) + 4u) * 32u + lane], \
                smem_k[((DP_BASE) + 5u) * 32u + lane], \
                smem_k[((DP_BASE) + 6u) * 32u + lane], \
                smem_k[((DP_BASE) + 7u) * 32u + lane])); \
            int8 _b1 = as_int8((uint8)( \
                smem_k[((DP_BASE) + 0u) * 32u + 16u + lane], \
                smem_k[((DP_BASE) + 1u) * 32u + 16u + lane], \
                smem_k[((DP_BASE) + 2u) * 32u + 16u + lane], \
                smem_k[((DP_BASE) + 3u) * 32u + 16u + lane], \
                smem_k[((DP_BASE) + 4u) * 32u + 16u + lane], \
                smem_k[((DP_BASE) + 5u) * 32u + 16u + lane], \
                smem_k[((DP_BASE) + 6u) * 32u + 16u + lane], \
                smem_k[((DP_BASE) + 7u) * 32u + 16u + lane])); \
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

        s0 *= scale_log2e;
        s1 *= scale_log2e;

        // 4. Mask invalid/causal keys and run online softmax across all 8 query rows
        uint k0_idx = k_tile + lane;
        uint k1_idx = k_tile + 16u + lane;
        ushort pa0_arr[8], pa1_arr[8];

        #define SOFTMAX_ROW(R_IDX, SCOMP, MVAR, LVAR) do { \
            uint _qrow = q_row_base + (R_IDX); \
            bool _v0 = (k0_idx < valid_kv_len) && (!causal || k0_idx <= _qrow); \
            bool _v1 = (k1_idx < valid_kv_len) && (!causal || k1_idx <= _qrow); \
            float _x0 = _v0 ? s0.SCOMP : -1.0e30f; \
            float _x1 = _v1 ? s1.SCOMP : -1.0e30f; \
            float _rmax = fmax(sub_group_reduce_max(_x0), sub_group_reduce_max(_x1)); \
            float _mnew = fmax((MVAR), _rmax); \
            float _alpha = (_mnew > -1.0e20f) ? exp2((MVAR) - _mnew) : 1.0f; \
            float _p0 = (_v0 && _mnew > -1.0e20f) ? exp2(_x0 - _mnew) : 0.0f; \
            float _p1 = (_v1 && _mnew > -1.0e20f) ? exp2(_x1 - _mnew) : 0.0f; \
            (LVAR) = (LVAR) * _alpha + sub_group_reduce_add(_p0) + sub_group_reduce_add(_p1); \
            (MVAR) = _mnew; \
            o0.SCOMP *= _alpha; o1.SCOMP *= _alpha; o2.SCOMP *= _alpha; o3.SCOMP *= _alpha; \
            o4.SCOMP *= _alpha; o5.SCOMP *= _alpha; o6.SCOMP *= _alpha; o7.SCOMP *= _alpha; \
            pa0_arr[(R_IDX)] = f32_to_bf16(_p0); \
            pa1_arr[(R_IDX)] = f32_to_bf16(_p1); \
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

        // 5. O[8, 128] += P[8, 32] @ V_tile[32, 128] via 16 XMX BF16 DPAS ops
        #define PV_STEP(OREG, COL_BASE) do { \
            uint _col = (COL_BASE) + lane; \
            int8 _v0 = as_int8((uint8)( \
                smem_v[ 0u * 128u + _col], smem_v[ 1u * 128u + _col], \
                smem_v[ 2u * 128u + _col], smem_v[ 3u * 128u + _col], \
                smem_v[ 4u * 128u + _col], smem_v[ 5u * 128u + _col], \
                smem_v[ 6u * 128u + _col], smem_v[ 7u * 128u + _col])); \
            int8 _v1 = as_int8((uint8)( \
                smem_v[ 8u * 128u + _col], smem_v[ 9u * 128u + _col], \
                smem_v[10u * 128u + _col], smem_v[11u * 128u + _col], \
                smem_v[12u * 128u + _col], smem_v[13u * 128u + _col], \
                smem_v[14u * 128u + _col], smem_v[15u * 128u + _col])); \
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

    // 6. Final normalize by 1/l_run and store BF16 O[q_row_base + 0..7, 0..127]
    long o_head_off = (long)o_col_off + (long)head * 128L + (long)lane;
    #define STORE_O_ROW(R_IDX, SCOMP, LVAR) do { \
        uint _qrow = q_row_base + (R_IDX); \
        if (_qrow < seq_len) { \
            float _inv = ((LVAR) > 0.0f) ? (1.0f / (LVAR)) : 0.0f; \
            long _ob = (long)_qrow * (long)o_stride + o_head_off; \
            O[_ob +   0L] = f32_to_bf16(o0.SCOMP * _inv); \
            O[_ob +  16L] = f32_to_bf16(o1.SCOMP * _inv); \
            O[_ob +  32L] = f32_to_bf16(o2.SCOMP * _inv); \
            O[_ob +  48L] = f32_to_bf16(o3.SCOMP * _inv); \
            O[_ob +  64L] = f32_to_bf16(o4.SCOMP * _inv); \
            O[_ob +  80L] = f32_to_bf16(o5.SCOMP * _inv); \
            O[_ob +  96L] = f32_to_bf16(o6.SCOMP * _inv); \
            O[_ob + 112L] = f32_to_bf16(o7.SCOMP * _inv); \
        } \
    } while (0)

    STORE_O_ROW(0u, s0, l0);
    STORE_O_ROW(1u, s1, l1);
    STORE_O_ROW(2u, s2, l2);
    STORE_O_ROW(3u, s3, l3);
    STORE_O_ROW(4u, s4, l4);
    STORE_O_ROW(5u, s5, l5);
    STORE_O_ROW(6u, s6, l6);
    STORE_O_ROW(7u, s7, l7);
    #undef STORE_O_ROW
}
