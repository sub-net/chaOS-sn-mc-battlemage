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
    uint q_wg_base = get_group_id(0) * 32u;
    uint head      = get_group_id(1);
    if (head >= hq) {
        return;
    }

    uint kv_head    = (head * hkv) / hq;
    uint causal     = flags & 1u;
    uint q_row_base = q_wg_base + sg * 8u;
    uint kv_limit   = causal ? min(q_wg_base + 32u, valid_kv_len) : valid_kv_len;

    // 8.4 KiB SLM (stride 33 is coprime to 32 banks => zero bank conflicts on BOTH write and DPAS read):
    //   smem_k[dp * 33 + r]: packs (K[r, 2*dp], K[r, 2*dp+1]) for dp in 0..63, r in 0..31.
    // V_tile bypasses SLM completely via hardware L1-cached `intel_sub_group_2d_block_read_transform_16b_16r16x2c`!
    __local uint smem_k[64 * 33];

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
    __global const ushort *V_head = V + (long)v_col_off + (long)kv_head * 128L;
    int v_w = 128 * 2;
    int v_h = (int)valid_kv_len;
    int v_p = (int)v_stride * 2;

    __attribute__((opencl_unroll_hint(1)))
    for (uint k_tile = 0u; k_tile < kv_limit; k_tile += 32u) {
        // 1. Coalesced 64 B cache-line load of K_tile [32, 128] -> smem_k[64 * 33] (bank-conflict-free)
        __attribute__((opencl_unroll_hint(1)))
        for (uint i = 0u; i < 8u; ++i) {
            uint r  = sg * 8u + i;
            uint gk = k_tile + r;
            if (gk < valid_kv_len) {
                __global const uint *kr = (__global const uint *)(K + (long)gk * (long)k_stride + k_head_off);
                smem_k[( 0u + lane) * 33u + r] = kr[ 0u + lane];
                smem_k[(16u + lane) * 33u + r] = kr[16u + lane];
                smem_k[(32u + lane) * 33u + r] = kr[32u + lane];
                smem_k[(48u + lane) * 33u + r] = kr[48u + lane];
            } else {
                smem_k[( 0u + lane) * 33u + r] = 0u;
                smem_k[(16u + lane) * 33u + r] = 0u;
                smem_k[(32u + lane) * 33u + r] = 0u;
                smem_k[(48u + lane) * 33u + r] = 0u;
            }
        }

        // Prefetch V_tile into L1 cache cooperatively while waiting on smem_k barrier
        {
            int vc = (int)(sg * 32u);
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void *)V_head, v_w, v_h, v_p, (int2)(vc, (int)k_tile));
            intel_sub_group_2d_block_prefetch_16b_16r16x2c((__global void *)V_head, v_w, v_h, v_p, (int2)(vc, (int)(k_tile + 16u)));
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. Q[8, 128] @ K_tile^T[128, 32] -> s0[8, 16], s1[8, 16] via 16 XMX BF16 DPAS ops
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

        s0 *= scale_log2e;
        s1 *= scale_log2e;

        // 3. Mask invalid/causal keys and run online softmax across all 8 query rows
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

        // 4. O[8, 128] += P[8, 32] @ V_tile[32, 128] via hardware 2D block transform reads (ZERO SLM!)
        #define PV_PAIR(OREG0, OREG1, COL_BASE) do { \
            uint _va[16], _vb[16]; \
            intel_sub_group_2d_block_read_transform_16b_16r16x2c( \
                (__global void *)V_head, v_w, v_h, v_p, (int2)((COL_BASE), (int)k_tile), _va); \
            intel_sub_group_2d_block_read_transform_16b_16r16x2c( \
                (__global void *)V_head, v_w, v_h, v_p, (int2)((COL_BASE), (int)(k_tile + 16u)), _vb); \
            int8 _va0 = as_int8(vload8(0, &_va[0])); \
            int8 _va1 = as_int8(vload8(0, &_va[8])); \
            (OREG0) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa0, _va0, (OREG0)); \
            (OREG1) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa0, _va1, (OREG1)); \
            int8 _vb0 = as_int8(vload8(0, &_vb[0])); \
            int8 _vb1 = as_int8(vload8(0, &_vb[8])); \
            (OREG0) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa1, _vb0, (OREG0)); \
            (OREG1) = intel_sub_group_bf16_bf16_matrix_mad_k16(pa1, _vb1, (OREG1)); \
        } while (0)

        PV_PAIR(o0, o1,  0);
        PV_PAIR(o2, o3, 32);
        PV_PAIR(o4, o5, 64);
        PV_PAIR(o6, o7, 96);
        #undef PV_PAIR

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
