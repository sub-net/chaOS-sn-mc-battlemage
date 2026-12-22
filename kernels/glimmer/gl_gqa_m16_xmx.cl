/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) XMX FP16 DPAS Q=16 Causal GQA FlashAttention-2 + Fused Gate + FP16 Out.
 *
 * Processes 16 query tokens simultaneously per WG (`16x` KV cache reuse + native Xe2 XMX DPAS for BOTH
 * `S = Q @ K^T` and `O += P @ V`), replacing scalar per-token `gl_gqa_prefill` for `B >= 3` (DFlash-2 `B=16`
 * verify AND `B=128` prefill in 16-token blocks!):
 *   - 8 SIMD16 subgroups (`local = (128, 1, 1)`), 1 WG per `(Q head, 16-token block)`:
 *     `groups_x = 32`, `groups_y = ceil(B / 16)` (`32` WGs for `B=16`, `256` WGs for `B=128`)
 *   - Each SG `sg = 0..7` permanently holds its 16-dim slice of `Q[16, 128]` (`qa0, qa1`) and `O[16, 128]` (`o0, o1`)
 *     in registers (`~55` GRFs -> `128-GRF`, `0 B` spill, `DPAS=True`)!
 *   - `s_kv` (`4,160 B`) aliases `s_k[16][130]` and `s_v[8][128]` (zero bank conflicts on both!) + `s_red[8*16*16]`
 *     (`8,192 B`) + `s_p[16*17]` (`544 B`) + `s_corr/inv_l` (`128 B`) = `13,024 B` total SLM.
 *   - Bit 1 of `flags` (`desc[4] >> 32`) selects direct FP16 output (`X_F16`).
 *
 * Launch grid: groups_x = 32, groups_y = ceil(B / 16), groups_z = 1, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 7 x u64):
 *   desc[0]: attn_out_ptr   (ushort [B, 4096] if out_is_f16 else float [B, 4096])
 *   desc[1]: q_rot_ptr      (float [B, 4096])
 *   desc[2]: kv_layer_ptr   (ushort [kv_rows, 512], BF16 K[256] + V[256])
 *   desc[3]: qkvg_in_ptr    (float [B, 8704])
 *   desc[4]: (ulong)base_pos | ((ulong)flags << 32)   (bit 0 = is_swa, bit 1 = out_is_f16)
 *   desc[5]: (ulong)swa_window | ((ulong)as_uint(attn_scale_log2e) << 32)
 *   desc[6]: (ulong)B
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

    uint is_swa     = flags & 1u;
    uint out_is_f16 = (flags >> 1) & 1u;

    uint qh   = get_group_id(0);          // 0..31
    uint r0   = get_group_id(1) * 16u;    // 0, 16, ...
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    if (r0 >= B) return;

    uint m_blk = min(16u, B - r0);
    uint kvh   = qh >> 4;                 // 0..1
    uint d     = sg * 16u + lane;         // 0..127
    uint mask  = swa_window - 1u;

    // Load Q[r0..r0+15, sg*16 + lane] * scale_log2e permanently into `qa0, qa1` (FP16).
    ushort q0_arr[8], q1_arr[8];
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        float v0 = (rr < m_blk) ? (q_rot[(ulong)(r0 + rr) * 4096ul + (ulong)(qh * 128u + d)] * attn_scale_log2e) : 0.0f;
        float v1 = (rr + 8u < m_blk) ? (q_rot[(ulong)(r0 + rr + 8u) * 4096ul + (ulong)(qh * 128u + d)] * attn_scale_log2e) : 0.0f;
        q0_arr[rr] = as_ushort((half)v0);
        q1_arr[rr] = as_ushort((half)v1);
    }
    short8 qa0 = as_short8(vload8(0, q0_arr));
    short8 qa1 = as_short8(vload8(0, q1_arr));

    __local uint   s_kv[1040];       // 4,160 B: aliases `s_k[16][130]` ushort & `s_v[8][128]` uint
    __local float  s_red[8 * 256];   // 8,192 B: 8 SGs x 16 rows x 16 cols
    __local ushort s_p[16 * 17];     //   544 B: 16x16 FP16 softmax weights (padded for 0 bank conflict)
    __local float  s_corr[16];       //    64 B
    __local float  s_inv_l[16];      //    64 B

    __local ushort *s_k = (__local ushort *)s_kv;

    float8 o0 = (float8)(0.0f);
    float8 o1 = (float8)(0.0f);

    // Each SG owns 2 rows (`r_a = sg*2`, `r_b = sg*2+1`) for online softmax state.
    uint r_a = sg * 2u;
    uint r_b = r_a + 1u;
    uint qpos_a = base_pos + r0 + r_a;
    uint qpos_b = base_pos + r0 + r_b;
    uint rstart_a = (is_swa != 0u && qpos_a >= swa_window) ? (qpos_a - swa_window + 1u) : 0u;
    uint rstart_b = (is_swa != 0u && qpos_b >= swa_window) ? (qpos_b - swa_window + 1u) : 0u;

    float m_a = -1.0e30f, l_a = 0.0f;
    float m_b = -1.0e30f, l_b = 0.0f;

    uint first_qpos = base_pos + r0;
    uint last_qpos  = base_pos + r0 + m_blk - 1u;
    uint min_start_t = (is_swa != 0u && first_qpos >= swa_window) ? (first_qpos - swa_window + 1u) : 0u;
    uint max_end_t   = last_qpos + 1u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint t0 = min_start_t; t0 < max_end_t; t0 += 16u) {
        // 1. Cooperative K load: 8 SGs x 2 tokens = 16 tokens into `s_k[16][130]` (FP16).
        uint tk0 = sg * 2u;
        uint tk1 = tk0 + 1u;
        uint t_e = t0 + tk0;
        uint t_o = t0 + tk1;

        ushort8 ku0 = (ushort8)(0u);
        if (t_e < max_end_t) {
            uint cp0 = (is_swa != 0u) ? (t_e & mask) : t_e;
            ku0 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(
                kv_layer + (ulong)cp0 * 512ul + (ulong)(kvh * 128u)
            ));
        }
        ushort8 ku1 = (ushort8)(0u);
        if (t_o < max_end_t) {
            uint cp1 = (is_swa != 0u) ? (t_o & mask) : t_o;
            ku1 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(
                kv_layer + (ulong)cp1 * 512ul + (ulong)(kvh * 128u)
            ));
        }
        __local ushort *sk0 = s_k + tk0 * 130u;
        __local ushort *sk1 = s_k + tk1 * 130u;
        sk0[  0u + lane] = ku0.s0; sk0[ 16u + lane] = ku0.s1; sk0[ 32u + lane] = ku0.s2; sk0[ 48u + lane] = ku0.s3;
        sk0[ 64u + lane] = ku0.s4; sk0[ 80u + lane] = ku0.s5; sk0[ 96u + lane] = ku0.s6; sk0[112u + lane] = ku0.s7;
        sk1[  0u + lane] = ku1.s0; sk1[ 16u + lane] = ku1.s1; sk1[ 32u + lane] = ku1.s2; sk1[ 48u + lane] = ku1.s3;
        sk1[ 64u + lane] = ku1.s4; sk1[ 80u + lane] = ku1.s5; sk1[ 96u + lane] = ku1.s6; sk1[112u + lane] = ku1.s7;
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. XMX FP16 DPAS `S = Q @ K^T` (`16 x 16` partial per SG) -> `s_red`.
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

        // 3. Reduce 8 SGs + Causal/SWA mask + Online Softmax (2 rows/SG), AND load V into `s_kv`!
        uint t_col = t0 + lane;
        {
            uint o_a = r_a * 16u + lane;
            float sc = s_red[o_a] + s_red[256u + o_a] + s_red[512u + o_a] + s_red[768u + o_a]
                     + s_red[1024u + o_a] + s_red[1280u + o_a] + s_red[1536u + o_a] + s_red[1792u + o_a];
            bool valid = (r_a < m_blk) && (t_col >= rstart_a) && (t_col <= qpos_a);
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
            bool valid = (r_b < m_blk) && (t_col >= rstart_b) && (t_col <= qpos_b);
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

        // Load V (2 tokens/SG) into `s_kv[8][128]` as FP16x2 VNNI pairs (overwrites dead `s_k`!).
        ushort8 vu0 = (ushort8)(0u);
        if (t_e < max_end_t) {
            uint cp0 = (is_swa != 0u) ? (t_e & mask) : t_e;
            vu0 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(
                kv_layer + (ulong)cp0 * 512ul + 256ul + (ulong)(kvh * 128u)
            ));
        }
        ushort8 vu1 = (ushort8)(0u);
        if (t_o < max_end_t) {
            uint cp1 = (is_swa != 0u) ? (t_o & mask) : t_o;
            vu1 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(
                kv_layer + (ulong)cp1 * 512ul + 256ul + (ulong)(kvh * 128u)
            ));
        }
        __local uint *sv = s_kv + sg * 128u;
        sv[  0u + lane] = (uint)vu0.s0 | ((uint)vu1.s0 << 16);
        sv[ 16u + lane] = (uint)vu0.s1 | ((uint)vu1.s1 << 16);
        sv[ 32u + lane] = (uint)vu0.s2 | ((uint)vu1.s2 << 16);
        sv[ 48u + lane] = (uint)vu0.s3 | ((uint)vu1.s3 << 16);
        sv[ 64u + lane] = (uint)vu0.s4 | ((uint)vu1.s4 << 16);
        sv[ 80u + lane] = (uint)vu0.s5 | ((uint)vu1.s5 << 16);
        sv[ 96u + lane] = (uint)vu0.s6 | ((uint)vu1.s6 << 16);
        sv[112u + lane] = (uint)vu0.s7 | ((uint)vu1.s7 << 16);
        barrier(CLK_LOCAL_MEM_FENCE);

        // 4. Rescale `o0, o1` and accumulate `O += P @ V` via XMX FP16 DPAS!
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
        int8 vb = (int8)(
            (int)s_kv[0u * 128u + d], (int)s_kv[1u * 128u + d],
            (int)s_kv[2u * 128u + d], (int)s_kv[3u * 128u + d],
            (int)s_kv[4u * 128u + d], (int)s_kv[5u * 128u + d],
            (int)s_kv[6u * 128u + d], (int)s_kv[7u * 128u + d]
        );
        o0 = intel_sub_group_f16_f16_matrix_mad_k16(pa0, vb, o0);
        o1 = intel_sub_group_f16_f16_matrix_mad_k16(pa1, vb, o1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0u) {
        s_inv_l[r_a] = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
        s_inv_l[r_b] = (l_b > 0.0f) ? (1.0f / l_b) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float o_arr[16] = {
        o0.s0, o0.s1, o0.s2, o0.s3, o0.s4, o0.s5, o0.s6, o0.s7,
        o1.s0, o1.s1, o1.s2, o1.s3, o1.s4, o1.s5, o1.s6, o1.s7
    };

    __attribute__((opencl_unroll_hint(1)))
    for (uint rr = 0u; rr < m_blk; ++rr) {
        uint row = r0 + rr;
        float ov = o_arr[rr] * s_inv_l[rr];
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
