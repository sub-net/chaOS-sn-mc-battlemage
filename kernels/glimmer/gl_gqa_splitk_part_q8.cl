/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Software-Pipelined Hardware `dp4a` Split-K GQA Decode Part 1 on Q8_0 Global KV.
 *
 * Software-pipelines `K`, `V`, `k_sc`, and `v_sc` loads for token `t + 1` behind current-token `dp4a`/softmax/FMA,
 * hiding DRAM/L2 latency on 64K-256K Q8_0 B=1 decode!
 *
 * Launch grid: groups_x = n_splits * 4, groups_y = 1, groups_z = 1, local = (128, 1, 1).
 * Descriptor: unchanged ABI.
 */

int __builtin_IB_dp4a_ss(int acc, int a, int b) __attribute__((const));

static inline int pack_f4_to_i8x4(float4 v, float inv_sc) {
    char4 c = (char4)(
        (char)clamp(convert_int_rte(v.s0 * inv_sc), -127, 127),
        (char)clamp(convert_int_rte(v.s1 * inv_sc), -127, 127),
        (char)clamp(convert_int_rte(v.s2 * inv_sc), -127, 127),
        (char)clamp(convert_int_rte(v.s3 * inv_sc), -127, 127)
    );
    return as_int(c);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_gqa_splitk_part_q8(
    __global const ulong * restrict desc
) {
    __global float *part_out        = (__global float *)desc[0];
    __global const float *q_rot     = (__global const float *)desc[1];
    __global const char *kv_data    = (__global const char *)desc[2];
    uint q_pos                      = (uint)(desc[3] & 0xFFFFFFFFul);
    uint max_seq_len                = (uint)(desc[4] & 0xFFFFFFFFul);
    uint n_splits                   = (uint)(desc[4] >> 32);
    float attn_scale_log2e          = as_float((uint)(desc[5] & 0xFFFFFFFFul));

    __global const float *kv_scales = (__global const float *)(kv_data + (ulong)max_seq_len * 512ul);

    uint wg   = get_group_id(0);
    uint sp   = wg % n_splits;
    uint hg   = wg / n_splits; // 0..3
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint qh   = hg * 8u + sg;             // 0..31
    if (qh >= 32u) return;

    uint kvh     = qh >> 4; // 0..1
    uint end_t   = q_pos + 1u;
    uint chunk   = (end_t + n_splits - 1u) / n_splits;
    uint t_start = sp * chunk;
    uint t_end   = min(t_start + chunk, end_t);

    __global const float *q_head = q_rot + (ulong)qh * 128ul;
    float4 q_lo = vload4(lane, q_head);
    float4 q_hi = vload4(lane + 16u, q_head);

    float q_lmax = fmax(
        fmax(fmax(fabs(q_lo.s0), fabs(q_lo.s1)), fmax(fabs(q_lo.s2), fabs(q_lo.s3))),
        fmax(fmax(fabs(q_hi.s0), fabs(q_hi.s1)), fmax(fabs(q_hi.s2), fabs(q_hi.s3)))
    );
    float q_absmax = sub_group_reduce_max(q_lmax);
    float q_inv    = (q_absmax > 1.0e-12f) ? (127.0f / q_absmax) : 0.0f;
    float q_sc_l2e = fmax(q_absmax, 1.0e-12f) * (1.0f / 127.0f) * attn_scale_log2e;

    int qp0 = pack_f4_to_i8x4(q_lo, q_inv);
    int qp1 = pack_f4_to_i8x4(q_hi, q_inv);

    float m_max  = -1.0e30f;
    float l_sum  = 0.0f;
    float4 o_lo  = (float4)(0.0f);
    float4 o_hi  = (float4)(0.0f);

    if (t_start < t_end) {
        __global const char *kv0 = kv_data + (ulong)t_start * 512ul + (ulong)(kvh * 128u);
        uint2 ku_next = intel_sub_group_block_read2((__global const uint *)kv0);
        uint2 vu_next = intel_sub_group_block_read2((__global const uint *)(kv0 + 256ul));
        float ksc_next = kv_scales[(ulong)t_start * 4ul + (ulong)kvh];
        float vsc_next = kv_scales[(ulong)t_start * 4ul + 2ul + (ulong)kvh];

        __attribute__((opencl_unroll_hint(1)))
        for (uint t = t_start; t < t_end; ++t) {
            uint2 ku = ku_next;
            uint2 vu = vu_next;
            float k_sc = ksc_next;
            float v_sc = vsc_next;
            if (t + 1u < t_end) {
                uint nt = t + 1u;
                __global const char *nkv = kv_data + (ulong)nt * 512ul + (ulong)(kvh * 128u);
                ku_next  = intel_sub_group_block_read2((__global const uint *)nkv);
                vu_next  = intel_sub_group_block_read2((__global const uint *)(nkv + 256ul));
                ksc_next = kv_scales[(ulong)nt * 4ul + (ulong)kvh];
                vsc_next = kv_scales[(ulong)nt * 4ul + 2ul + (ulong)kvh];
            }

            int dot = __builtin_IB_dp4a_ss(0, qp0, (int)ku.s0);
            dot     = __builtin_IB_dp4a_ss(dot, qp1, (int)ku.s1);
            float sc = (float)sub_group_reduce_add(dot) * (q_sc_l2e * k_sc);

            float p_wt;
            if (sc > m_max) {
                float corr = (l_sum > 0.0f) ? native_exp2(m_max - sc) : 0.0f;
                l_sum = l_sum * corr + 1.0f;
                o_lo *= corr;
                o_hi *= corr;
                m_max = sc;
                p_wt = 1.0f;
            } else {
                p_wt = native_exp2(sc - m_max);
                l_sum += p_wt;
            }

            float pv = p_wt * v_sc;
            o_lo = fma((float4)(pv), convert_float4(as_char4(vu.s0)), o_lo);
            o_hi = fma((float4)(pv), convert_float4(as_char4(vu.s1)), o_hi);
        }
    }

    ulong idx = (ulong)sp * 32ul + (ulong)qh;
    __global float *o_dst = part_out + idx * 128ul;
    vstore4(o_lo, lane, o_dst);
    vstore4(o_hi, lane + 16u, o_dst);
    if (lane == 0u) {
        ulong ms_base = (ulong)n_splits * 32ul * 128ul;
        part_out[ms_base + idx * 2ul + 0ul] = m_max;
        part_out[ms_base + idx * 2ul + 1ul] = l_sum;
    }
}
