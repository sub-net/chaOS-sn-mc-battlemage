/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Software-Pipelined Split-K GQA Decode Part 1 (`Q=32, KV=2, D=128`).
 *
 * Software-pipelines `K` and `V` `intel_sub_group_block_read_us8` for token `t + 1` behind current-token
 * dot/softmax/FMA, eliminating serialized K->V DRAM/L2 stalls on long-context B=1 decode!
 *
 * Launch grid: groups_x = n_splits * 4, groups_y = 1, groups_z = 1, local = (128, 1, 1).
 * Descriptor: unchanged ABI.
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_gqa_splitk_part(
    __global const ulong * restrict desc
) {
    __global float *part_out        = (__global float *)desc[0];
    __global const float *q_rot     = (__global const float *)desc[1];
    __global const ushort *kv_layer = (__global const ushort *)desc[2];
    uint q_pos                      = (uint)(desc[3] & 0xFFFFFFFFul);
    uint is_swa                     = (uint)(desc[3] >> 32);
    uint swa_window                 = (uint)(desc[4] & 0xFFFFFFFFul);
    uint n_splits                   = (uint)(desc[4] >> 32);
    float attn_scale_log2e          = as_float((uint)(desc[5] & 0xFFFFFFFFul));

    uint wg   = get_group_id(0);
    uint sp   = wg % n_splits;
    uint hg   = wg / n_splits; // 0..3
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint qh   = hg * 8u + sg;             // 0..31
    if (qh >= 32u) return;

    uint kvh = qh >> 4; // 0..1
    uint start_t = (is_swa != 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
    uint end_t   = q_pos + 1u;
    uint total_t = end_t - start_t;

    uint chunk   = (total_t + n_splits - 1u) / n_splits;
    uint t_start = start_t + sp * chunk;
    uint t_end   = min(t_start + chunk, end_t);

    uint8 q_raw = intel_sub_group_block_read8((__global const uint *)(q_rot + (ulong)qh * 128ul));
    float8 q_reg = as_float8(q_raw) * attn_scale_log2e;

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float8 o_reg = (float8)(0.0f);

    uint ring_mask = (swa_window << 1) - 1u;
    if (t_start < t_end) {
        uint cpos0 = (is_swa != 0u) ? (t_start & ring_mask) : t_start;
        __global const ushort *kv0 = kv_layer + (ulong)cpos0 * 512ul + (ulong)(kvh * 128u);
        ushort8 kr_next = intel_sub_group_block_read_us8(kv0);
        ushort8 vr_next = intel_sub_group_block_read_us8(kv0 + 256ul);

        __attribute__((opencl_unroll_hint(1)))
        for (uint t = t_start; t < t_end; ++t) {
            ushort8 kr = kr_next;
            ushort8 vr = vr_next;
            if (t + 1u < t_end) {
                uint nt = t + 1u;
                uint ncpos = (is_swa != 0u) ? (nt & ring_mask) : nt;
                __global const ushort *nkv = kv_layer + (ulong)ncpos * 512ul + (ulong)(kvh * 128u);
                kr_next = intel_sub_group_block_read_us8(nkv);
                vr_next = intel_sub_group_block_read_us8(nkv + 256ul);
            }

            float8 kf = (float8)(
                bf16_to_f32(kr.s0), bf16_to_f32(kr.s1), bf16_to_f32(kr.s2), bf16_to_f32(kr.s3),
                bf16_to_f32(kr.s4), bf16_to_f32(kr.s5), bf16_to_f32(kr.s6), bf16_to_f32(kr.s7)
            );
            float8 prod = q_reg * kf;
            float part = (prod.s0 + prod.s1) + (prod.s2 + prod.s3)
                       + (prod.s4 + prod.s5) + (prod.s6 + prod.s7);
            float sc = sub_group_reduce_add(part);

            float p_wt;
            if (sc > m_max) {
                float corr = (l_sum > 0.0f) ? native_exp2(m_max - sc) : 0.0f;
                l_sum = l_sum * corr + 1.0f;
                o_reg *= corr;
                m_max = sc;
                p_wt = 1.0f;
            } else {
                p_wt = native_exp2(sc - m_max);
                l_sum += p_wt;
            }

            float8 vf = (float8)(
                bf16_to_f32(vr.s0), bf16_to_f32(vr.s1), bf16_to_f32(vr.s2), bf16_to_f32(vr.s3),
                bf16_to_f32(vr.s4), bf16_to_f32(vr.s5), bf16_to_f32(vr.s6), bf16_to_f32(vr.s7)
            );
            o_reg = fma((float8)(p_wt), vf, o_reg);
        }
    }

    ulong idx = (ulong)sp * 32ul + (ulong)qh;
    intel_sub_group_block_write8((__global uint *)(part_out + idx * 128ul), as_uint8(o_reg));
    if (lane == 0u) {
        ulong ms_base = (ulong)n_splits * 32ul * 128ul;
        part_out[ms_base + idx * 2ul + 0ul] = m_max;
        part_out[ms_base + idx * 2ul + 1ul] = l_sum;
    }
}
