/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Split-K GQA Decode Part 1 (`Q=32, KV=2, D=128`).
 *
 * 8 SIMD16 subgroups per WG (`local = (128, 1, 1)`) all share the exact same KV head (`kvh = qh >> 4`)
 * for 8x L1/L2 KV reuse on B60 (20 Xe2-cores) and B70 (32 Xe2-cores).
 * Handles both SWA-2048 ring and Global-NoPE lossless BF16 KV (`512` BF16 elems/row: `K[256], V[256]`).
 *
 * Launch grid: groups_x = n_splits * 4, groups_y = 1, groups_z = 1, local = (128, 1, 1).
 * Partial buffer (`Part`, FP32):
 *   - `Part_O`  at `[0 .. n_splits * 32 * 128)`: `[sp, qh, 128]`
 *   - `Part_MS` at `[n_splits * 32 * 128 .. )`: `[sp, qh, 2]` (`m_max`, `l_sum`)
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: part_out_ptr  (float)
 *   desc[1]: q_rot_ptr     (float [1, 4096])
 *   desc[2]: kv_layer_ptr  (ushort [kv_rows, 512], BF16)
 *   desc[3]: (ulong)q_pos | ((ulong)is_swa << 32)
 *   desc[4]: (ulong)swa_window | ((ulong)n_splits << 32)
 *   desc[5]: (ulong)as_uint(attn_scale_log2e)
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

    // Load Q[qh, 0..127] (8 floats per SIMD16 lane = 128 dims, coalesced block read!)
    uint8 q_raw = intel_sub_group_block_read8((__global const uint *)(q_rot + (ulong)qh * 128ul));
    float8 q_reg = as_float8(q_raw) * attn_scale_log2e;

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float8 o_reg = (float8)(0.0f);

    uint ring_mask = (swa_window << 1) - 1u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint t = t_start; t < t_end; ++t) {
        uint cpos = (is_swa != 0u) ? (t & ring_mask) : t;
        __global const ushort *k_row = kv_layer + (ulong)cpos * 512ul + (ulong)(kvh * 128u);
        __global const ushort *v_row = k_row + 256ul;

        ushort8 kr = intel_sub_group_block_read_us8(k_row);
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

        ushort8 vr = intel_sub_group_block_read_us8(v_row);
        float8 vf = (float8)(
            bf16_to_f32(vr.s0), bf16_to_f32(vr.s1), bf16_to_f32(vr.s2), bf16_to_f32(vr.s3),
            bf16_to_f32(vr.s4), bf16_to_f32(vr.s5), bf16_to_f32(vr.s6), bf16_to_f32(vr.s7)
        );
        o_reg = fma((float8)(p_wt), vf, o_reg);
    }

    ulong idx = (ulong)sp * 32ul + (ulong)qh;
    intel_sub_group_block_write8((__global uint *)(part_out + idx * 128ul), as_uint8(o_reg));
    if (lane == 0u) {
        ulong ms_base = (ulong)n_splits * 32ul * 128ul;
        part_out[ms_base + idx * 2ul + 0ul] = m_max;
        part_out[ms_base + idx * 2ul + 1ul] = l_sum;
    }
}
