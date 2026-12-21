/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Causal GQA Prefill + Fused Sigmoid Gate Multiply.
 *
 * 8 SIMD16 subgroups per WG (`local = (128, 1, 1)`) share the exact same KV head (`kvh = qh >> 4`)
 * for 8x L1/L2 KV reuse across prefill tokens `r = 0..B-1`.
 * Handles both SWA-2048 ring and Global-NoPE lossless BF16 KV (`512` BF16 elems/row).
 *
 * Launch grid: groups_x = 4, groups_y = B, groups_z = 1, local = (128, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: attn_out_ptr (float [B, 4096])
 *   desc[1]: q_rot_ptr    (float [B, 4096])
 *   desc[2]: kv_layer_ptr (ushort [kv_rows, 512], BF16)
 *   desc[3]: qkvg_in_ptr  (float [B, 8704])
 *   desc[4]: (ulong)base_pos | ((ulong)is_swa << 32)
 *   desc[5]: (ulong)swa_window | ((ulong)as_uint(attn_scale_log2e) << 32)
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_gqa_prefill(
    __global const ulong * restrict desc
) {
    __global float *attn_out        = (__global float *)desc[0];
    __global const float *q_rot     = (__global const float *)desc[1];
    __global const ushort *kv_layer = (__global const ushort *)desc[2];
    __global const float *qkvg_in   = (__global const float *)desc[3];
    uint base_pos                   = (uint)(desc[4] & 0xFFFFFFFFul);
    uint is_swa                     = (uint)(desc[4] >> 32);
    uint swa_window                 = (uint)(desc[5] & 0xFFFFFFFFul);
    float attn_scale_log2e          = as_float((uint)(desc[5] >> 32));

    uint hg = get_group_id(0); // 0..3
    uint r  = get_group_id(1);
    uint sg = get_sub_group_id(); // 0..7
    uint qh = hg * 8u + sg;       // 0..31
    if (qh >= 32u) return;

    uint kvh     = qh >> 4;
    uint q_pos   = base_pos + r;
    uint start_t = (is_swa != 0u && q_pos >= swa_window) ? (q_pos - swa_window + 1u) : 0u;
    uint end_t   = q_pos + 1u;

    uint8 q_raw = intel_sub_group_block_read8(
        (__global const uint *)(q_rot + (ulong)r * 4096ul + (ulong)qh * 128ul)
    );
    float8 q_reg = as_float8(q_raw) * attn_scale_log2e;

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float8 o_reg = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint t = start_t; t < end_t; ++t) {
        uint cpos = (is_swa != 0u) ? (t & (swa_window - 1u)) : t;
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

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float8 norm_o = o_reg * inv_l;

    uint8 g_raw = intel_sub_group_block_read8(
        (__global const uint *)(qkvg_in + (ulong)r * 8704ul + 4608ul + (ulong)qh * 128ul)
    );
    float8 g = as_float8(g_raw);
    float8 sig = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-g));
    float8 out_v = norm_o * sig;

    intel_sub_group_block_write8(
        (__global uint *)(attn_out + (ulong)r * 4096ul + (ulong)qh * 128ul),
        as_uint8(out_v)
    );
}
