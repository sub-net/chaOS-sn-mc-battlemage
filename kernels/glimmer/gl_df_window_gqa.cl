/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 Bidirectional Window GQA (`32 Q / 8 KV`).
 *
 * Each WG has 4 SIMD16 subgroups (`local = (64, 1, 1)`) = the 4 Q heads sharing 1 KV head (`kvh`),
 * for 4x L1/L2 KV cache reuse across 128 WGs (`8 KV heads x 16 draft tokens`):
 *   - Attends to committed BF16 context ring `[max(0, ctx_len - 2048) .. ctx_len)`
 *   - Plus ALL 16 draft block tokens `[0..16)` (non-causal bidirectional attention within block!)
 *   - Scale = `1 / sqrt(128) * log2(e) = 0.12751744f`, online base-2 softmax (`native_exp2`)
 *   - 128-GRF, 0 B SLM, 0 barriers, 0 B spills, 0 implicit args
 *
 * Launch grid: groups_x = 8 (KV heads), groups_y = 16 (draft tokens), groups_z = 1, local = (64, 1, 1).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: attn_out_ptr   (float [16, 4096])
 *   desc[1]: q_rot_ptr      (float [16, 4096])
 *   desc[2]: k_blk_ptr      (float [16, 1024])
 *   desc[3]: v_blk_ptr      (float [16, 1024])
 *   desc[4]: ring_layer_ptr (ushort [2048, 2048], BF16)
 *   desc[5]: (ulong)ctx_len | ((ulong)block_size << 32)
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void gl_df_window_gqa(
    __global const ulong * restrict desc
) {
    __global float *attn_out        = (__global float *)desc[0];
    __global const float *q_rot     = (__global const float *)desc[1];
    __global const float *k_blk     = (__global const float *)desc[2];
    __global const float *v_blk     = (__global const float *)desc[3];
    __global const ushort *ring     = (__global const ushort *)desc[4];
    uint ctx_len                    = (uint)(desc[5] & 0xFFFFFFFFul);
    uint block_size                 = (uint)(desc[5] >> 32);

    uint kvh = get_group_id(0); // 0..7
    uint r   = get_group_id(1); // 0..15
    uint sg  = get_sub_group_id(); // 0..3
    uint qh  = kvh * 4u + sg;      // 0..31

    const float scale_log2e = 0.12751744f; // (1 / sqrt(128)) * log2(e)
    uint8 q_raw = intel_sub_group_block_read8(
        (__global const uint *)(q_rot + (ulong)r * 4096ul + (ulong)qh * 128ul)
    );
    float8 q_reg = as_float8(q_raw) * scale_log2e;

    float m_max  = -1.0e30f;
    float l_sum  = 0.0f;
    float8 o_reg = (float8)(0.0f);

    uint start_t = (ctx_len > 2048u) ? (ctx_len - 2048u) : 0u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint t = start_t; t < ctx_len; ++t) {
        uint cpos = t & 2047u;
        __global const ushort *k_row = ring + (ulong)cpos * 2048ul + (ulong)(kvh * 128u);
        __global const ushort *v_row = k_row + 1024ul;

        ushort8 kr = intel_sub_group_block_read_us8(k_row);
        float8 kf = (float8)(
            bf16_to_f32(kr.s0), bf16_to_f32(kr.s1), bf16_to_f32(kr.s2), bf16_to_f32(kr.s3),
            bf16_to_f32(kr.s4), bf16_to_f32(kr.s5), bf16_to_f32(kr.s6), bf16_to_f32(kr.s7)
        );
        float8 prod = q_reg * kf;
        float sc = sub_group_reduce_add(
            (prod.s0 + prod.s1) + (prod.s2 + prod.s3) + (prod.s4 + prod.s5) + (prod.s6 + prod.s7)
        );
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

    // Bidirectional attention over all `block_size` (16) draft tokens in FP32 `k_blk` / `v_blk`.
    __attribute__((opencl_unroll_hint(1)))
    for (uint j = 0u; j < block_size; ++j) {
        float8 kf = as_float8(intel_sub_group_block_read8(
            (__global const uint *)(k_blk + (ulong)j * 1024ul + (ulong)(kvh * 128u))
        ));
        float8 prod = q_reg * kf;
        float sc = sub_group_reduce_add(
            (prod.s0 + prod.s1) + (prod.s2 + prod.s3) + (prod.s4 + prod.s5) + (prod.s6 + prod.s7)
        );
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

        float8 vf = as_float8(intel_sub_group_block_read8(
            (__global const uint *)(v_blk + (ulong)j * 1024ul + (ulong)(kvh * 128u))
        ));
        o_reg = fma((float8)(p_wt), vf, o_reg);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    intel_sub_group_block_write8(
        (__global uint *)(attn_out + (ulong)r * 4096ul + (ulong)qh * 128ul),
        as_uint8(o_reg * inv_l)
    );
}
