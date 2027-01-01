/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Software-Pipelined Causal GQA Prefill + Fused Gate + FP16 Out.
 *
 * Software-pipelines `k_next` / `v_next` `intel_sub_group_block_read_us8` behind current-token dot/softmax/FMA,
 * hiding BF16 KV cache latency across 8 Q-heads sharing 1 KV head!
 * Bit 1 of `flags` (`desc[4] >> 32`) selects direct FP16 output (`X_F16`).
 * Launch grid: groups_x = 4, groups_y = B, groups_z = 1, local = (128, 1, 1) (128-GRF, 0 B spill).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_gqa_prefill(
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

    uint is_swa     = flags & 1u;
    uint out_is_f16 = (flags >> 1) & 1u;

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

    uint mask = (swa_window << 1) - 1u;
    uint cpos0 = (is_swa != 0u) ? (start_t & mask) : start_t;
    __global const ushort *kv_k0 = kv_layer + (ulong)cpos0 * 512ul + (ulong)(kvh * 128u);
    ushort8 kr_next = intel_sub_group_block_read_us8(kv_k0);
    ushort8 vr_next = intel_sub_group_block_read_us8(kv_k0 + 256ul);

    __attribute__((opencl_unroll_hint(1)))
    for (uint t = start_t; t < end_t; ++t) {
        ushort8 kr = kr_next;
        ushort8 vr = vr_next;
        if (t + 1u < end_t) {
            uint nt = t + 1u;
            uint ncpos = (is_swa != 0u) ? (nt & mask) : nt;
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

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float8 norm_o = o_reg * inv_l;

    uint8 g_raw = intel_sub_group_block_read8(
        (__global const uint *)(qkvg_in + (ulong)r * 8704ul + 4608ul + (ulong)qh * 128ul)
    );
    float8 g = as_float8(g_raw);
    float8 sig = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-g));
    float8 out_v = norm_o * sig;

    ulong out_off = (ulong)r * 4096ul + (ulong)qh * 128ul;
    if (out_is_f16 != 0u) {
        ushort8 out_h = as_ushort8(convert_half8(out_v));
        intel_sub_group_block_write_us8(attn_out_f16 + out_off, out_h);
    } else {
        intel_sub_group_block_write8(
            (__global uint *)(attn_out + out_off),
            as_uint8(out_v)
        );
    }
}
