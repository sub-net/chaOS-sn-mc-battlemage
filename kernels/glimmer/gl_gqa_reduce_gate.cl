/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 8-SG Multi-Row Split-K GQA Reduce + Fused Gate + FP16 Out.
 *
 * Packs 8 Q-heads per WG (`local = (128, 1, 1)` -> `64` WGs = 1 single wave on B70 instead of `512` 1-SG WGs!).
 * Reduces `n_splits` partials from `gl_gqa_splitk_part.cl`, `gl_gqa_m16_xmx.cl`, or `gl_df_window_gqa.cl`
 * and optionally multiplies by `sigmoid(qkvg[r, 4608 + qh*128 + d])` (skipped when bit 30 `no_gate` is set).
 *
 * Launch grid: groups_x = 4 (32 Q-heads / 8), groups_y = B, groups_z = 1, local = (128, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 4 x u64):
 *   desc[0]: attn_out_ptr (float [B, 4096] or ushort [B, 4096] if out_is_f16)
 *   desc[1]: part_in_ptr  (float)
 *   desc[2]: qkvg_in_ptr  (float [B, 8704], ignored if no_gate)
 *   desc[3]: (ulong)(n_splits | (no_gate << 30) | (out_is_f16 << 31)) | ((ulong)B << 32)  (B == 0 -> B = 1)
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_gqa_reduce_gate(
    __global const ulong * restrict desc
) {
    __global float *attn_out        = (__global float *)desc[0];
    __global ushort *attn_out_f16   = (__global ushort *)desc[0];
    __global const float *part_in   = (__global const float *)desc[1];
    __global const float *qkvg_in   = (__global const float *)desc[2];
    uint flags                      = (uint)(desc[3] & 0xFFFFFFFFul);
    uint B_raw                      = (uint)(desc[3] >> 32);
    uint n_splits                   = flags & 0x3FFFFFFFu;
    uint no_gate                    = (flags >> 30) & 1u;
    uint out_is_f16                 = flags >> 31;
    uint B                          = (B_raw > 0u) ? B_raw : 1u;

    uint qh = get_group_id(0) * 8u + get_sub_group_id(); // 0..31
    uint r  = get_group_id(1);
    if (qh >= 32u || r >= B) return;

    ulong ms_base = (ulong)n_splits * (ulong)B * 32ul * 128ul;
    float m_global = -1.0e30f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint sp = 0u; sp < n_splits; ++sp) {
        ulong idx = ((ulong)sp * (ulong)B + (ulong)r) * 32ul + (ulong)qh;
        float l_sp = part_in[ms_base + idx * 2ul + 1ul];
        if (l_sp > 0.0f) {
            m_global = fmax(m_global, part_in[ms_base + idx * 2ul + 0ul]);
        }
    }

    float l_global = 0.0f;
    float8 o_acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint sp = 0u; sp < n_splits; ++sp) {
        ulong idx = ((ulong)sp * (ulong)B + (ulong)r) * 32ul + (ulong)qh;
        float l_sp = part_in[ms_base + idx * 2ul + 1ul];
        if (l_sp > 0.0f) {
            float m_sp = part_in[ms_base + idx * 2ul + 0ul];
            float w = native_exp2(m_sp - m_global);
            l_global += l_sp * w;
            uint8 raw = intel_sub_group_block_read8((__global const uint *)(part_in + idx * 128ul));
            o_acc = fma((float8)(w), as_float8(raw), o_acc);
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float8 norm_o = o_acc * inv_l;

    float8 out_v = norm_o;
    if (no_gate == 0u) {
        uint8 g_raw = intel_sub_group_block_read8(
            (__global const uint *)(qkvg_in + (ulong)r * 8704ul + 4608ul + (ulong)qh * 128ul)
        );
        float8 g = as_float8(g_raw);
        float8 sig = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-g));
        out_v = norm_o * sig;
    }

    ulong out_off = (ulong)r * 4096ul + (ulong)qh * 128ul;
    if (out_is_f16 != 0u) {
        intel_sub_group_block_write_us8(attn_out_f16 + out_off, as_ushort8(convert_half8(out_v)));
    } else {
        intel_sub_group_block_write8((__global uint *)(attn_out + out_off), as_uint8(out_v));
    }
}
