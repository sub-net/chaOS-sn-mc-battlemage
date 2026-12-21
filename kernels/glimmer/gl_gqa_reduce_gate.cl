/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Split-K GQA Reduce + Fused Sigmoid Gate Multiply.
 *
 * Reduces `n_splits` partials from `gl_gqa_splitk_part.cl` and multiplies by
 * `sigmoid(qkvg[4096 + 512 + qh*128 + d])` -> writes FP32 `attn_out[qh, 0..127]`.
 *
 * Launch grid: groups_x = 32, groups_y = 1, groups_z = 1, local = (16, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 4 x u64):
 *   desc[0]: attn_out_ptr (float [1, 4096])
 *   desc[1]: part_in_ptr  (float)
 *   desc[2]: qkvg_in_ptr  (float [1, 8704])
 *   desc[3]: (ulong)n_splits
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gl_gqa_reduce_gate(
    __global const ulong * restrict desc
) {
    __global float *attn_out        = (__global float *)desc[0];
    __global const float *part_in   = (__global const float *)desc[1];
    __global const float *qkvg_in   = (__global const float *)desc[2];
    uint n_splits                   = (uint)(desc[3] & 0xFFFFFFFFul);

    uint qh = get_group_id(0);
    if (qh >= 32u) return;

    ulong ms_base = (ulong)n_splits * 32ul * 128ul;
    float m_global = -1.0e30f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint sp = 0u; sp < n_splits; ++sp) {
        ulong idx = (ulong)sp * 32ul + (ulong)qh;
        float l_sp = part_in[ms_base + idx * 2ul + 1ul];
        if (l_sp > 0.0f) {
            m_global = fmax(m_global, part_in[ms_base + idx * 2ul + 0ul]);
        }
    }

    float l_global = 0.0f;
    float8 o_acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint sp = 0u; sp < n_splits; ++sp) {
        ulong idx = (ulong)sp * 32ul + (ulong)qh;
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

    // Fused sigmoid(gate) multiply (`gate` starts at offset 4096 + 512 = 4608 in QKVG).
    uint8 g_raw = intel_sub_group_block_read8((__global const uint *)(qkvg_in + 4608ul + (ulong)qh * 128ul));
    float8 g = as_float8(g_raw);
    float8 sig = (float8)(1.0f) / ((float8)(1.0f) + native_exp(-g));
    float8 out_v = norm_o * sig;

    intel_sub_group_block_write8((__global uint *)(attn_out + (ulong)qh * 128ul), as_uint8(out_v));
}
