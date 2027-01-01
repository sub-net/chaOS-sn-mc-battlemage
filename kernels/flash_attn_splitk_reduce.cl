/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G21 / BMG-G31) Split-K GQA FlashAttention-2 Reduce (Part 2).
 *
 * Reduces `n_splits` partial `(O_part, m_max, l_sum)` accumulators produced by
 * `flash_attn_splitk_part.cl` into final normalized FP16 output `O[Hq, 128]`.
 *
 * Constraints:
 *   - 128 GRF mode, 0 B SLM, 0 barriers, 0 B register spills, 20 B inline payload (0 implicit args).
 *   - Launch grid: groups_x = Hq, groups_y = 1, groups_z = 1, local = (16, 1, 1).
 *   - `dims` = Hq | (n_splits << 16).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void flash_attn_splitk_reduce(
    __global const float * restrict Part,
    __global ushort *      restrict O,
    uint dims
) {
    uint Hq       = dims & 0xFFFFu;
    uint n_splits = (dims >> 16) & 0xFFFFu;

    uint hq = get_group_id(0);
    if (hq >= Hq) return;

    ulong ms_base = (ulong)n_splits * (ulong)Hq * 128ul;

    float m_global = -1.0e30f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint sp = 0u; sp < n_splits; ++sp) {
        ulong idx = (ulong)sp * (ulong)Hq + (ulong)hq;
        float l_sp = Part[ms_base + idx * 2ul + 1ul];
        if (l_sp > 0.0f) {
            float m_sp = Part[ms_base + idx * 2ul + 0ul];
            m_global = fmax(m_global, m_sp);
        }
    }

    float l_global = 0.0f;
    float8 o_acc = (float8)(0.0f);
    __attribute__((opencl_unroll_hint(1)))
    for (uint sp = 0u; sp < n_splits; ++sp) {
        ulong idx = (ulong)sp * (ulong)Hq + (ulong)hq;
        float l_sp = Part[ms_base + idx * 2ul + 1ul];
        if (l_sp > 0.0f) {
            float m_sp = Part[ms_base + idx * 2ul + 0ul];
            float w = native_exp2(m_sp - m_global);
            l_global += l_sp * w;
            uint8 raw = intel_sub_group_block_read8((__global const uint *)(Part + idx * 128ul));
            o_acc = fma((float8)(w), as_float8(raw), o_acc);
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    ushort8 o_out = as_ushort8(convert_half8(o_acc * inv_l));
    intel_sub_group_block_write_us8(O + (ulong)hq * 128ul, o_out);
}
