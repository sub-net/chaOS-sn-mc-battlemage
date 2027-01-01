/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) GQA FlashAttention-2 Decode kernel (Milestone 4).
 *
 * Computes single-token Grouped-Query Attention (D = 128) using online softmax with
 * `sc > m_max` exp2 skip and 256-byte coalesced subgroup block IO (`block_read_us8`):
 *   O[hq, :] = softmax(Q[hq, :] @ K[0..T, hkv, :]^T / sqrt(128)) @ V[0..T, hkv, :]
 *   where hkv = hq / (Hq / Hkv).
 *
 * Combined KV buffer layout (`KV`, FP16):
 *   - K cache at `[0 .. T * Hkv * 128)` as `[T, Hkv, 128]`
 *   - V cache at `[T * Hkv * 128 .. 2 * T * Hkv * 128)` as `[T, Hkv, 128]`
 *
 * Constraints:
 *   - 128 GRF mode, 0 B SLM, 0 barriers, 0 B register spills, 32 B inline payload.
 *   - D = 128, Hq divisible by Hkv.
 *   - Launch grid: groups_x = Hq, groups_y = 1, groups_z = 1, local = (16, 1, 1).
 *   - `dims` = T | (Hq << 16) | (Hkv << 24).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void flash_attn_decode(
    __global const ushort * restrict Q,
    __global const ushort * restrict KV,
    __global ushort *       restrict O,
    uint dims
) {
    uint T   = dims & 0xFFFFu;
    uint Hq  = (dims >> 16) & 0xFFu;
    uint Hkv = (dims >> 24) & 0xFFu;

    uint hq  = get_group_id(0);
    if (hq >= Hq) return;

    uint gqa = Hq / Hkv;
    uint hkv = hq / gqa;

    // Load Q[hq, 0..127] (8 FP16 values per SIMD16 lane = 128 dims) and pre-scale by log2(e)/sqrt(128).
    ushort8 q_raw = intel_sub_group_block_read_us8(Q + (ulong)hq * 128ul);
    const float scale_log2e = 0.0883883476f * 1.4426950409f; // (1 / sqrt(128)) * log2(e)
    float8 q_reg = convert_float8(as_half8(q_raw)) * scale_log2e;

    ulong kv_head_stride = (ulong)Hkv * 128ul;
    __global const ushort *K_base = KV + (ulong)hkv * 128ul;
    __global const ushort *V_base = KV + (ulong)T * kv_head_stride + (ulong)hkv * 128ul;

    float m_max = -1.0e30f;
    float l_sum = 0.0f;
    float8 o_reg = (float8)(0.0f);

    __attribute__((opencl_unroll_hint(1)))
    for (uint t = 0u; t < T; ++t) {
        ulong off = (ulong)t * kv_head_stride;
        ushort8 k_raw = intel_sub_group_block_read_us8(K_base + off);
        float8 k_reg = convert_float8(as_half8(k_raw));

        float8 prod = q_reg * k_reg;
        float partial = (prod.s0 + prod.s1) + (prod.s2 + prod.s3)
                      + (prod.s4 + prod.s5) + (prod.s6 + prod.s7);
        float sc = sub_group_reduce_add(partial);

        float p_wt;
        if (sc > m_max) {
            float corr = native_exp2(m_max - sc);
            l_sum = l_sum * corr + 1.0f;
            o_reg *= corr;
            m_max = sc;
            p_wt = 1.0f;
        } else {
            p_wt = native_exp2(sc - m_max);
            l_sum += p_wt;
        }

        ushort8 v_raw = intel_sub_group_block_read_us8(V_base + off);
        float8 v_reg = convert_float8(as_half8(v_raw));
        o_reg = fma((float8)(p_wt), v_reg, o_reg);
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    ushort8 o_out = as_ushort8(convert_half8(o_reg * inv_l));
    intel_sub_group_block_write_us8(O + (ulong)hq * 128ul, o_out);
}
