/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G21 / BMG-G31) Split-K GQA FlashAttention-2 Decode (Part 1).
 *
 * Splits the KV sequence `T` across `n_splits` workgroups while packing 8 SIMD16 subgroups per
 * workgroup (`local = (128, 1, 1)`) so all 8 query heads in a GQA group share K/V in L1/L2 and
 * saturate all 20 Xe2-cores on Arc Pro B60 (1,280 128-GRF threads) and 32 Xe2-cores on B70.
 *
 * Partial buffer layout (`Part`, 64-byte aligned FP32):
 *   - `Part_O`  at `[0 .. n_splits * Hq * 128)`: unnormalized `O_part[sp, hq, 0..127]`
 *   - `Part_MS` at `[n_splits * Hq * 128 .. )`: `(m_max, l_sum)` pairs `[sp, hq, 2]`
 *
 * Constraints:
 *   - 128 GRF mode, 0 B SLM, 0 barriers, 0 B register spills, 32 B inline payload (0 implicit args).
 *   - D = 128, Hq divisible by Hkv.
 *   - Launch grid: groups_x = n_splits * ceil(Hq / 8), groups_y = 1, groups_z = 1, local = (128, 1, 1).
 *   - `dims`      = T | (Hq << 16) | (Hkv << 24).
 *   - `split_cfg` = n_splits | (head_groups << 16).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void flash_attn_splitk_part(
    __global const ushort * restrict Q,
    __global const ushort * restrict KV,
    __global float *        restrict Part,
    uint dims,
    uint split_cfg
) {
    uint T        = dims & 0xFFFFu;
    uint Hq       = (dims >> 16) & 0xFFu;
    uint Hkv      = (dims >> 24) & 0xFFu;
    uint n_splits = split_cfg & 0xFFFFu;

    uint wg = get_group_id(0);
    uint sp = wg % n_splits;
    uint hg = wg / n_splits;
    uint sg = get_sub_group_id(); // 0..7
    uint hq = hg * 8u + sg;
    if (hq >= Hq) return;

    uint gqa = Hq / Hkv;
    uint hkv = hq / gqa;

    // Deterministic partition boundaries depending ONLY on (T, n_splits, sp) for M-invariance.
    uint chunk   = (T + n_splits - 1u) / n_splits;
    uint t_start = sp * chunk;
    uint t_end   = min(t_start + chunk, T);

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
    for (uint t = t_start; t < t_end; ++t) {
        ulong off = (ulong)t * kv_head_stride;
        ushort8 k_raw = intel_sub_group_block_read_us8(K_base + off);
        float8 k_reg = convert_float8(as_half8(k_raw));

        float8 prod = q_reg * k_reg;
        float partial = (prod.s0 + prod.s1) + (prod.s2 + prod.s3)
                      + (prod.s4 + prod.s5) + (prod.s6 + prod.s7);
        float sc = sub_group_reduce_add(partial);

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

        ushort8 v_raw = intel_sub_group_block_read_us8(V_base + off);
        float8 v_reg = convert_float8(as_half8(v_raw));
        o_reg = fma((float8)(p_wt), v_reg, o_reg);
    }

    ulong idx = (ulong)sp * (ulong)Hq + (ulong)hq;
    __global uint *part_o_u32 = (__global uint *)(Part + idx * 128ul);
    intel_sub_group_block_write8(part_o_u32, as_uint8(o_reg));

    if (get_sub_group_local_id() == 0u) {
        ulong ms_base = (ulong)n_splits * (ulong)Hq * 128ul;
        Part[ms_base + idx * 2ul + 0ul] = m_max;
        Part[ms_base + idx * 2ul + 1ul] = l_sum;
    }
}
