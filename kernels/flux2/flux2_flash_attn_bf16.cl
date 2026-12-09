/* Clean-room MIT Intel Xe2-HPG (BMG-G31) BF16 FlashAttention-2 Prefill kernel (D = 128).
 *
 * Online-softmax FlashAttention supporting both:
 *   - Qwen3 causal + right-padding-masked GQA (`Hq=32, Hkv=8, valid_len=N`)
 *   - FLUX.2 bidirectional MHA (`Hq=24, Hkv=24, causal=0`)
 *   - Arbitrary Q/K/V/O row strides & column offsets (zero-copy for fused QKV and single-stream blocks)
 *
 * Each SIMD16 subgroup owns ONE (head h_q, query token q_idx):
 *   - Lane l in 0..15 holds 8 consecutive elements `[l*8 .. l*8+7]` of D=128 in FP32 registers.
 *   - `local = (16, 4, 1)` -> 4 query tokens per workgroup.
 *   - Launch grid: groups_x = ceil(seq_len / 4), groups_y = Hq, groups_z = 1.
 *
 * Descriptor (`__global const ulong *desc`, 10 x u64):
 *   desc[0]: Q_ptr (BF16)
 *   desc[1]: K_ptr (BF16)
 *   desc[2]: V_ptr (BF16)
 *   desc[3]: O_ptr (BF16)
 *   desc[4]: (ulong)seq_len | ((ulong)valid_kv_len << 32)
 *   desc[5]: (ulong)hq | ((ulong)hkv << 32)
 *   desc[6]: (ulong)q_stride | ((ulong)k_stride << 32)
 *   desc[7]: (ulong)v_stride | ((ulong)o_stride << 32)
 *   desc[8]: (ulong)q_col_off | ((ulong)k_col_off << 32)
 *   desc[9]: (ulong)v_col_off | ((ulong)o_col_off << 32)
 *   desc[10]: (ulong)flags    (bit 0: 1 = causal, 0 = bidirectional)
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void flux2_flash_attn_bf16(
    __global const ulong * restrict desc
) {
    __global const ushort *Q = (__global const ushort *)desc[0];
    __global const ushort *K = (__global const ushort *)desc[1];
    __global const ushort *V = (__global const ushort *)desc[2];
    __global ushort *O       = (__global ushort *)desc[3];

    uint seq_len      = (uint)(desc[4] & 0xFFFFFFFFul);
    uint valid_kv_len = (uint)(desc[4] >> 32);
    uint hq           = (uint)(desc[5] & 0xFFFFFFFFul);
    uint hkv          = (uint)(desc[5] >> 32);
    uint q_stride     = (uint)(desc[6] & 0xFFFFFFFFul);
    uint k_stride     = (uint)(desc[6] >> 32);
    uint v_stride     = (uint)(desc[7] & 0xFFFFFFFFul);
    uint o_stride     = (uint)(desc[7] >> 32);
    uint q_col_off    = (uint)(desc[8] & 0xFFFFFFFFul);
    uint k_col_off    = (uint)(desc[8] >> 32);
    uint v_col_off    = (uint)(desc[9] & 0xFFFFFFFFul);
    uint o_col_off    = (uint)(desc[9] >> 32);
    uint flags        = (uint)(desc[10] & 0xFFFFFFFFul);

    uint sg    = get_sub_group_id();
    uint lane  = get_sub_group_local_id();
    uint q_idx = get_group_id(0) * 4u + sg;
    uint head  = get_group_id(1);
    if (q_idx >= seq_len || head >= hq) {
        return;
    }

    uint kv_head = (head * hkv) / hq;
    uint causal  = flags & 1u;
    uint kv_end  = causal ? min(q_idx + 1u, valid_kv_len) : valid_kv_len;

    const float scale = 0.08838834764831845f; // 1.0 / sqrt(128.0)

    long q_base = (long)q_idx * (long)q_stride + (long)q_col_off + (long)head * 128L + (long)(lane * 8u);
    float8 qv;
    {
        ushort8 qr = vload8(0, Q + q_base);
        qv = (float8)(
            bf16_to_f32(qr.s0), bf16_to_f32(qr.s1), bf16_to_f32(qr.s2), bf16_to_f32(qr.s3),
            bf16_to_f32(qr.s4), bf16_to_f32(qr.s5), bf16_to_f32(qr.s6), bf16_to_f32(qr.s7)
        ) * scale;
    }

    float m_run = -1.0e30f;
    float l_run = 0.0f;
    float8 acc  = (float8)(0.0f);

    long k_head_off = (long)k_col_off + (long)kv_head * 128L + (long)(lane * 8u);
    long v_head_off = (long)v_col_off + (long)kv_head * 128L + (long)(lane * 8u);

    __attribute__((opencl_unroll_hint(1)))
    for (uint k = 0u; k < kv_end; ++k) {
        ushort8 kr = vload8(0, K + (long)k * (long)k_stride + k_head_off);
        float8 kv = (float8)(
            bf16_to_f32(kr.s0), bf16_to_f32(kr.s1), bf16_to_f32(kr.s2), bf16_to_f32(kr.s3),
            bf16_to_f32(kr.s4), bf16_to_f32(kr.s5), bf16_to_f32(kr.s6), bf16_to_f32(kr.s7)
        );
        float partial =
            qv.s0 * kv.s0 + qv.s1 * kv.s1 + qv.s2 * kv.s2 + qv.s3 * kv.s3 +
            qv.s4 * kv.s4 + qv.s5 * kv.s5 + qv.s6 * kv.s6 + qv.s7 * kv.s7;
        float score = sub_group_reduce_add(partial);

        float m_new = fmax(m_run, score);
        float alpha = exp(m_run - m_new);
        float p     = exp(score - m_new);
        l_run = l_run * alpha + p;

        ushort8 vr = vload8(0, V + (long)k * (long)v_stride + v_head_off);
        float8 vv = (float8)(
            bf16_to_f32(vr.s0), bf16_to_f32(vr.s1), bf16_to_f32(vr.s2), bf16_to_f32(vr.s3),
            bf16_to_f32(vr.s4), bf16_to_f32(vr.s5), bf16_to_f32(vr.s6), bf16_to_f32(vr.s7)
        );
        acc = acc * alpha + vv * p;
        m_run = m_new;
    }

    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    acc *= inv_l;

    long o_base = (long)q_idx * (long)o_stride + (long)o_col_off + (long)head * 128L + (long)(lane * 8u);
    ushort8 out_v = (ushort8)(
        f32_to_bf16(acc.s0), f32_to_bf16(acc.s1), f32_to_bf16(acc.s2), f32_to_bf16(acc.s3),
        f32_to_bf16(acc.s4), f32_to_bf16(acc.s5), f32_to_bf16(acc.s6), f32_to_bf16(acc.s7)
    );
    vstore8(out_v, 0, O + o_base);
}
