/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) QK Scaleless RMSNorm + NeoX RoPE + BF16 KV Write + Optional Split-K QKVG Reduce.
 *
 * Matches Meta Muse-Glimmer 1.5 (`Q=32, KV=2, D=128, QKVG=8704, SWA=2048, theta=500,000`):
 *   - Groups 0..31: scaleless RMSNorm (`eps = 1e-5`) + NeoX half-split RoPE (if `is_swa != 0`) -> `q_rot`
 *   - Groups 32..33: scaleless RMSNorm + NeoX RoPE (if `is_swa != 0`) on K, stores lossless BF16
 *     `(K[256], V[256])` (`1024 B/row`) at `cache_pos = is_swa ? ((pos + r) & (swa_window - 1)) : (pos + r)`.
 *   - Optional `split_k > 1` (high 32b of `desc[5]`): reduces `split_k` partials in `qkvg_in` (`stride = desc[6]`),
 *     and Groups 34..65 reduce the `32` attention gate heads `G[4608..8704]` in-place into split 0!
 *
 * Launch grid: groups_x = (split_k > 1 ? 66 : 34), groups_y = B, groups_z = 1, local = (128, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 6 or 7 x u64):
 *   desc[0]: q_rot_out_ptr  (float [B, 4096])
 *   desc[1]: kv_layer_ptr   (ushort [kv_rows, 512], BF16 K[256] + V[256])
 *   desc[2]: qkvg_inout_ptr (float [split_k, B, 8704])
 *   desc[3]: (ulong)pos | ((ulong)is_swa << 32)
 *   desc[4]: (ulong)swa_window | ((ulong)as_uint(rope_inv_step) << 32)
 *   desc[5]: (ulong)as_uint(eps) | ((ulong)split_k << 32)
 *   desc[6]: split_stride_f32 (only read when split_k > 1; equals B * 8704)
 */

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_qk_norm_rope_kv(
    __global const ulong * restrict desc
) {
    __global float *q_rot_out      = (__global float *)desc[0];
    __global ushort *kv_layer      = (__global ushort *)desc[1];
    __global float *qkvg_inout     = (__global float *)desc[2];
    uint base_pos                  = (uint)(desc[3] & 0xFFFFFFFFul);
    uint is_swa                    = (uint)(desc[3] >> 32);
    uint swa_window                = (uint)(desc[4] & 0xFFFFFFFFul);
    float rope_inv_step            = as_float((uint)(desc[4] >> 32));
    float eps                      = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    uint split_k                   = (uint)(desc[5] >> 32);
    uint sk                        = (split_k > 1u) ? split_k : 1u;
    ulong sk_stride                = (sk > 1u) ? desc[6] : 0ul;

    uint h    = get_group_id(0);
    uint r    = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint d    = sg * 16u + lane;          // 0..127

    uint pos = base_pos + r;
    __global float *row_in = qkvg_inout + (ulong)r * 8704ul;

    if (h >= 34u) {
        // Reduce gate head `gh = h - 34` across `sk` splits back into split 0 in-place.
        uint gh = h - 34u;
        ulong off = 4608ul + (ulong)(gh * 128u + d);
        float gsum = row_in[off];
        for (uint s = 1u; s < sk; ++s) {
            gsum += row_in[(ulong)s * sk_stride + off];
        }
        row_in[off] = gsum;
        return;
    }

    __local float s_vec[128];
    __local float s_sg[8];

    if (h < 32u) {
        ulong off = (ulong)(h * 128u + d);
        float val = row_in[off];
        for (uint s = 1u; s < sk; ++s) {
            val += row_in[(ulong)s * sk_stride + off];
        }
        float sq = sub_group_reduce_add(val * val);
        if (lane == 0u) s_sg[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]
                  + s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];
        float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
        float qn = val * inv;
        s_vec[d] = qn;
        barrier(CLK_LOCAL_MEM_FENCE);

        float q_out = qn;
        if (is_swa != 0u) {
            uint half_d = d & 63u;
            float inv_freq = exp(-(float)(2u * half_d) * rope_inv_step);
            float ang = (float)pos * inv_freq;
            float sn = sin(ang);
            float cs = cos(ang);
            float x0 = s_vec[half_d];
            float x1 = s_vec[half_d + 64u];
            q_out = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
        q_rot_out[(ulong)r * 4096ul + (ulong)(h * 128u + d)] = q_out;
    } else {
        uint kvh = h - 32u; // 0..1
        ulong koff = 4096ul + (ulong)(kvh * 128u + d);
        ulong voff = 4096ul + 256ul + (ulong)(kvh * 128u + d);
        float kval = row_in[koff];
        float vval = row_in[voff];
        for (uint s = 1u; s < sk; ++s) {
            kval += row_in[(ulong)s * sk_stride + koff];
            vval += row_in[(ulong)s * sk_stride + voff];
        }

        float sq = sub_group_reduce_add(kval * kval);
        if (lane == 0u) s_sg[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]
                  + s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];
        float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
        float kn = kval * inv;
        s_vec[d] = kn;
        barrier(CLK_LOCAL_MEM_FENCE);

        float k_out = kn;
        if (is_swa != 0u) {
            uint half_d = d & 63u;
            float inv_freq = exp(-(float)(2u * half_d) * rope_inv_step);
            float ang = (float)pos * inv_freq;
            float sn = sin(ang);
            float cs = cos(ang);
            float x0 = s_vec[half_d];
            float x1 = s_vec[half_d + 64u];
            k_out = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }

        uint cache_pos = (is_swa != 0u) ? (pos & (swa_window - 1u)) : pos;
        __global ushort *kv_dst = kv_layer + (ulong)cache_pos * 512ul;
        kv_dst[kvh * 128u + d]        = f32_to_bf16(k_out);
        kv_dst[256u + kvh * 128u + d] = f32_to_bf16(vval);
    }
}
