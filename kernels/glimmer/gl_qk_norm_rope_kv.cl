/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) QK Scaleless RMSNorm + NeoX RoPE + BF16 KV Write.
 *
 * Matches Meta Muse-Glimmer 1.5 (`Q=32, KV=2, D=128, QKVG=8704, SWA=2048, theta=500,000`):
 *   - Groups 0..31: scaleless RMSNorm (`eps = 1e-5`) + NeoX half-split RoPE (if `is_swa != 0`) -> `q_rot`
 *   - Groups 32..33: scaleless RMSNorm + NeoX RoPE (if `is_swa != 0`) on K, stores lossless BF16
 *     `(K[256], V[256])` (`1024 B/row`) at `cache_pos = is_swa ? ((pos + r) & (swa_window - 1)) : (pos + r)`.
 *
 * Launch grid: groups_x = 34, groups_y = B, groups_z = 1, local = (128, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: q_rot_out_ptr  (float [B, 4096])
 *   desc[1]: kv_layer_ptr   (ushort [kv_rows, 512], BF16 K[256] + V[256])
 *   desc[2]: qkvg_in_ptr    (float [B, 8704])
 *   desc[3]: (ulong)pos | ((ulong)is_swa << 32)
 *   desc[4]: (ulong)swa_window | ((ulong)as_uint(rope_inv_step) << 32)
 *   desc[5]: (ulong)as_uint(eps)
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
    __global const float *qkvg_in  = (__global const float *)desc[2];
    uint base_pos                  = (uint)(desc[3] & 0xFFFFFFFFul);
    uint is_swa                    = (uint)(desc[3] >> 32);
    uint swa_window                = (uint)(desc[4] & 0xFFFFFFFFul);
    float rope_inv_step            = as_float((uint)(desc[4] >> 32));
    float eps                      = as_float((uint)(desc[5] & 0xFFFFFFFFul));

    uint h    = get_group_id(0);
    uint r    = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint d    = sg * 16u + lane;          // 0..127

    uint pos = base_pos + r;
    __global const float *row_in = qkvg_in + (ulong)r * 8704ul;

    __local float s_vec[128];
    __local float s_sg[8];

    if (h < 32u) {
        float val = row_in[h * 128u + d];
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
        float kval = row_in[4096u + kvh * 128u + d];
        float vval = row_in[4096u + 256u + kvh * 128u + d];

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
