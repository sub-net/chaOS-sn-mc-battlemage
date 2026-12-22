/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 QK RMSNorm + NeoX RoPE + BF16 KV Ring + Split-K Reduce.
 *
 * `commit_only == 1`: projects K[8, 128] + V[8, 128] (stride 2048) -> lossless BF16 ring
 *                     `ring_layer[pos & 2047, 0..2048)` (`K[1024] | V[1024]`, 4,096 B/row = 8 MiB/layer).
 *                     Launch `groups_x = 8` (0..7 = KV heads, zero idle WGs!).
 * `commit_only == 0`: projects Q[32, 128], K[8, 128], V[8, 128] (stride 6144) for draft block
 *                     into FP32 `DF_Q_ROT[16, 4096]`, `DF_K_BLK[16, 1024]`, `DF_V_BLK[16, 1024]`.
 *                     Launch `groups_x = 40` (0..31 = Q, 32..39 = KV).
 * Optional `split_k > 1` (high 32b of `desc[9]`): sums `split_k` partials in `qkv_in` (`stride = desc[10]`).
 *
 * Launch grid: groups_x = (commit_only ? 8 : 40), groups_y = B, groups_z = 1, local = (128, 1, 1).
 */

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_df_qk_rope_ring(
    __global const ulong * restrict desc
) {
    __global float *q_rot_out      = (__global float *)desc[0];
    __global float *k_blk_out      = (__global float *)desc[1];
    __global float *v_blk_out      = (__global float *)desc[2];
    __global ushort *ring_layer    = (__global ushort *)desc[3];
    __global const float *qkv_in   = (__global const float *)desc[4];
    __global const float *q_norm_w = (__global const float *)desc[5];
    __global const float *k_norm_w = (__global const float *)desc[6];
    uint base_pos                  = (uint)(desc[7] & 0xFFFFFFFFul);
    uint commit_only               = (uint)(desc[7] >> 32);
    uint qkv_stride                = (uint)(desc[8] & 0xFFFFFFFFul);
    float rope_inv_step            = as_float((uint)(desc[8] >> 32));
    float eps                      = as_float((uint)(desc[9] & 0xFFFFFFFFul));
    uint split_k                   = (uint)(desc[9] >> 32);
    uint sk                        = (split_k > 1u) ? split_k : 1u;
    ulong sk_stride                = (sk > 1u) ? desc[10] : 0ul;

    uint h    = get_group_id(0);
    uint r    = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint d    = sg * 16u + lane;          // 0..127
    uint pos  = base_pos + r;

    __global const float *row = qkv_in + (ulong)r * (ulong)qkv_stride;
    __local float s_vec[128];
    __local float s_sg[8];

    uint half_d = d & 63u;
    float inv_freq = native_exp(-(float)(2u * half_d) * rope_inv_step);
    float turns    = (float)pos * inv_freq * 0.15915494309189533577f;
    float angle    = (turns - rint(turns)) * 6.2831853071795864769f;
    float cs       = native_cos(angle);
    float sn       = native_sin(angle);

    if (commit_only == 0u && h < 32u) {
        ulong off = (ulong)(h * 128u + d);
        float val = row[off];
        for (uint s = 1u; s < sk; ++s) {
            val += row[(ulong)s * sk_stride + off];
        }
        float sg_s = sub_group_reduce_add(val * val);
        if (lane == 0u) s_sg[sg] = sg_s;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u) {
            float v = (lane < 8u) ? s_sg[lane] : 0.0f;
            float tot = sub_group_reduce_add(v);
            if (lane == 0u) s_sg[0] = rsqrt(tot * (1.0f / 128.0f) + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        s_vec[d] = val * s_sg[0] * q_norm_w[d];
        barrier(CLK_LOCAL_MEM_FENCE);
        float x0 = s_vec[half_d];
        float x1 = s_vec[half_d + 64u];
        q_rot_out[(ulong)r * 4096ul + (ulong)(h * 128u + d)] =
            (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
    } else {
        uint kvh   = (commit_only != 0u) ? h : (h - 32u); // 0..7
        ulong koff = (ulong)((commit_only != 0u) ? (kvh * 128u + d) : (4096u + kvh * 128u + d));
        ulong voff = (ulong)((commit_only != 0u) ? (1024u + kvh * 128u + d) : (5120u + kvh * 128u + d));
        float kval = row[koff];
        float vval = row[voff];
        for (uint s = 1u; s < sk; ++s) {
            kval += row[(ulong)s * sk_stride + koff];
            vval += row[(ulong)s * sk_stride + voff];
        }
        float sg_s = sub_group_reduce_add(kval * kval);
        if (lane == 0u) s_sg[sg] = sg_s;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u) {
            float v = (lane < 8u) ? s_sg[lane] : 0.0f;
            float tot = sub_group_reduce_add(v);
            if (lane == 0u) s_sg[0] = rsqrt(tot * (1.0f / 128.0f) + eps);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        s_vec[d] = kval * s_sg[0] * k_norm_w[d];
        barrier(CLK_LOCAL_MEM_FENCE);
        float x0 = s_vec[half_d];
        float x1 = s_vec[half_d + 64u];
        float k_rot = (d < 64u) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);

        if (commit_only == 0u) {
            k_blk_out[(ulong)r * 1024ul + (ulong)(kvh * 128u + d)] = k_rot;
            v_blk_out[(ulong)r * 1024ul + (ulong)(kvh * 128u + d)] = vval;
        } else {
            uint cpos = pos & 4095u;
            __global ushort *dst = ring_layer + (ulong)cpos * 2048ul;
            dst[kvh * 128u + d]         = f32_to_bf16(k_rot);
            dst[1024u + kvh * 128u + d] = f32_to_bf16(vval);
        }
    }
}
