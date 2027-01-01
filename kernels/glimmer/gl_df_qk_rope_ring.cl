/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 1-Barrier Register-RoPE DFlash-2 QK RMSNorm + BF16 KV Ring.
 *
 * Cuts WG barriers 3 -> 1, eliminates `s_vec[128]` SLM (`544 B -> 32 B`), halves RoPE transcendentals
 * (`sg 0..3` own `(d0, d0 + 64)` of Q or K), and overlaps V reduction/write on `sg 4..7`!
 *
 * Launch grid: groups_x = (commit_only ? 8 : 40), groups_y = B, groups_z = 1, local = (128, 1, 1).
 * Descriptor: unchanged ABI.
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

    uint h      = get_group_id(0);
    uint r      = get_group_id(1);
    uint sg     = get_sub_group_id();       // 0..7
    uint lane   = get_sub_group_local_id(); // 0..15
    uint half_d = (sg & 3u) * 16u + lane;   // 0..63
    uint d0     = half_d;
    uint d1     = half_d + 64u;
    uint pos    = base_pos + r;

    __global const float *row = qkv_in + (ulong)r * (ulong)qkv_stride;
    __local float s_sg[8];

    if (commit_only == 0u && h < 32u) {
        float q0 = 0.0f, q1 = 0.0f;
        if (sg < 4u) {
            ulong off0 = (ulong)(h * 128u + d0);
            ulong off1 = (ulong)(h * 128u + d1);
            q0 = row[off0];
            q1 = row[off1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row + (ulong)s * sk_stride;
                q0 += rs[off0];
                q1 += rs[off1];
            }
            float sq0 = sub_group_reduce_add(q0 * q0);
            float sq1 = sub_group_reduce_add(q1 * q1);
            if (lane == 0u) {
                s_sg[sg]      = sq0;
                s_sg[sg + 4u] = sq1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < 4u) {
            float v = (lane < 8u) ? s_sg[lane] : 0.0f;
            float inv = rsqrt(sub_group_reduce_add(v) * (1.0f / 128.0f) + eps);
            float x0 = q0 * inv * q_norm_w[d0];
            float x1 = q1 * inv * q_norm_w[d1];
            float inv_freq = native_exp(-(float)(2u * half_d) * rope_inv_step);
            float turns    = (float)pos * inv_freq * 0.15915494309189533577f;
            float angle    = (turns - rint(turns)) * 6.2831853071795864769f;
            float cs       = native_cos(angle);
            float sn       = native_sin(angle);
            ulong qbase = (ulong)r * 4096ul + (ulong)(h * 128u);
            q_rot_out[qbase + (ulong)d0] = x0 * cs - x1 * sn;
            q_rot_out[qbase + (ulong)d1] = x1 * cs + x0 * sn;
        }
    } else {
        uint kvh = (commit_only != 0u) ? h : (h - 32u); // 0..7
        float k0 = 0.0f, k1 = 0.0f;
        if (sg < 4u) {
            ulong kbase = (ulong)((commit_only != 0u) ? (kvh * 128u) : (4096u + kvh * 128u));
            ulong koff0 = kbase + (ulong)d0;
            ulong koff1 = kbase + (ulong)d1;
            k0 = row[koff0];
            k1 = row[koff1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row + (ulong)s * sk_stride;
                k0 += rs[koff0];
                k1 += rs[koff1];
            }
            float sq0 = sub_group_reduce_add(k0 * k0);
            float sq1 = sub_group_reduce_add(k1 * k1);
            if (lane == 0u) {
                s_sg[sg]      = sq0;
                s_sg[sg + 4u] = sq1;
            }
        } else {
            ulong vbase = (ulong)((commit_only != 0u) ? (1024u + kvh * 128u) : (5120u + kvh * 128u));
            ulong voff0 = vbase + (ulong)d0;
            ulong voff1 = vbase + (ulong)d1;
            float v0 = row[voff0];
            float v1 = row[voff1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row + (ulong)s * sk_stride;
                v0 += rs[voff0];
                v1 += rs[voff1];
            }
            if (commit_only == 0u) {
                ulong vb = (ulong)r * 1024ul + (ulong)(kvh * 128u);
                v_blk_out[vb + (ulong)d0] = v0;
                v_blk_out[vb + (ulong)d1] = v1;
            } else {
                uint cpos = pos & 4095u;
                __global ushort *dst = ring_layer + (ulong)cpos * 2048ul;
                dst[1024u + kvh * 128u + d0] = f32_to_bf16(v0);
                dst[1024u + kvh * 128u + d1] = f32_to_bf16(v1);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < 4u) {
            float v = (lane < 8u) ? s_sg[lane] : 0.0f;
            float inv = rsqrt(sub_group_reduce_add(v) * (1.0f / 128.0f) + eps);
            float x0 = k0 * inv * k_norm_w[d0];
            float x1 = k1 * inv * k_norm_w[d1];
            float inv_freq = native_exp(-(float)(2u * half_d) * rope_inv_step);
            float turns    = (float)pos * inv_freq * 0.15915494309189533577f;
            float angle    = (turns - rint(turns)) * 6.2831853071795864769f;
            float cs       = native_cos(angle);
            float sn       = native_sin(angle);
            float kr0 = x0 * cs - x1 * sn;
            float kr1 = x1 * cs + x0 * sn;
            if (commit_only == 0u) {
                ulong kb = (ulong)r * 1024ul + (ulong)(kvh * 128u);
                k_blk_out[kb + (ulong)d0] = kr0;
                k_blk_out[kb + (ulong)d1] = kr1;
            } else {
                uint cpos = pos & 4095u;
                __global ushort *dst = ring_layer + (ulong)cpos * 2048ul;
                dst[kvh * 128u + d0] = f32_to_bf16(kr0);
                dst[kvh * 128u + d1] = f32_to_bf16(kr1);
            }
        }
    }
}
