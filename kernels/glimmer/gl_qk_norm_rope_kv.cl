/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 1-Barrier Register-RoPE QK RMSNorm + BF16 KV Write + Overlapped Gate Reduce.
 *
 * Splits the 8 SIMD16 subgroups (`local = (128, 1, 1)`):
 *   - `sg 0..3`: owns `(d0, d0 + 64)` of Q (or K) -> in-register NeoX RoPE with ZERO `s_vec` SLM,
 *     1 barrier total (instead of 2), and 2x fewer `native_exp/sin/cos` transcendentals!
 *   - `sg 4..7`: concurrently reduces Gate (when `sk > 1`) or V `(d0, d0 + 64)` in parallel with Q/K!
 *
 * Launch grid: groups_x = 34 ALWAYS, groups_y = B, groups_z = 1, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 6..8 x u64): unchanged ABI.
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
    uint flags                     = (uint)(desc[3] >> 32);
    uint is_swa                    = flags & 1u;
    uint has_tree_depth            = (flags >> 1) & 1u;
    uint swa_window                = (uint)(desc[4] & 0xFFFFFFFFul);
    float rope_inv_step            = as_float((uint)(desc[4] >> 32));
    float eps                      = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    uint split_k                   = (uint)(desc[5] >> 32);
    uint sk                        = (split_k > 1u) ? split_k : 1u;
    ulong sk_stride                = (sk > 1u) ? desc[6] : 0ul;
    __global const uint *tdepth    = (has_tree_depth != 0u) ? (__global const uint *)desc[7] : 0;

    uint h      = get_group_id(0);
    uint r      = get_group_id(1);
    uint sg     = get_sub_group_id();       // 0..7
    uint lane   = get_sub_group_local_id(); // 0..15
    uint half_d = (sg & 3u) * 16u + lane;   // 0..63
    uint d0     = half_d;
    uint d1     = half_d + 64u;

    uint kv_pos   = base_pos + r;
    uint rope_pos = (has_tree_depth != 0u) ? (base_pos + tdepth[r]) : kv_pos;
    __global float *row_in = qkvg_inout + (ulong)r * 8704ul;

    __local float s_sg[8];

    if (h < 32u) {
        float q0 = 0.0f, q1 = 0.0f;
        if (sg < 4u) {
            ulong off0 = (ulong)(h * 128u + d0);
            ulong off1 = (ulong)(h * 128u + d1);
            q0 = row_in[off0];
            q1 = row_in[off1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row_in + (ulong)s * sk_stride;
                q0 += rs[off0];
                q1 += rs[off1];
            }
            float sq0 = sub_group_reduce_add(q0 * q0);
            float sq1 = sub_group_reduce_add(q1 * q1);
            if (lane == 0u) {
                s_sg[sg]      = sq0;
                s_sg[sg + 4u] = sq1;
            }
        } else if (sk > 1u) {
            ulong goff0 = 4608ul + (ulong)(h * 128u + d0);
            ulong goff1 = 4608ul + (ulong)(h * 128u + d1);
            float g0 = row_in[goff0];
            float g1 = row_in[goff1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row_in + (ulong)s * sk_stride;
                g0 += rs[goff0];
                g1 += rs[goff1];
            }
            row_in[goff0] = g0;
            row_in[goff1] = g1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < 4u) {
            float tot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]
                      + s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];
            float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
            float x0 = q0 * inv;
            float x1 = q1 * inv;
            if (is_swa != 0u) {
                float inv_freq = native_exp(-(float)(2u * half_d) * rope_inv_step);
                float turns = (float)rope_pos * inv_freq * 0.15915494309189533577f;
                float ang = (turns - rint(turns)) * 6.2831853071795864769f;
                float sn = native_sin(ang);
                float cs = native_cos(ang);
                float r0 = x0 * cs - x1 * sn;
                float r1 = x1 * cs + x0 * sn;
                x0 = r0;
                x1 = r1;
            }
            ulong qbase = (ulong)r * 4096ul + (ulong)(h * 128u);
            q_rot_out[qbase + (ulong)d0] = x0;
            q_rot_out[qbase + (ulong)d1] = x1;
        }
    } else if (h < 34u) {
        uint kvh = h - 32u; // 0..1
        uint ring_mask = (swa_window << 1) - 1u;
        uint cache_pos = (is_swa != 0u) ? (kv_pos & ring_mask) : kv_pos;
        __global ushort *kv_dst = kv_layer + (ulong)cache_pos * 512ul;

        float k0 = 0.0f, k1 = 0.0f;
        if (sg < 4u) {
            ulong koff0 = 4096ul + (ulong)(kvh * 128u + d0);
            ulong koff1 = 4096ul + (ulong)(kvh * 128u + d1);
            k0 = row_in[koff0];
            k1 = row_in[koff1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row_in + (ulong)s * sk_stride;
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
            ulong voff0 = 4096ul + 256ul + (ulong)(kvh * 128u + d0);
            ulong voff1 = 4096ul + 256ul + (ulong)(kvh * 128u + d1);
            float v0 = row_in[voff0];
            float v1 = row_in[voff1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row_in + (ulong)s * sk_stride;
                v0 += rs[voff0];
                v1 += rs[voff1];
            }
            kv_dst[256u + kvh * 128u + d0] = f32_to_bf16(v0);
            kv_dst[256u + kvh * 128u + d1] = f32_to_bf16(v1);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (sg < 4u) {
            float tot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]
                      + s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7];
            float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
            float x0 = k0 * inv;
            float x1 = k1 * inv;
            if (is_swa != 0u) {
                float inv_freq = native_exp(-(float)(2u * half_d) * rope_inv_step);
                float turns = (float)rope_pos * inv_freq * 0.15915494309189533577f;
                float ang = (turns - rint(turns)) * 6.2831853071795864769f;
                float sn = native_sin(ang);
                float cs = native_cos(ang);
                float r0 = x0 * cs - x1 * sn;
                float r1 = x1 * cs + x0 * sn;
                x0 = r0;
                x1 = r1;
            }
            kv_dst[kvh * 128u + d0] = f32_to_bf16(x0);
            kv_dst[kvh * 128u + d1] = f32_to_bf16(x1);
        }
    }
}
