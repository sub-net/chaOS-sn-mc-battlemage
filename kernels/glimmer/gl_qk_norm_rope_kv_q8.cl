/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 1-Barrier QK RMSNorm + Q8_0 Global KV Write + Overlapped Gate Reduce.
 *
 * Splits the 8 SIMD16 subgroups (`local = (128, 1, 1)`):
 *   - `h < 32`: `sg 0..3` reduces/normalizes Q `(d0, d0+64)` while `sg 4..7` reduces Gate concurrently!
 *   - `h = 32..33`: `sg 0..3` computes BOTH `sum(k^2)` and `max(|k|)` while `sg 4..7` computes `max(|v|)`;
 *     uses exact IEEE-754 identity `max(|k * inv|) == max(|k|) * inv` (`inv > 0`) to cut K+V barriers 2 -> 1!
 *
 * Launch grid: groups_x = 34, groups_y = B, groups_z = 1, local = (128, 1, 1).
 * Descriptor: unchanged ABI.
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_qk_norm_rope_kv_q8(
    __global const ulong * restrict desc
) {
    __global float *q_rot_out      = (__global float *)desc[0];
    __global char *kv_data         = (__global char *)desc[1];
    __global float *qkvg_inout     = (__global float *)desc[2];
    uint base_pos                  = (uint)(desc[3] & 0xFFFFFFFFul);
    uint max_seq_len               = (uint)(desc[4] & 0xFFFFFFFFul);
    float eps                      = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    uint split_k                   = (uint)(desc[5] >> 32);
    uint sk                        = (split_k > 1u) ? split_k : 1u;
    ulong sk_stride                = (sk > 1u) ? desc[6] : 0ul;

    uint h    = get_group_id(0);
    uint r    = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint d0   = (sg & 3u) * 16u + lane;   // 0..63
    uint d1   = d0 + 64u;                 // 64..127

    uint pos = base_pos + r;
    __global float *row_in = qkvg_inout + (ulong)r * 8704ul;

    __local float s_sg0[8];
    __local float s_sg1[8];
    __local float s_sg2[8];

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
                s_sg0[sg]      = sq0;
                s_sg0[sg + 4u] = sq1;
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
            float tot = s_sg0[0] + s_sg0[1] + s_sg0[2] + s_sg0[3]
                      + s_sg0[4] + s_sg0[5] + s_sg0[6] + s_sg0[7];
            float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
            ulong qbase = (ulong)r * 4096ul + (ulong)(h * 128u);
            q_rot_out[qbase + (ulong)d0] = q0 * inv;
            q_rot_out[qbase + (ulong)d1] = q1 * inv;
        }
    } else if (h < 34u) {
        uint kvh = h - 32u; // 0..1
        float a0 = 0.0f, a1 = 0.0f;
        if (sg < 4u) {
            ulong koff0 = 4096ul + (ulong)(kvh * 128u + d0);
            ulong koff1 = 4096ul + (ulong)(kvh * 128u + d1);
            a0 = row_in[koff0];
            a1 = row_in[koff1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row_in + (ulong)s * sk_stride;
                a0 += rs[koff0];
                a1 += rs[koff1];
            }
            float sq0 = sub_group_reduce_add(a0 * a0);
            float sq1 = sub_group_reduce_add(a1 * a1);
            float km0 = sub_group_reduce_max(fabs(a0));
            float km1 = sub_group_reduce_max(fabs(a1));
            if (lane == 0u) {
                s_sg0[sg]      = sq0;
                s_sg0[sg + 4u] = sq1;
                s_sg2[sg]      = km0;
                s_sg2[sg + 4u] = km1;
            }
        } else {
            ulong voff0 = 4096ul + 256ul + (ulong)(kvh * 128u + d0);
            ulong voff1 = 4096ul + 256ul + (ulong)(kvh * 128u + d1);
            a0 = row_in[voff0];
            a1 = row_in[voff1];
            __attribute__((opencl_unroll_hint(1)))
            for (uint s = 1u; s < sk; ++s) {
                __global const float *rs = row_in + (ulong)s * sk_stride;
                a0 += rs[voff0];
                a1 += rs[voff1];
            }
            float vm0 = sub_group_reduce_max(fabs(a0));
            float vm1 = sub_group_reduce_max(fabs(a1));
            if (lane == 0u) {
                s_sg1[sg - 4u] = vm0;
                s_sg1[sg]      = vm1;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        __global char *kv_dst = kv_data + (ulong)pos * 512ul;
        __global float *kv_scales = (__global float *)(kv_data + (ulong)max_seq_len * 512ul);

        if (sg < 4u) {
            float tot = s_sg0[0] + s_sg0[1] + s_sg0[2] + s_sg0[3]
                      + s_sg0[4] + s_sg0[5] + s_sg0[6] + s_sg0[7];
            float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
            float kn0 = a0 * inv;
            float kn1 = a1 * inv;
            float kmax_raw = fmax(fmax(fmax(s_sg2[0], s_sg2[1]), fmax(s_sg2[2], s_sg2[3])),
                                  fmax(fmax(s_sg2[4], s_sg2[5]), fmax(s_sg2[6], s_sg2[7])));
            float kmax  = kmax_raw * inv;
            float k_sc  = fmax(kmax, 1.0e-12f) * (1.0f / 127.0f);
            float k_inv = (kmax > 1.0e-12f) ? (127.0f / kmax) : 0.0f;
            kv_dst[kvh * 128u + d0] = (char)clamp(convert_int_rte(kn0 * k_inv), -127, 127);
            kv_dst[kvh * 128u + d1] = (char)clamp(convert_int_rte(kn1 * k_inv), -127, 127);
            if (sg == 0u && lane == 0u) {
                kv_scales[(ulong)pos * 4ul + (ulong)kvh] = k_sc;
            }
        } else {
            float vmax  = fmax(fmax(fmax(s_sg1[0], s_sg1[1]), fmax(s_sg1[2], s_sg1[3])),
                               fmax(fmax(s_sg1[4], s_sg1[5]), fmax(s_sg1[6], s_sg1[7])));
            float v_sc  = fmax(vmax, 1.0e-12f) * (1.0f / 127.0f);
            float v_inv = (vmax > 1.0e-12f) ? (127.0f / vmax) : 0.0f;
            kv_dst[256u + kvh * 128u + d0] = (char)clamp(convert_int_rte(a0 * v_inv), -127, 127);
            kv_dst[256u + kvh * 128u + d1] = (char)clamp(convert_int_rte(a1 * v_inv), -127, 127);
            if (sg == 4u && lane == 0u) {
                kv_scales[(ulong)pos * 4ul + 2ul + (ulong)kvh] = v_sc;
            }
        }
    }
}
