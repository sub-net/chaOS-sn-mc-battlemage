/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) QK Scaleless RMSNorm + Q8_0 Global KV Write + Fused Split-K Gate Reduce.
 *
 * Used for the 13 Global-NoPE layers when `bmg_kv_q8=1` (cuts Global KV VRAM & bandwidth by 48.4%:
 * `528 B/row` vs `1,024 B/row` BF16 -> unlocks `4 x 256K = 1M` total KV tokens on 32 GiB B70 and
 * `3 x 256K = 768K` on 24 GiB B60!). SWA-2048 and DFlash-2 rings remain lossless BF16.
 *
 * Planar Q8_0 Global KV layout per layer (`kv_layer`, total `max_seq_len * 528 B`):
 *   - `kv_data`   at `kv_layer + pos * 512`: `char[512]` = `K_h0[128], K_h1[128], V_h0[128], V_h1[128]`
 *   - `kv_scales` at `kv_layer + max_seq_len * 512 + pos * 16`: `float[4]` = `(k0_sc, k1_sc, v0_sc, v1_sc)`
 *
 * Launch grid: groups_x = 34, groups_y = B, groups_z = 1, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 6 or 7 x u64):
 *   desc[0]: q_rot_out_ptr  (float [B, 4096])
 *   desc[1]: kv_layer_ptr   (char [max_seq_len * 512] followed by float [max_seq_len * 4])
 *   desc[2]: qkvg_inout_ptr (float [split_k, B, 8704])
 *   desc[3]: (ulong)pos | (0ul << 32)
 *   desc[4]: (ulong)max_seq_len | (0ul << 32)
 *   desc[5]: (ulong)as_uint(eps) | ((ulong)split_k << 32)
 *   desc[6]: split_stride_f32 (only read when split_k > 1; equals B * 8704)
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
    uint d    = sg * 16u + lane;          // 0..127

    uint pos = base_pos + r;
    __global float *row_in = qkvg_inout + (ulong)r * 8704ul;

    __local float s_sg0[8];
    __local float s_sg1[8];

    if (h < 32u) {
        ulong off = (ulong)(h * 128u + d);
        float val = row_in[off];
        for (uint s = 1u; s < sk; ++s) {
            val += row_in[(ulong)s * sk_stride + off];
        }
        float sq = sub_group_reduce_add(val * val);
        if (lane == 0u) s_sg0[sg] = sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        float tot = s_sg0[0] + s_sg0[1] + s_sg0[2] + s_sg0[3]
                  + s_sg0[4] + s_sg0[5] + s_sg0[6] + s_sg0[7];
        float inv = rsqrt(tot * (1.0f / 128.0f) + eps);
        q_rot_out[(ulong)r * 4096ul + (ulong)(h * 128u + d)] = val * inv;

        if (sk > 1u) {
            ulong goff = 4608ul + (ulong)(h * 128u + d);
            float gsum = row_in[goff];
            for (uint s = 1u; s < sk; ++s) {
                gsum += row_in[(ulong)s * sk_stride + goff];
            }
            row_in[goff] = gsum;
        }
    } else if (h < 34u) {
        uint kvh = h - 32u; // 0..1
        ulong koff = 4096ul + (ulong)(kvh * 128u + d);
        ulong voff = 4096ul + 256ul + (ulong)(kvh * 128u + d);
        float kval = row_in[koff];
        float vval = row_in[voff];
        for (uint s = 1u; s < sk; ++s) {
            kval += row_in[(ulong)s * sk_stride + koff];
            vval += row_in[(ulong)s * sk_stride + voff];
        }

        // Fuse K RMS sum-of-squares AND V absmax into the same single barrier!
        float sq = sub_group_reduce_add(kval * kval);
        float vmax_sg = sub_group_reduce_max(fabs(vval));
        if (lane == 0u) {
            s_sg0[sg] = sq;
            s_sg1[sg] = vmax_sg;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float tot = s_sg0[0] + s_sg0[1] + s_sg0[2] + s_sg0[3]
                  + s_sg0[4] + s_sg0[5] + s_sg0[6] + s_sg0[7];
        float kn = kval * rsqrt(tot * (1.0f / 128.0f) + eps);

        float vmax = fmax(fmax(fmax(s_sg1[0], s_sg1[1]), fmax(s_sg1[2], s_sg1[3])),
                          fmax(fmax(s_sg1[4], s_sg1[5]), fmax(s_sg1[6], s_sg1[7])));

        // Compute normalized K absmax (1 more barrier).
        float kmax_sg = sub_group_reduce_max(fabs(kn));
        if (lane == 0u) s_sg0[sg] = kmax_sg;
        barrier(CLK_LOCAL_MEM_FENCE);
        float kmax = fmax(fmax(fmax(s_sg0[0], s_sg0[1]), fmax(s_sg0[2], s_sg0[3])),
                          fmax(fmax(s_sg0[4], s_sg0[5]), fmax(s_sg0[6], s_sg0[7])));

        float k_sc  = fmax(kmax, 1.0e-12f) * (1.0f / 127.0f);
        float k_inv = (kmax > 1.0e-12f) ? (127.0f / kmax) : 0.0f;
        float v_sc  = fmax(vmax, 1.0e-12f) * (1.0f / 127.0f);
        float v_inv = (vmax > 1.0e-12f) ? (127.0f / vmax) : 0.0f;

        int kq = clamp(convert_int_rte(kn * k_inv), -127, 127);
        int vq = clamp(convert_int_rte(vval * v_inv), -127, 127);

        __global char *kv_dst = kv_data + (ulong)pos * 512ul;
        kv_dst[kvh * 128u + d]        = (char)kq;
        kv_dst[256u + kvh * 128u + d] = (char)vq;

        if (d == 0u) {
            __global float *kv_scales = (__global float *)(kv_data + (ulong)max_seq_len * 512ul);
            kv_scales[(ulong)pos * 4ul + (ulong)kvh]        = k_sc;
            kv_scales[(ulong)pos * 4ul + 2ul + (ulong)kvh]  = v_sc;
        }
    }
}
