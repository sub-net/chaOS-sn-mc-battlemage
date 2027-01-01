/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) Parameter-Free LayerNorm + AdaLN Modulation (BF16).
 *
 * Computes: out[s, d] = ((x[s, d] - mean) * rsqrt(var + eps)) * (1.0 + scale[d]) + shift[d]
 *
 * Caller passes `shift_ptr` and `scale_ptr` explicitly so both `Flux2Modulation` (shift, scale, gate)
 * and `AdaLayerNormContinuous` (`norm_out`: scale, shift) share one exact kernel.
 *
 * Launch grid: groups_x = 1, groups_y = seq_len, local = (16, 4, 1) (64 threads per token).
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: x_ptr (BF16 [seq_len, dim])
 *   desc[1]: shift_ptr (BF16 [dim])
 *   desc[2]: scale_ptr (BF16 [dim])
 *   desc[3]: out_ptr (BF16 [seq_len, dim])
 *   desc[4]: (ulong)seq_len | ((ulong)dim << 32)
 *   desc[5]: (ulong)as_uint(eps)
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
__kernel void flux2_adaln_mod_bf16(
    __global const ulong * restrict desc
) {
    __global const ushort *x     = (__global const ushort *)desc[0];
    __global const ushort *shift = (__global const ushort *)desc[1];
    __global const ushort *scale = (__global const ushort *)desc[2];
    __global ushort *out         = (__global ushort *)desc[3];
    uint seq_len                 = (uint)(desc[4] & 0xFFFFFFFFul);
    uint dim                     = (uint)(desc[4] >> 32);
    float eps                    = as_float((uint)(desc[5] & 0xFFFFFFFFul));

    uint s = get_group_id(1);
    if (s >= seq_len) {
        return;
    }

    uint sg  = get_sub_group_id();
    uint tid = sg * 16u + get_sub_group_local_id();
    long row = (long)s * (long)dim;

    float sum = 0.0f;
    for (uint d = tid; d < dim; d += 64u) {
        sum += bf16_to_f32(x[row + d]);
    }
    float sg_sum = sub_group_reduce_add(sum);

    __local float smem[4];
    if (get_sub_group_local_id() == 0u) {
        smem[sg] = sg_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = (smem[0] + smem[1] + smem[2] + smem[3]) / (float)dim;

    float var_sum = 0.0f;
    for (uint d = tid; d < dim; d += 64u) {
        float diff = bf16_to_f32(x[row + d]) - mean;
        var_sum += diff * diff;
    }
    float sg_var = sub_group_reduce_add(var_sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_local_id() == 0u) {
        smem[sg] = sg_var;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_std = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) / (float)dim + eps);

    for (uint d = tid; d < dim; d += 64u) {
        float xn = (bf16_to_f32(x[row + d]) - mean) * inv_std;
        float sc = 1.0f + bf16_to_f32(scale[d]);
        float sh = bf16_to_f32(shift[d]);
        out[row + d] = f32_to_bf16(xn * sc + sh);
    }
}
