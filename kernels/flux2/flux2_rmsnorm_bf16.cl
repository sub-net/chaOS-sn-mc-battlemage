/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) BF16 RMSNorm kernel (hidden norm & per-head QK-Norm).
 *
 * Launch grid:
 *   - Row-wise (H=1, D=2560): groups_x = 1, groups_y = seq_len, local = (16, 4, 1)
 *   - Per-head QK-Norm (H=24/32/8, D=128): groups_x = num_heads, groups_y = seq_len, local = (16, 4, 1)
 *
 * Descriptor (`__global const ulong *desc`, 8 x u64):
 *   desc[0]: x_ptr (BF16)
 *   desc[1]: w_ptr (BF16 or F32 weight of length dim)
 *   desc[2]: out_ptr (BF16; may equal x_ptr for in-place)
 *   desc[3]: (ulong)seq_len | ((ulong)num_heads << 32)
 *   desc[4]: (ulong)dim | ((ulong)x_stride << 32)
 *   desc[5]: (ulong)out_stride | ((ulong)x_col_off << 32)
 *   desc[6]: (ulong)out_col_off | ((ulong)flags << 32)   (bit0: 1 = w is F32, 0 = w is BF16)
 *   desc[7]: (ulong)as_uint(eps)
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
__kernel void flux2_rmsnorm_bf16(
    __global const ulong * restrict desc
) {
    __global const ushort *x = (__global const ushort *)desc[0];
    ulong w_addr             = desc[1];
    __global ushort *out     = (__global ushort *)desc[2];
    uint seq_len             = (uint)(desc[3] & 0xFFFFFFFFul);
    uint num_heads           = (uint)(desc[3] >> 32);
    uint dim                 = (uint)(desc[4] & 0xFFFFFFFFul);
    uint x_stride            = (uint)(desc[4] >> 32);
    uint out_stride          = (uint)(desc[5] & 0xFFFFFFFFul);
    uint x_col_off           = (uint)(desc[5] >> 32);
    uint out_col_off         = (uint)(desc[6] & 0xFFFFFFFFul);
    uint flags               = (uint)(desc[6] >> 32);
    float eps                = as_float((uint)(desc[7] & 0xFFFFFFFFul));

    uint h = get_group_id(0);
    uint s = get_group_id(1);
    if (h >= num_heads || s >= seq_len) {
        return;
    }

    uint sg  = get_sub_group_id();
    uint tid = sg * 16u + get_sub_group_local_id();
    long x_base = (long)s * (long)x_stride + (long)x_col_off + (long)h * (long)dim;
    long o_base = (long)s * (long)out_stride + (long)out_col_off + (long)h * (long)dim;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 64u) {
        float v = bf16_to_f32(x[x_base + d]);
        sum_sq += v * v;
    }
    float sg_sum = sub_group_reduce_add(sum_sq);

    __local float smem[4];
    if (get_sub_group_local_id() == 0u) {
        smem[sg] = sg_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float tot = smem[0] + smem[1] + smem[2] + smem[3];
    float inv_rms = rsqrt(tot / (float)dim + eps);

    bool w_f32 = (flags & 1u) != 0u;
    if (w_f32) {
        __global const float *wf = (__global const float *)w_addr;
        for (uint d = tid; d < dim; d += 64u) {
            float v = bf16_to_f32(x[x_base + d]) * inv_rms * wf[d];
            out[o_base + d] = f32_to_bf16(v);
        }
    } else {
        __global const ushort *wh = (__global const ushort *)w_addr;
        for (uint d = tid; d < dim; d += 64u) {
            float v = bf16_to_f32(x[x_base + d]) * inv_rms * bf16_to_f32(wh[d]);
            out[o_base + d] = f32_to_bf16(v);
        }
    }
}
