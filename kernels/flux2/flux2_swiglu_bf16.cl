/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) BF16 SwiGLU kernel (first-half gate).
 *
 * Computes: out[s, out_off + d] = silu(in[s, in_off + d]) * in[s, in_off + H + d]
 * Supports arbitrary strides/offsets (Qwen3 H=9728, Flux2 double H=9216, Flux2 single in_stride=27648).
 *
 * Launch grid: groups_x = ceil(H / 128), groups_y = seq_len, local = (16, 8, 1) (128 threads/WG).
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: in_ptr (BF16)
 *   desc[1]: out_ptr (BF16)
 *   desc[2]: (ulong)seq_len | ((ulong)H << 32)
 *   desc[3]: (ulong)in_stride | ((ulong)in_col_off << 32)
 *   desc[4]: (ulong)out_stride | ((ulong)out_col_off << 32)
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
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void flux2_swiglu_bf16(
    __global const ulong * restrict desc
) {
    __global const ushort *inp = (__global const ushort *)desc[0];
    __global ushort *out       = (__global ushort *)desc[1];
    uint seq_len               = (uint)(desc[2] & 0xFFFFFFFFul);
    uint H                     = (uint)(desc[2] >> 32);
    uint in_stride             = (uint)(desc[3] & 0xFFFFFFFFul);
    uint in_col_off            = (uint)(desc[3] >> 32);
    uint out_stride            = (uint)(desc[4] & 0xFFFFFFFFul);
    uint out_col_off           = (uint)(desc[4] >> 32);

    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id();
    uint d   = get_group_id(0) * 128u + tid;
    uint s   = get_group_id(1);
    if (s >= seq_len || d >= H) {
        return;
    }

    long ib = (long)s * (long)in_stride + (long)in_col_off;
    long ob = (long)s * (long)out_stride + (long)out_col_off;

    float g = bf16_to_f32(inp[ib + d]);
    float u = bf16_to_f32(inp[ib + (long)H + d]);
    float sg = g / (1.0f + exp(-g));
    out[ob + d] = f32_to_bf16(sg * u);
}
