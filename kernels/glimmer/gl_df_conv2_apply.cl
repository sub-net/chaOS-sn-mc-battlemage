/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 Side-0 Dynamic 2-Tap Group-16 Conv Apply.
 *
 * 1. Reduces `split_k` partials `coeff_part[sk, 16, 1664]` -> `coeff_out[r, 1664]` (and caches side-0
 *    coeffs `[0..416)` and `[416..832)` in SLM).
 * 2. Applies causal 2-tap group-16 dynamic conv across draft block positions `r = 0..15`:
 *      `conv_out[r, c] = (bf16(base[0, c]) + coeff[r, 0, g]) * x[r, c]`
 *                      `+ (r > 0 ? (bf16(base[1, c]) + coeff[r, 1, g]) * x[r - 1, c] : 0)`
 *    where `g = c >> 4` (`416` groups of `16` channels).
 *
 * Launch grid: groups_x = 16, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: conv_out_ptr   (float [16, 6656])
 *   desc[1]: coeff_out_ptr  (float [16, 1664])
 *   desc[2]: coeff_part_ptr (float [split_k, 16, 1664])
 *   desc[3]: x_in_ptr       (float [16, 6656])
 *   desc[4]: base_bf16_ptr  (ushort [4, 6656])
 *   desc[5]: (ulong)hidden_size | ((ulong)split_k << 32)
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_df_conv2_apply(
    __global const ulong * restrict desc
) {
    __global float *conv_out         = (__global float *)desc[0];
    __global float *coeff_out        = (__global float *)desc[1];
    __global const float *coeff_part = (__global const float *)desc[2];
    __global const float *x_in       = (__global const float *)desc[3];
    __global const ushort *base_bf16 = (__global const ushort *)desc[4];
    uint hidden_size                 = (uint)(desc[5] & 0xFFFFFFFFul);
    uint split_k                     = (uint)(desc[5] >> 32);

    uint r   = get_group_id(0); // 0..15
    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id();

    const uint groups = hidden_size >> 4; // 416
    const uint pdim   = groups * 4u;      // 1664
    const uint pstr   = 16u * pdim;

    __local float s_c0[416];
    __local float s_c1[416];

    __global float *co = coeff_out + (ulong)r * (ulong)pdim;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < pdim; i += 256u) {
        float sum = coeff_part[(ulong)r * (ulong)pdim + (ulong)i];
        for (uint s = 1u; s < split_k; ++s) {
            sum += coeff_part[(ulong)s * (ulong)pstr + (ulong)r * (ulong)pdim + (ulong)i];
        }
        co[i] = sum;
        if (i < groups) {
            s_c0[i] = sum;
        } else if (i < 2u * groups) {
            s_c1[i - groups] = sum;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float *x_cur  = x_in + (ulong)r * (ulong)hidden_size;
    __global const float *x_prev = (r > 0u) ? (x_in + (ulong)(r - 1u) * (ulong)hidden_size) : x_cur;
    __global float *dst          = conv_out + (ulong)r * (ulong)hidden_size;

    __attribute__((opencl_unroll_hint(1)))
    for (uint c = tid; c < hidden_size; c += 256u) {
        uint g = c >> 4;
        float w0 = bf16_to_f32(base_bf16[c]) + s_c0[g];
        float o  = w0 * x_cur[c];
        if (r > 0u) {
            float w1 = bf16_to_f32(base_bf16[hidden_size + c]) + s_c1[g];
            o = fma(w1, x_prev[c], o);
        }
        dst[c] = o;
    }
}
