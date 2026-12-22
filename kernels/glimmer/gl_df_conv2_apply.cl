/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 Side-0 Dynamic 2-Tap Group-16 Conv Apply + Optional FP16 Out.
 *
 * 1. Reduces `split_k` partials `coeff_part[sk, 16, 1664]` -> `coeff_out[r, 1664]` (and caches side-0
 *    coeffs `[0..416)` and `[416..832)` in SLM).
 * 2. Applies causal 2-tap group-16 dynamic conv across draft block positions `r = 0..15`:
 *      `conv_out[r, c] = (bf16(base[0, c]) + coeff[r, 0, g]) * x[r, c]`
 *                      `+ (r > 0 ? (bf16(base[1, c]) + coeff[r, 1, g]) * x[r - 1, c] : 0)`
 *    Bit 31 of `split_k` (`desc[5] >> 32`) writes direct FP16 output (eliminating 10 `F32_TO_F16` launches!).
 *
 * Launch grid: groups_x = 16, groups_y = 1, groups_z = 1, local = (512, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: conv_out_ptr   (ushort [16, 6656] if out_is_f16 else float [16, 6656])
 *   desc[1]: coeff_out_ptr  (float [16, 1664])
 *   desc[2]: coeff_part_ptr (float [split_k, 16, 1664])
 *   desc[3]: x_in_ptr       (float [16, 6656])
 *   desc[4]: base_bf16_ptr  (ushort [4, 6656])
 *   desc[5]: (ulong)hidden_size | ((ulong)(split_k | (out_is_f16 << 31)) << 32)
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void gl_df_conv2_apply(
    __global const ulong * restrict desc
) {
    __global float *conv_out         = (__global float *)desc[0];
    __global ushort *conv_out_f16    = (__global ushort *)desc[0];
    __global float *coeff_out        = (__global float *)desc[1];
    __global const float *coeff_part = (__global const float *)desc[2];
    __global const float *x_in       = (__global const float *)desc[3];
    __global const ushort *base_bf16 = (__global const ushort *)desc[4];
    uint hidden_size                 = (uint)(desc[5] & 0xFFFFFFFFul);
    uint sk_raw                      = (uint)(desc[5] >> 32);
    uint out_is_f16                  = sk_raw >> 31;
    uint split_k                     = sk_raw & 0x7FFFFFFFu;

    uint r   = get_group_id(0); // 0..15
    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id();

    const uint groups = hidden_size >> 4; // 416
    const uint pdim   = groups * 4u;      // 1664
    const uint pstr   = 16u * pdim;

    __local float s_c0[416];
    __local float s_c1[416];

    __global float *co = coeff_out + (ulong)r * (ulong)pdim;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < pdim; i += 512u) {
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
    ulong dst_off = (ulong)r * (ulong)hidden_size;

    uint n4 = hidden_size >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 512u) {
        uint c0 = i << 2;
        uint g  = c0 >> 4; // 4 contiguous elements share the same group-16!
        float sc0 = s_c0[g];
        float4 w0 = (float4)(
            bf16_to_f32(base_bf16[c0 + 0u]) + sc0, bf16_to_f32(base_bf16[c0 + 1u]) + sc0,
            bf16_to_f32(base_bf16[c0 + 2u]) + sc0, bf16_to_f32(base_bf16[c0 + 3u]) + sc0
        );
        float4 o = w0 * vload4(i, x_cur);
        if (r > 0u) {
            float sc1 = s_c1[g];
            float4 w1 = (float4)(
                bf16_to_f32(base_bf16[hidden_size + c0 + 0u]) + sc1,
                bf16_to_f32(base_bf16[hidden_size + c0 + 1u]) + sc1,
                bf16_to_f32(base_bf16[hidden_size + c0 + 2u]) + sc1,
                bf16_to_f32(base_bf16[hidden_size + c0 + 3u]) + sc1
            );
            o = fma(w1, vload4(i, x_prev), o);
        }
        if (out_is_f16 != 0u) {
            vstore4(as_ushort4(convert_half4(o)), i, conv_out_f16 + dst_off);
        } else {
            vstore4(o, i, conv_out + dst_off);
        }
    }
}
