/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 Side-0 Dynamic 2-Tap Group-16 Conv Apply + Optional FP16 Out.
 *
 * Compact `~3.2 KiB` L1-I: inverted 4x-MLP `coeff_part` split-K reduction + rolled `n4` conv loop.
 *
 * Launch grid: groups_x = 16, groups_y = 1, groups_z = 1, local = (512, 1, 1) (128-GRF, 0 B spill).
 * Descriptor: unchanged ABI.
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
    __global const float *cp_r = coeff_part + (ulong)r * (ulong)pdim;

    float sums[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i = tid + j * 512u;
        sums[j] = (i < pdim) ? cp_r[i] : 0.0f;
    }
    __attribute__((opencl_unroll_hint(1)))
    for (uint s = 1u; s < split_k; ++s) {
        __global const float *cps = cp_r + (ulong)s * (ulong)pstr;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint i = tid + j * 512u;
            if (i < pdim) {
                sums[j] += cps[i];
            }
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i = tid + j * 512u;
        if (i < pdim) {
            co[i] = sums[j];
            if (i < groups) {
                s_c0[i] = sums[j];
            } else if (i < 2u * groups) {
                s_c1[i - groups] = sums[j];
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float *x_cur  = x_in + (ulong)r * (ulong)hidden_size;
    __global const float *x_prev = (r > 0u) ? (x_in + (ulong)(r - 1u) * (ulong)hidden_size) : x_cur;
    ulong dst_off = (ulong)r * (ulong)hidden_size;

    __global const uint *base_u32  = (__global const uint *)base_bf16;
    __global const uint *base1_u32 = base_u32 + (ulong)(hidden_size >> 1);
    uint n4 = hidden_size >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 512u) {
        uint g = i >> 2;
        float sc0 = s_c0[g];
        uint2 b0 = vload2(i, base_u32);
        float4 w0 = (float4)(
            bf16_to_f32((ushort)(b0.s0 & 0xFFFFu)) + sc0, bf16_to_f32((ushort)(b0.s0 >> 16)) + sc0,
            bf16_to_f32((ushort)(b0.s1 & 0xFFFFu)) + sc0, bf16_to_f32((ushort)(b0.s1 >> 16)) + sc0
        );
        float4 o = w0 * vload4(i, x_cur);
        if (r > 0u) {
            float sc1 = s_c1[g];
            uint2 b1 = vload2(i, base1_u32);
            float4 w1 = (float4)(
                bf16_to_f32((ushort)(b1.s0 & 0xFFFFu)) + sc1, bf16_to_f32((ushort)(b1.s0 >> 16)) + sc1,
                bf16_to_f32((ushort)(b1.s1 & 0xFFFFu)) + sc1, bf16_to_f32((ushort)(b1.s1 >> 16)) + sc1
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
