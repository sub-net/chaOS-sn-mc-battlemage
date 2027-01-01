/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 1-Barrier FP32/FP16/BF16-Aux RMSNorm + Split-K Reduce (`H = 6656`).
 *
 * Computes `out[r, i] = sum_s(x[s, r, i]) * rsqrt(mean(sum_s^2) + eps) * w[i]`.
 * - 1-barrier reduction across all 16 SGs + inverted split-K loop (7x MLP on `df_commit_taps` `sk=5`).
 * - Bit 31 of `split_k`: direct FP16 output to `desc[0]` (`X_F16`).
 * - Bit 30 of `split_k`: writes FP32 to `desc[0]` AND BF16 to `desc[5]` (feeds layer-0 `gl_df_conv2_proj_pre`).
 * Launch grid: groups_x = B, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_rms_norm(
    __global const ulong * restrict desc
) {
    __global float *out_f32      = (__global float *)desc[0];
    __global ushort *out_f16     = (__global ushort *)desc[0];
    __global const float *x_f32  = (__global const float *)desc[1];
    __global const float *w_f32  = (__global const float *)desc[2];
    uint hidden_size             = (uint)(desc[3] & 0xFFFFFFFFul);
    float eps                    = as_float((uint)(desc[3] >> 32));
    uint sk_flags                = (uint)(desc[4] & 0xFFFFFFFFul);
    uint split_stride            = (uint)(desc[4] >> 32);

    uint out_is_f16   = (sk_flags >> 31) & 1u;
    uint out_aux_bf16 = (sk_flags >> 30) & 1u;
    uint split_k      = sk_flags & 0x3FFFFFFFu;
    __global ushort *aux_bf16 = (out_aux_bf16 != 0u) ? ((__global ushort *)desc[5]) : (__global ushort *)0;

    uint r    = get_group_id(0);
    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint tid  = sg * 16u + lane;

    __global const float *xr = x_f32 + (ulong)r * (ulong)hidden_size;
    __global float *yr       = out_f32 + (ulong)r * (ulong)hidden_size;
    __global ushort *yr16    = out_f16 + (ulong)r * (ulong)hidden_size;
    __global ushort *ar16    = (out_aux_bf16 != 0u) ? (aux_bf16 + (ulong)r * (ulong)hidden_size) : (__global ushort *)0;

    __local float s_sg[16];
    uint n4 = hidden_size >> 2;
    uint sk = (split_k > 1u) ? split_k : 1u;

    float4 buf[7];
    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        uint i = tid + j * 256u;
        buf[j] = (i < n4) ? vload4(i, xr) : (float4)(0.0f);
    }
    __attribute__((opencl_unroll_hint(1)))
    for (uint s = 1u; s < sk; ++s) {
        __global const float *xs = xr + (ulong)s * (ulong)split_stride;
        #pragma unroll
        for (uint j = 0u; j < 7u; ++j) {
            uint i = tid + j * 256u;
            if (i < n4) {
                buf[j] += vload4(i, xs);
            }
        }
    }
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        sum_sq += dot(buf[j], buf[j]);
    }

    float sg_s = sub_group_reduce_add(sum_sq);
    if (lane == 0u) s_sg[sg] = sg_s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = sub_group_reduce_add(s_sg[lane]);
    float inv = rsqrt(tot / (float)hidden_size + eps);

    if (out_is_f16 != 0u) {
        #pragma unroll
        for (uint j = 0u; j < 7u; ++j) {
            uint i = tid + j * 256u;
            if (i < n4) {
                float4 w = vload4(i, w_f32);
                vstore4(as_ushort4(convert_half4(buf[j] * (inv * w))), i, yr16);
            }
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 7u; ++j) {
            uint i = tid + j * 256u;
            if (i < n4) {
                float4 w = vload4(i, w_f32);
                float4 nv = buf[j] * (inv * w);
                vstore4(nv, i, yr);
                if (out_aux_bf16 != 0u) {
                    ushort4 bh = (ushort4)(
                        f32_to_bf16(nv.s0), f32_to_bf16(nv.s1),
                        f32_to_bf16(nv.s2), f32_to_bf16(nv.s3)
                    );
                    vstore4(bh, i, ar16);
                }
            }
        }
    }
}
