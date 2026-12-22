/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) FP32/FP16 RMSNorm + optional Split-K Reduce (`H = 6656`).
 *
 * Computes `out[r, i] = sum_s(x[s, r, i]) * rsqrt(mean(sum_s^2) + eps) * w[i]`.
 * Bit 31 of `split_k` selects FP16 direct output (`X_F16`), eliminating separate `gl_f32_to_f16` dispatches!
 * Launch grid: groups_x = B, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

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

    uint out_is_f16 = (sk_flags >> 31) & 1u;
    uint split_k    = sk_flags & 0x7FFFFFFFu;

    uint r    = get_group_id(0);
    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint tid  = sg * 16u + lane;

    __global const float *xr = x_f32 + (ulong)r * (ulong)hidden_size;
    __global float *yr       = out_f32 + (ulong)r * (ulong)hidden_size;
    __global ushort *yr16    = out_f16 + (ulong)r * (ulong)hidden_size;

    __local float s_sg[16];
    uint n4 = hidden_size >> 2;
    uint sk = (split_k > 1u) ? split_k : 1u;

    float4 buf[7];
    float sum_sq = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        uint i = tid + j * 256u;
        if (i < n4) {
            float4 v = vload4(i, xr);
            for (uint s = 1u; s < sk; ++s) {
                v += vload4(i, xr + (ulong)s * (ulong)split_stride);
            }
            buf[j] = v;
            sum_sq += dot(v, v);
        }
    }

    float sg_s = sub_group_reduce_add(sum_sq);
    if (lane == 0u) s_sg[sg] = sg_s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
        float tot = sub_group_reduce_add(s_sg[lane]);
        if (lane == 0u) s_sg[0] = rsqrt(tot / (float)hidden_size + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv = s_sg[0];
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
                vstore4(buf[j] * (inv * w), i, yr);
            }
        }
    }
}
