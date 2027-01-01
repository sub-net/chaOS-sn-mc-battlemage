/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) 512-Thread Fused Split-K Reduce + Post-Norm + Residual Add + Pre-Norm.
 *
 * Uses `local = (512, 1, 1)` (`32` SGs/WG -> `buf[4]`), 2-barrier reduction (eliminating broadcast barriers
 * via dual `s_sg0`/`s_sg1` SLM buffers), and inverted split-K loop (4x MLP across `buf[0..3]`).
 * `write_pre` modes:
 *   - 0: skip pre-norm
 *   - 1: write FP32 pre-norm to `desc[1]` (`NORM_OUT`)
 *   - 2: write FP16 pre-norm directly to `desc[1]` (`X_F16`)
 *
 * Launch grid: groups_x = B, groups_y = 1, groups_z = 1, local = (512, 1, 1) (128-GRF, 0 B spill).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void gl_post_add_pre_norm(
    __global const ulong * restrict desc
) {
    __global float *res_inout       = (__global float *)desc[0];
    __global float *h_out           = (__global float *)desc[1];
    __global ushort *h_out_f16      = (__global ushort *)desc[1];
    __global const float *delta_in  = (__global const float *)desc[2];
    __global const float *w_post    = (__global const float *)desc[3];
    __global const float *w_pre     = (__global const float *)desc[4];
    uint hidden_size                = (uint)(desc[5] & 0xFFFFFFFFul);
    uint write_pre                  = (uint)(desc[5] >> 32);
    float eps_post                  = as_float((uint)(desc[6] & 0xFFFFFFFFul));
    float eps_pre                   = as_float((uint)(desc[6] >> 32));
    uint split_k                    = (uint)(desc[7] & 0xFFFFFFFFul);
    uint split_stride               = (uint)(desc[7] >> 32);

    uint r    = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..31
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..511

    __global float *res       = res_inout + (ulong)r * (ulong)hidden_size;
    __global const float *del = delta_in + (ulong)r * (ulong)hidden_size;
    __global float *ho        = h_out + (ulong)r * (ulong)hidden_size;
    __global ushort *ho16     = h_out_f16 + (ulong)r * (ulong)hidden_size;

    __local float s_sg0[32];
    __local float s_sg1[32];
    uint n4 = hidden_size >> 2;

    float4 buf[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i = tid + j * 512u;
        buf[j] = (i < n4) ? vload4(i, del) : (float4)(0.0f);
    }
    __attribute__((opencl_unroll_hint(1)))
    for (uint s = 1u; s < split_k; ++s) {
        __global const float *ds = del + (ulong)s * (ulong)split_stride;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint i = tid + j * 512u;
            if (i < n4) {
                buf[j] += vload4(i, ds);
            }
        }
    }
    float sum_d = dot(buf[0], buf[0]) + dot(buf[1], buf[1])
                + dot(buf[2], buf[2]) + dot(buf[3], buf[3]);

    float sg_d = sub_group_reduce_add(sum_d);
    if (lane == 0u) s_sg0[sg] = sg_d;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot_d = sub_group_reduce_add(s_sg0[lane] + s_sg0[lane + 16u]);
    float inv_post = rsqrt(tot_d / (float)hidden_size + eps_post);

    float sum_r = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i = tid + j * 512u;
        if (i < n4) {
            float4 rv = vload4(i, res);
            float4 wp = vload4(i, w_post);
            float4 nr = fma(buf[j] * inv_post, wp, rv);
            vstore4(nr, i, res);
            buf[j] = nr;
            sum_r += dot(nr, nr);
        }
    }

    if (write_pre == 0u) return;

    float sg_r = sub_group_reduce_add(sum_r);
    if (lane == 0u) s_sg1[sg] = sg_r;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot_r = sub_group_reduce_add(s_sg1[lane] + s_sg1[lane + 16u]);
    float inv_pre = rsqrt(tot_r / (float)hidden_size + eps_pre);

    if (write_pre == 2u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint i = tid + j * 512u;
            if (i < n4) {
                float4 wp = vload4(i, w_pre);
                vstore4(as_ushort4(convert_half4(buf[j] * (inv_pre * wp))), i, ho16);
            }
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint i = tid + j * 512u;
            if (i < n4) {
                float4 wp = vload4(i, w_pre);
                vstore4(buf[j] * (inv_pre * wp), i, ho);
            }
        }
    }
}
