/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) FP32 RMSNorm kernel (`H = 6656`).
 *
 * Computes `out[r, i] = x[r, i] * rsqrt(mean(x[r, :]^2) + eps) * w[i]`.
 * Launch grid: groups_x = B, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 *
 * Descriptor (`__global const ulong *desc`, 5 x u64):
 *   desc[0]: out_f32_ptr (float [B, H])
 *   desc[1]: x_f32_ptr   (float [B, H])
 *   desc[2]: w_f32_ptr   (float [H])
 *   desc[3]: (ulong)hidden_size | ((ulong)as_uint(eps) << 32)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_rms_norm(
    __global const ulong * restrict desc
) {
    __global float *out_f32      = (__global float *)desc[0];
    __global const float *x_f32  = (__global const float *)desc[1];
    __global const float *w_f32  = (__global const float *)desc[2];
    uint hidden_size             = (uint)(desc[3] & 0xFFFFFFFFul);
    float eps                    = as_float((uint)(desc[3] >> 32));

    uint r    = get_group_id(0);
    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint tid  = sg * 16u + lane;

    __global const float *xr = x_f32 + (ulong)r * (ulong)hidden_size;
    __global float *yr       = out_f32 + (ulong)r * (ulong)hidden_size;

    __local float s_sg[16];
    float sum_sq = 0.0f;
    uint n4 = hidden_size >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = vload4(i, xr);
        sum_sq += dot(v, v);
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
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 256u) {
        float4 v = vload4(i, xr);
        float4 w = vload4(i, w_f32);
        vstore4(v * (inv * w), i, yr);
    }
}
