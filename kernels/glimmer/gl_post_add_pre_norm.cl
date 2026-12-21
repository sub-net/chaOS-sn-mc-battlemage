/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Fused Split-K Reduce + Post-Norm + Residual Add + Pre-Norm.
 *
 * Matches Muse-Glimmer 1.5 (`eps_post = 1e-8`, `eps_pre = 1e-5`, centered weights pre-folded +1.0):
 *   1. Reduces `split_k` (`1..=3`) partial `delta` tensors on the fly (zero extra kernel launch!)
 *      and caches `d_reg[7]` in registers (`7 x float4` = 28 floats covering `H = 6656` = 1664 float4s!)
 *   2. `inv_post = rsqrt(mean(delta^2) + eps_post)`
 *   3. `res[i]  += delta[i] * inv_post * w_post[i]` (caches `nr` in `d_reg[7]`, zero re-read of `res`!)
 *   4. If `write_pre != 0`:
 *        `inv_pre  = rsqrt(mean(res^2) + eps_pre)`
 *        `h_out[i] = res[i] * inv_pre * w_pre[i]`
 *
 * Launch grid: groups_x = B, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 8 x u64):
 *   desc[0]: res_inout_ptr (float [B, H])
 *   desc[1]: h_out_ptr     (float [B, H])
 *   desc[2]: delta_in_ptr  (float [split_k, B, H])
 *   desc[3]: w_post_ptr    (float [H])
 *   desc[4]: w_pre_ptr     (float [H])
 *   desc[5]: (ulong)hidden_size | ((ulong)write_pre << 32)
 *   desc[6]: (ulong)as_uint(eps_post) | ((ulong)as_uint(eps_pre) << 32)
 *   desc[7]: (ulong)split_k | ((ulong)split_stride_f32 << 32)  (split_stride_f32 = B * H)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_post_add_pre_norm(
    __global const ulong * restrict desc
) {
    __global float *res_inout       = (__global float *)desc[0];
    __global float *h_out           = (__global float *)desc[1];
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
    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint tid  = sg * 16u + lane;

    __global float *res       = res_inout + (ulong)r * (ulong)hidden_size;
    __global const float *del = delta_in + (ulong)r * (ulong)hidden_size;
    __global float *ho        = h_out + (ulong)r * (ulong)hidden_size;

    __local float s_sg[16];
    uint n4 = hidden_size >> 2; // 1664 -> max 7 iterations per thread (256 * 7 = 1792)

    float4 buf[7];
    float sum_d = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        uint i = tid + j * 256u;
        if (i < n4) {
            float4 d = vload4(i, del);
            if (split_k > 1u) {
                d += vload4(i, del + (ulong)split_stride);
                if (split_k > 2u) {
                    d += vload4(i, del + (ulong)split_stride * 2ul);
                }
            }
            buf[j] = d;
            sum_d += dot(d, d);
        }
    }

    float sg_d = sub_group_reduce_add(sum_d);
    if (lane == 0u) s_sg[sg] = sg_d;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
        float tot = sub_group_reduce_add(s_sg[lane]);
        if (lane == 0u) s_sg[0] = rsqrt(tot / (float)hidden_size + eps_post);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_post = s_sg[0];

    float sum_r = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        uint i = tid + j * 256u;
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
    if (lane == 0u) s_sg[sg] = sg_r;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
        float tot = sub_group_reduce_add(s_sg[lane]);
        if (lane == 0u) s_sg[0] = rsqrt(tot / (float)hidden_size + eps_pre);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_pre = s_sg[0];

    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        uint i = tid + j * 256u;
        if (i < n4) {
            float4 wp = vload4(i, w_pre);
            vstore4(buf[j] * (inv_pre * wp), i, ho);
        }
    }
}
