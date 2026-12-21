/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 Side-1 Post-Conv + Residual Add + RMSNorm.
 *
 * Reduces `split_k` (`1..3`) partials of `sub_in`, applies side-1 2-tap group-16 post-conv
 * (`base[2, c] + coeff[r, 2, g]` on `r`, `base[3, c] + coeff[r, 3, g]` on `r - 1`), adds to
 * `res_inout[r, c]`, and applies un-offset RMSNorm (`eps = 1e-5`) into `h_out[r, c]`.
 *
 * Launch grid: groups_x = 16, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 8 x u64):
 *   desc[0]: res_inout_ptr  (float [16, H])
 *   desc[1]: h_out_ptr      (float [16, H])
 *   desc[2]: sub_in_ptr     (float [split_k, 16, H])
 *   desc[3]: coeff_in_ptr   (float [16, 1664])
 *   desc[4]: base_bf16_ptr  (ushort [4, H])
 *   desc[5]: norm_w_ptr     (float [H])
 *   desc[6]: (ulong)hidden_size | ((ulong)as_uint(eps) << 32)
 *   desc[7]: (ulong)split_k | ((ulong)split_stride_f32 << 32)
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_df_conv2_post_add_norm(
    __global const ulong * restrict desc
) {
    __global float *res_inout        = (__global float *)desc[0];
    __global float *h_out            = (__global float *)desc[1];
    __global const float *sub_in     = (__global const float *)desc[2];
    __global const float *coeff_in   = (__global const float *)desc[3];
    __global const ushort *base_bf16 = (__global const ushort *)desc[4];
    __global const float *norm_w     = (__global const float *)desc[5];
    uint hidden_size                 = (uint)(desc[6] & 0xFFFFFFFFul);
    float eps                        = as_float((uint)(desc[6] >> 32));
    uint split_k                     = (uint)(desc[7] & 0xFFFFFFFFul);
    uint split_stride                = (uint)(desc[7] >> 32);

    uint r    = get_group_id(0); // 0..15
    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint tid  = sg * 16u + lane;

    const uint groups = hidden_size >> 4; // 416
    const uint pdim   = groups * 4u;      // 1664
    uint sk           = (split_k > 1u) ? split_k : 1u;

    __local float s_c2[416];
    __local float s_c3[416];
    __local float s_sg[16];

    __global const float *cr = coeff_in + (ulong)r * (ulong)pdim;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < groups; i += 256u) {
        s_c2[i] = cr[2u * groups + i];
        s_c3[i] = cr[3u * groups + i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global float *res         = res_inout + (ulong)r * (ulong)hidden_size;
    __global const float *s_cur = sub_in + (ulong)r * (ulong)hidden_size;
    __global const float *s_prv = (r > 0u) ? (sub_in + (ulong)(r - 1u) * (ulong)hidden_size) : s_cur;
    __global const ushort *b2   = base_bf16 + 2ul * (ulong)hidden_size;
    __global const ushort *b3   = base_bf16 + 3ul * (ulong)hidden_size;

    uint n4 = hidden_size >> 2;
    float4 buf[7];
    float sum_sq = 0.0f;

    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        uint i = tid + j * 256u;
        if (i < n4) {
            uint c0 = i << 2;
            uint g  = c0 >> 4; // 4 contiguous floats share the same group-16!
            float c2 = s_c2[g];
            float4 cur = vload4(i, s_cur);
            for (uint s = 1u; s < sk; ++s) {
                cur += vload4(i, s_cur + (ulong)s * (ulong)split_stride);
            }
            float4 w0 = (float4)(
                bf16_to_f32(b2[c0 + 0u]) + c2, bf16_to_f32(b2[c0 + 1u]) + c2,
                bf16_to_f32(b2[c0 + 2u]) + c2, bf16_to_f32(b2[c0 + 3u]) + c2
            );
            float4 cv = w0 * cur;
            if (r > 0u) {
                float c3 = s_c3[g];
                float4 prv = vload4(i, s_prv);
                for (uint s = 1u; s < sk; ++s) {
                    prv += vload4(i, s_prv + (ulong)s * (ulong)split_stride);
                }
                float4 w1 = (float4)(
                    bf16_to_f32(b3[c0 + 0u]) + c3, bf16_to_f32(b3[c0 + 1u]) + c3,
                    bf16_to_f32(b3[c0 + 2u]) + c3, bf16_to_f32(b3[c0 + 3u]) + c3
                );
                cv = fma(w1, prv, cv);
            }
            float4 nr = vload4(i, res) + cv;
            vstore4(nr, i, res);
            buf[j] = nr;
            sum_sq += dot(nr, nr);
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
    __global float *ho = h_out + (ulong)r * (ulong)hidden_size;
    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        uint i = tid + j * 256u;
        if (i < n4) {
            float4 nw = vload4(i, norm_w);
            vstore4(buf[j] * (inv * nw), i, ho);
        }
    }
}
