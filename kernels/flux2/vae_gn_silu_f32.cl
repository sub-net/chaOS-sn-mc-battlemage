/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) F32 NCHW GroupNorm + optional SiLU for AlphaVAE.
 *
 * Computes GroupNorm(num_groups=32, eps=1e-6, affine=True) + optional SiLU on `[C, H, W]` F32.
 * Launch grid: groups_x = num_groups (32), groups_y = 1, local = (16, 4, 1) (64 threads per group).
 *
 * Descriptor (`__global const ulong *desc`, 7 x u64):
 *   desc[0]: x_ptr (F32 [C, H, W])
 *   desc[1]: gamma_ptr (F32 [C])
 *   desc[2]: beta_ptr (F32 [C])
 *   desc[3]: out_ptr (F32 [C, H, W])
 *   desc[4]: (ulong)C | ((ulong)H << 32)
 *   desc[5]: (ulong)W | ((ulong)num_groups << 32)
 *   desc[6]: (ulong)flags | ((ulong)as_uint(eps) << 32)  (bit0: 1 = apply SiLU)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void vae_gn_silu_f32(
    __global const ulong * restrict desc
) {
    __global const float *x     = (__global const float *)desc[0];
    __global const float *gamma = (__global const float *)desc[1];
    __global const float *beta  = (__global const float *)desc[2];
    __global float *out         = (__global float *)desc[3];
    uint C                      = (uint)(desc[4] & 0xFFFFFFFFul);
    uint H                      = (uint)(desc[4] >> 32);
    uint W                      = (uint)(desc[5] & 0xFFFFFFFFul);
    uint num_groups             = (uint)(desc[5] >> 32);
    uint flags                  = (uint)(desc[6] & 0xFFFFFFFFul);
    float eps                   = as_float((uint)(desc[6] >> 32));

    uint g = get_group_id(0);
    if (g >= num_groups) {
        return;
    }

    uint ch_per_g = C / num_groups;
    uint c0       = g * ch_per_g;
    uint hw       = H * W;
    uint elems    = ch_per_g * hw;

    uint sg  = get_sub_group_id();
    uint tid = sg * 16u + get_sub_group_local_id();
    long g_base = (long)c0 * (long)hw;

    float sum = 0.0f;
    for (uint i = tid; i < elems; i += 64u) {
        sum += x[g_base + (long)i];
    }
    float sg_sum = sub_group_reduce_add(sum);

    __local float smem[4];
    if (get_sub_group_local_id() == 0u) {
        smem[sg] = sg_sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float mean = (smem[0] + smem[1] + smem[2] + smem[3]) / (float)elems;

    float var_sum = 0.0f;
    for (uint i = tid; i < elems; i += 64u) {
        float diff = x[g_base + (long)i] - mean;
        var_sum += diff * diff;
    }
    float sg_var = sub_group_reduce_add(var_sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_local_id() == 0u) {
        smem[sg] = sg_var;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float inv_std = rsqrt((smem[0] + smem[1] + smem[2] + smem[3]) / (float)elems + eps);

    bool do_silu = (flags & 1u) != 0u;
    for (uint i = tid; i < elems; i += 64u) {
        uint lc = i / hw;
        uint c  = c0 + lc;
        float v = (x[g_base + (long)i] - mean) * inv_std * gamma[c] + beta[c];
        if (do_silu) {
            v = v / (1.0f + exp(-v));
        }
        out[g_base + (long)i] = v;
    }
}
