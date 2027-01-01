/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) Fused RMSNorm + RoPE kernel (Milestone 4).
 *
 * Computes per-row RMSNorm followed by half-split Rotary Position Embedding (RoPE):
 *   x_norm[i] = X[row, i] * rsqrt(mean(X[row, :]^2) + eps) * W[i]
 *   For each head (head_dim = 128, half_d = 64) and pair (i, i + 64):
 *     theta = (pos_offset + row) * 10000^(-2*i / head_dim)
 *     Y[row, i]      = x_norm[i] * cos(theta) - x_norm[i + 64] * sin(theta)
 *     Y[row, i + 64] = x_norm[i] * sin(theta) + x_norm[i + 64] * cos(theta)
 *
 * Constraints:
 *   - 128 GRF mode, 0 B register spills, 0 B SLM, 0 barriers, 32 B inline payload.
 *   - H multiple of 128 (head_dim fixed at 128).
 *   - Launch grid: groups_x = M (rows), groups_y = 1, groups_z = 1, local = (16, 1, 1).
 *   - `dims_packed` = H | (head_dim << 16).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void rmsnorm_rope(
    __global const ushort * restrict X,
    __global const ushort * restrict W,
    __global ushort *       restrict Y,
    uint dims_packed,
    uint pos_offset
) {
    uint row = get_group_id(0);
    uint lane = get_sub_group_local_id();

    uint H = dims_packed & 0xFFFFu;
    uint head_dim = dims_packed >> 16;
    uint half_d = head_dim >> 1;
    uint num_heads = H / head_dim;

    ulong row_base = (ulong)row * (ulong)H;

    // Pass 1: FP32 sum of squares across row using SIMD16 subgroup reduction.
    float sum_sq = 0.0f;
    for (uint col = lane; col < H; col += 16u) {
        float v = (float)as_half(X[row_base + col]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = sub_group_reduce_add(sum_sq);
    float inv_rms = native_rsqrt(sum_sq / (float)H + 1e-6f);

    float pos = (float)(pos_offset + row);
    // 10000^(-2*i / head_dim) = 2^(-2 * log2(10000) * i / head_dim), log2(10000) = 13.28771238
    float neg_two_log2_theta_over_hd = (-2.0f * 13.28771238f) / (float)head_dim;

    // Pass 2: Fused gamma scale + RoPE rotation per head (half-split layout).
    for (uint h = 0u; h < num_heads; ++h) {
        uint h_off = h * head_dim;
        for (uint i = lane; i < half_d; i += 16u) {
            uint j = i + half_d;
            float a = (float)as_half(X[row_base + h_off + i]) * inv_rms * (float)as_half(W[h_off + i]);
            float b = (float)as_half(X[row_base + h_off + j]) * inv_rms * (float)as_half(W[h_off + j]);

            float freq = native_exp2((float)i * neg_two_log2_theta_over_hd);
            float theta = pos * freq;
            float s = native_sin(theta);
            float c = native_cos(theta);

            Y[row_base + h_off + i] = as_ushort((half)(a * c - b * s));
            Y[row_base + h_off + j] = as_ushort((half)(a * s + b * c));
        }
    }
}
