/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) 512-Thread DFlash-2 Side-1 Post-Conv + Residual Add + RMSNorm + Fused Aux Out.
 *
 * Uses `local = (512, 1, 1)` (`32` SGs/WG -> `buf[4]` instead of `buf[7]`), doubling per-core occupancy
 * on all 10 DFlash-2 drafter norm launches!
 * High 2 bits of `desc[7]` low 32b (`aux_mode = split_k_raw >> 30`):
 *   - `0`: FP32 `h_out` only (`desc[8]` not read)
 *   - `1`: also writes BF16 `aux_out[r, c]` (`desc[8]`) for zero-barrier `gl_df_conv2_proj_pre`
 *   - `2`: also writes FP16 `aux_out[r - 1, c]` (`desc[8]`) for `r >= 1` (feeds `LM_HEAD_M16_PART` directly!)
 *
 * Launch grid: groups_x = 16, groups_y = 1, groups_z = 1, local = (512, 1, 1) (128-GRF, 0 B spill).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(512, 1, 1)))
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
    uint sk_raw                      = (uint)(desc[7] & 0xFFFFFFFFul);
    uint split_stride                = (uint)(desc[7] >> 32);

    uint aux_mode = sk_raw >> 30;
    uint split_k  = sk_raw & 0x3FFFFFFFu;
    __global ushort *aux_out = (aux_mode != 0u) ? ((__global ushort *)desc[8]) : (__global ushort *)0;

    uint r    = get_group_id(0);          // 0..15
    uint sg   = get_sub_group_id();       // 0..31
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;          // 0..511

    const uint groups = hidden_size >> 4; // 416
    const uint pdim   = groups * 4u;      // 1664
    uint sk           = (split_k > 1u) ? split_k : 1u;

    __local float s_c2[416];
    __local float s_c3[416];
    __local float s_sg[32];

    __global const float *cr = coeff_in + (ulong)r * (ulong)pdim;
    if (tid < groups) {
        s_c2[tid] = cr[2u * groups + tid];
        s_c3[tid] = cr[3u * groups + tid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    __global float *res         = res_inout + (ulong)r * (ulong)hidden_size;
    __global const float *s_cur = sub_in + (ulong)r * (ulong)hidden_size;
    __global const float *s_prv = (r > 0u) ? (sub_in + (ulong)(r - 1u) * (ulong)hidden_size) : s_cur;
    __global const uint *b2_u32 = (__global const uint *)(base_bf16 + 2ul * (ulong)hidden_size);
    __global const uint *b3_u32 = (__global const uint *)(base_bf16 + 3ul * (ulong)hidden_size);

    uint n4 = hidden_size >> 2;
    float4 buf[4];
    float sum_sq = 0.0f;

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i = tid + j * 512u;
        if (i < n4) {
            uint g = i >> 2;
            float c2 = s_c2[g];
            float4 cur = vload4(i, s_cur);
            for (uint s = 1u; s < sk; ++s) {
                cur += vload4(i, s_cur + (ulong)s * (ulong)split_stride);
            }
            uint2 b2v = vload2(i, b2_u32);
            float4 w0 = (float4)(
                bf16_to_f32((ushort)(b2v.s0 & 0xFFFFu)) + c2, bf16_to_f32((ushort)(b2v.s0 >> 16)) + c2,
                bf16_to_f32((ushort)(b2v.s1 & 0xFFFFu)) + c2, bf16_to_f32((ushort)(b2v.s1 >> 16)) + c2
            );
            float4 cv = w0 * cur;
            if (r > 0u) {
                float c3 = s_c3[g];
                float4 prv = vload4(i, s_prv);
                for (uint s = 1u; s < sk; ++s) {
                    prv += vload4(i, s_prv + (ulong)s * (ulong)split_stride);
                }
                uint2 b3v = vload2(i, b3_u32);
                float4 w1 = (float4)(
                    bf16_to_f32((ushort)(b3v.s0 & 0xFFFFu)) + c3, bf16_to_f32((ushort)(b3v.s0 >> 16)) + c3,
                    bf16_to_f32((ushort)(b3v.s1 & 0xFFFFu)) + c3, bf16_to_f32((ushort)(b3v.s1 >> 16)) + c3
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
        float tot = sub_group_reduce_add(s_sg[lane] + s_sg[lane + 16u]);
        if (lane == 0u) s_sg[0] = rsqrt(tot / (float)hidden_size + eps);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float inv = s_sg[0];
    __global float *ho = h_out + (ulong)r * (ulong)hidden_size;
    __global ushort *ao_bf16 = (aux_mode == 1u) ? (aux_out + (ulong)r * (ulong)hidden_size) : (__global ushort *)0;
    __global ushort *ao_f16  = (aux_mode == 2u && r >= 1u) ? (aux_out + (ulong)(r - 1u) * (ulong)hidden_size) : (__global ushort *)0;

    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        uint i = tid + j * 512u;
        if (i < n4) {
            float4 nw = vload4(i, norm_w);
            float4 nv = buf[j] * (inv * nw);
            vstore4(nv, i, ho);
            if (aux_mode == 1u) {
                ushort4 bh = (ushort4)(
                    f32_to_bf16(nv.s0), f32_to_bf16(nv.s1),
                    f32_to_bf16(nv.s2), f32_to_bf16(nv.s3)
                );
                vstore4(bh, i, ao_bf16);
            } else if (aux_mode == 2u && r >= 1u) {
                vstore4(as_ushort4(convert_half4(nv)), i, ao_f16);
            }
        }
    }
}
