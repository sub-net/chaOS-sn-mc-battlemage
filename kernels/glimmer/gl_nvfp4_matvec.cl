/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) W4A16 NVFP4 Decode Matvec (`CHGL4NV4` v1).
 *
 * Computes `out[r, n] = w_s2 * sum_k x[r, k] * dequant_nvfp4(W[n, k])` directly from raw ModelOpt
 * NVFP4 (`E2M1` nibbles `[N, K/2]` + `FP8 E4M3FN` block-16 scales `[N, K/16]`):
 *   - 8 SIMD16 subgroups per workgroup (`local = (128, 1, 1)` -> 8 output rows per WG)
 *   - Each subgroup's 16 lanes cooperatively read 16 contiguous NVFP4 block-16 chunks (`128 B`
 *     coalesced cache-line burst of E2M1 + `16 B` of FP8 scales) per iteration
 *   - 128 GRF mode (64 hardware threads/Xe2-core), 0 B SLM, 0 barriers, 0 B register spills
 *
 * Constraints: K multiple of 256 (all Glimmer dims: 4096, 6656, 19968 satisfy this).
 * Launch grid: groups_x = ceil(N / 8), groups_y = B, groups_z = 1, local = (128, 1, 1).
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: out_f32_ptr  (float [B, N])
 *   desc[1]: x_f32_ptr    (float [B, K])
 *   desc[2]: w_data_ptr   (uchar [N, K/2])
 *   desc[3]: w_scales_ptr (uchar [N, K/16])
 *   desc[4]: (ulong)N | ((ulong)K << 32)
 *   desc[5]: (ulong)as_uint(w_s2)
 */

static inline float e2m1_to_f32(uint nib) {
    uint mag = nib & 7u;
    uint bits = (mag >= 2u)
        ? ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22))
        : ((mag == 1u) ? 0x3F000000u : 0u);
    return as_float(bits | ((nib & 8u) << 28));
}

static inline float ue4m3_to_f32(uint b) {
    uint mag = b & 0x7Fu;
    if (mag == 0u || mag == 0x7Fu) return 0.0f;
    if (mag < 8u) return (float)mag * (1.0f / 512.0f);
    return as_float((((mag >> 3) + 120u) << 23) | ((mag & 7u) << 20));
}

static inline float dot_e2m1_u32_f4x2(uint packed, float4 x0, float4 x1) {
    float s = e2m1_to_f32(packed & 0xFu) * x0.s0;
    s = fma(e2m1_to_f32((packed >>  4) & 0xFu), x0.s1, s);
    s = fma(e2m1_to_f32((packed >>  8) & 0xFu), x0.s2, s);
    s = fma(e2m1_to_f32((packed >> 12) & 0xFu), x0.s3, s);
    s = fma(e2m1_to_f32((packed >> 16) & 0xFu), x1.s0, s);
    s = fma(e2m1_to_f32((packed >> 20) & 0xFu), x1.s1, s);
    s = fma(e2m1_to_f32((packed >> 24) & 0xFu), x1.s2, s);
    s = fma(e2m1_to_f32((packed >> 28) & 0xFu), x1.s3, s);
    return s;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_nvfp4_matvec(
    __global const ulong * restrict desc
) {
    __global float *out_f32        = (__global float *)desc[0];
    __global const float *x_f32    = (__global const float *)desc[1];
    __global const uint *w_data    = (__global const uint *)desc[2];
    __global const uchar *w_scales = (__global const uchar *)desc[3];
    uint N                         = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                         = (uint)(desc[4] >> 32);
    float w_s2                     = as_float((uint)(desc[5] & 0xFFFFFFFFul));

    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint row  = get_group_id(0) * 8u + sg;
    uint r    = get_group_id(1);
    if (row >= N) return;

    uint n_blk16 = K >> 4;
    __global const float *xr  = x_f32 + (ulong)r * (ulong)K;
    __global const uint *wr   = w_data + (ulong)row * (ulong)(K >> 3);
    __global const uchar *sr  = w_scales + (ulong)row * (ulong)n_blk16;

    float acc = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint blk = lane; blk < n_blk16; blk += 16u) {
        uint2 w2 = vload2(blk, wr);
        float sc = ue4m3_to_f32((uint)sr[blk]);
        uint k4 = blk << 2;
        float4 x0 = vload4(k4 + 0u, xr);
        float4 x1 = vload4(k4 + 1u, xr);
        float4 x2 = vload4(k4 + 2u, xr);
        float4 x3 = vload4(k4 + 3u, xr);
        float bsum = dot_e2m1_u32_f4x2(w2.s0, x0, x1) + dot_e2m1_u32_f4x2(w2.s1, x2, x3);
        acc = fma(bsum, sc, acc);
    }

    float tot = sub_group_reduce_add(acc);
    if (lane == 0u) {
        out_f32[(ulong)r * (ulong)N + (ulong)row] = tot * w_s2;
    }
}
