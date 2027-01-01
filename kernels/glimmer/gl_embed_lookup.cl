/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) NVFP4 embed_tokens lookup + scaleless RMSNorm.
 *
 * Matches `CHGL4NV4` v1 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`):
 *   - Looks up `tok_ids[r]` in raw ModelOpt NVFP4 `embed_tokens` (`[V, H/2]` E2M1 + `[V, H/16]` FP8 E4M3FN)
 *   - Dequantizes with `w_s2` and applies scaleless RMSNorm (`eps = 1e-5`) when `apply_norm != 0`
 *
 * Launch grid: groups_x = B, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: out_f32_ptr  (float [B, H])
 *   desc[1]: tok_ids_ptr  (uint [B])
 *   desc[2]: w_data_ptr   (uchar [V, H/2])
 *   desc[3]: w_scales_ptr (uchar [V, H/16])
 *   desc[4]: (ulong)as_uint(w_s2) | ((ulong)apply_norm << 32)
 *   desc[5]: (ulong)hidden_size | ((ulong)vocab_size << 32)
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

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_embed_lookup(
    __global const ulong * restrict desc
) {
    __global float *out_f32         = (__global float *)desc[0];
    __global const uint *tok_ids    = (__global const uint *)desc[1];
    __global const uchar *w_data    = (__global const uchar *)desc[2];
    __global const uchar *w_scales  = (__global const uchar *)desc[3];
    float w_s2                      = as_float((uint)(desc[4] & 0xFFFFFFFFul));
    uint apply_norm                 = (uint)(desc[4] >> 32);
    uint hidden_size                = (uint)(desc[5] & 0xFFFFFFFFul);
    uint vocab_size                 = (uint)(desc[5] >> 32);

    uint r    = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    uint tok = tok_ids[r];
    if (tok >= vocab_size) tok = 0u;

    ulong row_d_off = (ulong)tok * (ulong)(hidden_size >> 1);
    ulong row_s_off = (ulong)tok * (ulong)(hidden_size >> 4);
    __global const uchar *row_d = w_data + row_d_off;
    __global const uchar *row_s = w_scales + row_s_off;
    __global float *dst = out_f32 + (ulong)r * (ulong)hidden_size;

    __local float s_sg[16];
    float sum_sq = 0.0f;
    uint n_blk16 = hidden_size >> 4;

    __attribute__((opencl_unroll_hint(1)))
    for (uint blk = tid; blk < n_blk16; blk += 256u) {
        float sc = ue4m3_to_f32((uint)row_s[blk]) * w_s2;
        __global const uchar *bp = row_d + (ulong)blk * 8ul;
        __global float *dp = dst + (ulong)blk * 16ul;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint b = (uint)bp[j];
            float v0 = e2m1_to_f32(b & 0xFu) * sc;
            float v1 = e2m1_to_f32(b >> 4) * sc;
            dp[j * 2u + 0u] = v0;
            dp[j * 2u + 1u] = v1;
            sum_sq = fma(v0, v0, fma(v1, v1, sum_sq));
        }
    }

    if (apply_norm != 0u) {
        float sg_s = sub_group_reduce_add(sum_sq);
        if (lane == 0u) s_sg[sg] = sg_s;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg == 0u) {
            float tot = sub_group_reduce_add(s_sg[lane]);
            if (lane == 0u) s_sg[0] = rsqrt(tot / (float)hidden_size + 1.0e-5f);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float inv = s_sg[0];
        __attribute__((opencl_unroll_hint(1)))
        for (uint i = tid; i < hidden_size; i += 256u) {
            dst[i] *= inv;
        }
    }
}
