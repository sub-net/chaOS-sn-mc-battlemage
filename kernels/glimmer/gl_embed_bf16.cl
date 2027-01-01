/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) BF16 embed_tokens lookup + scaleless RMSNorm.
 *
 * Used by `CHGL3RCO` (GSQ-RCO GGUF keeps exact BF16 `token_embd.weight [V, H]`).
 * Launch grid: groups_x = B, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 5 x u64):
 *   desc[0]: out_f32_ptr   (float [B, H])
 *   desc[1]: tok_ids_ptr   (uint [B])
 *   desc[2]: embed_bf16    (ushort [V, H])
 *   desc[3]: (ulong)apply_norm | ((ulong)hidden_size << 32)
 *   desc[4]: (ulong)vocab_size
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_embed_bf16(
    __global const ulong * restrict desc
) {
    __global float *out_f32        = (__global float *)desc[0];
    __global const uint *tok_ids   = (__global const uint *)desc[1];
    __global const ushort *emb_bf16 = (__global const ushort *)desc[2];
    uint apply_norm                = (uint)(desc[3] & 0xFFFFFFFFul);
    uint hidden_size               = (uint)(desc[3] >> 32);
    uint vocab_size                = (uint)(desc[4] & 0xFFFFFFFFul);

    uint r    = get_group_id(0);
    uint sg   = get_sub_group_id();       // 0..15
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    uint tok = tok_ids[r];
    if (tok >= vocab_size) tok = 0u;

    __global const ushort *src = emb_bf16 + (ulong)tok * (ulong)hidden_size;
    __global float *dst        = out_f32  + (ulong)r   * (ulong)hidden_size;

    __local float s_sg[16];
    float sum_sq = 0.0f;

    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < hidden_size; i += 256u) {
        float v = as_float((uint)src[i] << 16);
        dst[i] = v;
        sum_sq = fma(v, v, sum_sq);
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
