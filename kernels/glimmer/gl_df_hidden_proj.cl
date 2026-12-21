/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 CandidateSelector Hidden Projection (BF16).
 *
 * Computes `out[15, 256] = X[15, 6656] @ W_bf16[256, 6656]^T` for `DF_XN[1..15]`.
 * 8 SIMD16 subgroups per WG (`local = (128, 1, 1)`), 1 row per subgroup -> 32 WGs = 256 rows.
 *
 * Launch grid: groups_x = 32, groups_y = 1, groups_z = 1, local = (128, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 5 x u64):
 *   desc[0]: out_f32_ptr  (float [15, 256])
 *   desc[1]: x_f32_ptr    (float [15, 6656], points to DF_XN + 1 * H)
 *   desc[2]: w_bf16_ptr   (ushort [256, 6656])
 *   desc[3]: (ulong)num_slots | ((ulong)hidden_size << 32)
 *   desc[4]: (ulong)rank
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_df_hidden_proj(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const float *x_f32   = (__global const float *)desc[1];
    __global const uint *w_u32    = (__global const uint *)desc[2];
    uint num_slots                = (uint)(desc[3] & 0xFFFFFFFFul);
    uint hidden_size              = (uint)(desc[3] >> 32);
    uint rank                     = (uint)(desc[4] & 0xFFFFFFFFul);

    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint row  = get_group_id(0) * 8u + sg;
    if (row >= rank) return;

    __global const uint *wr = w_u32 + (ulong)row * (ulong)(hidden_size >> 1);

    float acc[15];
    #pragma unroll
    for (uint s = 0u; s < 15u; ++s) acc[s] = 0.0f;

    uint n4 = hidden_size >> 2;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = lane; i < n4; i += 16u) {
        uint2 wb = vload2(i, wr);
        float w0 = bf16_to_f32((ushort)(wb.s0 & 0xFFFFu));
        float w1 = bf16_to_f32((ushort)(wb.s0 >> 16));
        float w2 = bf16_to_f32((ushort)(wb.s1 & 0xFFFFu));
        float w3 = bf16_to_f32((ushort)(wb.s1 >> 16));
        #pragma unroll
        for (uint s = 0u; s < 15u; ++s) {
            if (s < num_slots) {
                float4 xv = vload4(i, x_f32 + (ulong)s * (ulong)hidden_size);
                acc[s] = fma(xv.s0, w0, fma(xv.s1, w1, fma(xv.s2, w2, fma(xv.s3, w3, acc[s]))));
            }
        }
    }

    #pragma unroll
    for (uint s = 0u; s < 15u; ++s) {
        if (s < num_slots) {
            float v = sub_group_reduce_add(acc[s]);
            if (lane == 0u) out_f32[(ulong)s * (ulong)rank + (ulong)row] = v;
        }
    }
}
