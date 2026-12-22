/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) 4x-Occupancy Direct-FP16 DFlash-2 CandidateSelector Hidden Projection.
 *
 * Computes `out[15, 256] = X_f16[15, 6656] @ W_bf16[256, 6656]^T` directly from `X_F16` (already written by
 * layer-4 `gl_df_conv2_post_add_norm`!), cutting activation traffic 2x and quadrupling occupancy (`32 -> 128` WGs):
 *   - `local = (128, 1, 1)` (`8` SGs/WG = `2` output rows x `4` K-splits -> `128` WGs = `1,024` SGs!)
 *   - `480 B` SLM (`s_red[120]` floats), 1 barrier, `128-GRF`, `0` spills, `0` scratch.
 *
 * Launch grid: groups_x = ceil(rank / 2) (128), groups_y = 1, groups_z = 1, local = (128, 1, 1).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_df_hidden_proj(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const uint *x_u32    = (__global const uint *)desc[1];
    __global const uint *w_u32    = (__global const uint *)desc[2];
    uint num_slots                = (uint)(desc[3] & 0xFFFFFFFFul);
    uint hidden_size              = (uint)(desc[3] >> 32);
    uint rank                     = (uint)(desc[4] & 0xFFFFFFFFul);

    uint sg     = get_sub_group_id();       // 0..7
    uint lane   = get_sub_group_local_id(); // 0..15
    uint sg_row = sg >> 2;                  // 0 or 1
    uint k_sl   = sg & 3u;                  // 0..3
    uint row    = get_group_id(0) * 2u + sg_row;

    __local float s_red[120]; // 2 rows x 4 k_splits x 15 slots = 480 B

    float acc[15];
    #pragma unroll
    for (uint s = 0u; s < 15u; ++s) acc[s] = 0.0f;

    if (row < rank) {
        uint h_u32 = hidden_size >> 1;
        __global const uint *wr = w_u32 + (ulong)row * (ulong)h_u32;
        uint n4 = hidden_size >> 2;
        __attribute__((opencl_unroll_hint(1)))
        for (uint i = k_sl * 16u + lane; i < n4; i += 64u) {
            uint2 wb = vload2(i, wr);
            float w0 = bf16_to_f32((ushort)(wb.s0 & 0xFFFFu));
            float w1 = bf16_to_f32((ushort)(wb.s0 >> 16));
            float w2 = bf16_to_f32((ushort)(wb.s1 & 0xFFFFu));
            float w3 = bf16_to_f32((ushort)(wb.s1 >> 16));
            #pragma unroll
            for (uint s = 0u; s < 15u; ++s) {
                if (s < num_slots) {
                    uint2 xu = vload2(i, x_u32 + (ulong)s * (ulong)h_u32);
                    half2 h0 = as_half2(xu.s0);
                    half2 h1 = as_half2(xu.s1);
                    acc[s] = fma((float)h0.s0, w0, fma((float)h0.s1, w1, fma((float)h1.s0, w2, fma((float)h1.s1, w3, acc[s]))));
                }
            }
        }
    }

    #pragma unroll
    for (uint s = 0u; s < 15u; ++s) {
        float v = sub_group_reduce_add(acc[s]);
        if (lane == 0u) {
            s_red[(sg_row * 4u + k_sl) * 15u + s] = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (k_sl == 0u && row < rank && lane < num_slots) {
        uint base = sg_row * 60u + lane;
        float tot = s_red[base] + s_red[base + 15u] + s_red[base + 30u] + s_red[base + 45u];
        out_f32[(ulong)lane * (ulong)rank + (ulong)row] = tot;
    }
}
