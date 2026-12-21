/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) SwiGLU activation (`inter = 19968`).
 *
 * Computes `out[r, i] = silu(gate_up[r, i]) * gate_up[r, inter + i]`.
 * Launch grid: groups_x = ceil(inter / 256), groups_y = B, groups_z = 1, local = (256, 1, 1).
 *
 * Descriptor (`__global const ulong *desc`, 3 x u64):
 *   desc[0]: out_f32_ptr     (float [B, inter])
 *   desc[1]: gate_up_f32_ptr (float [B, 2 * inter])
 *   desc[2]: (ulong)inter_size
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_swiglu(
    __global const ulong * restrict desc
) {
    __global float *out_f32         = (__global float *)desc[0];
    __global const float *gate_up   = (__global const float *)desc[1];
    uint inter                      = (uint)(desc[2] & 0xFFFFFFFFul);

    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id();
    uint idx = get_group_id(0) * 256u + tid;
    uint r   = get_group_id(1);
    if (idx >= inter) return;

    __global const float *gr = gate_up + (ulong)r * (ulong)(2u * inter);
    float g = gr[idx];
    float u = gr[inter + idx];
    float silu = g / (1.0f + native_exp(-g));
    out_f32[(ulong)r * (ulong)inter + (ulong)idx] = silu * u;
}
