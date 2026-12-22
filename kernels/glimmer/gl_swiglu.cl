/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) SwiGLU activation with optional direct FP16 output.
 *
 * Computes `out[r, i] = silu(gate_up[r, i]) * gate_up[r, inter + i]`.
 * High 32b of `desc[2]` selects FP16 direct output (`X_F16`), eliminating 52 `gl_f32_to_f16` dispatches!
 * Launch grid: groups_x = ceil(inter / 256), groups_y = B, groups_z = 1, local = (256, 1, 1).
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_swiglu(
    __global const ulong * restrict desc
) {
    __global float *out_f32         = (__global float *)desc[0];
    __global ushort *out_f16        = (__global ushort *)desc[0];
    __global const float *gate_up   = (__global const float *)desc[1];
    uint inter                      = (uint)(desc[2] & 0xFFFFFFFFul);
    uint out_is_f16                 = (uint)(desc[2] >> 32);

    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id();
    uint idx = get_group_id(0) * 256u + tid;
    uint r   = get_group_id(1);
    if (idx >= inter) return;

    __global const float *gr = gate_up + (ulong)r * (ulong)(2u * inter);
    float g = gr[idx];
    float u = gr[inter + idx];
    float y = (g / (1.0f + native_exp(-g))) * u;
    ulong oidx = (ulong)r * (ulong)inter + (ulong)idx;
    if (out_is_f16 != 0u) {
        out_f16[oidx] = as_ushort((half)y);
    } else {
        out_f32[oidx] = y;
    }
}
