/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Fast FP32 -> FP16 Activation Pack (`gl_f32_to_f16`).
 *
 * Converts `x_f32[0..total_elems)` multiplied by `x_pre` into `x_f16[0..total_elems)` so Xe2
 * hardware 2D block reads (`intel_sub_group_2d_block_read_16b_8r16x2c`) can stream activations
 * directly from L1 cache with zero SLM staging and zero redundant conversion across WGs.
 *
 * Launch grid: groups_x = ceil(total_elems / 1024), groups_y = 1, groups_z = 1, local = (256, 1, 1).
 * Descriptor (`__global const ulong *desc`, 4 x u64):
 *   desc[0]: out_f16_ptr (ushort [total_elems])
 *   desc[1]: in_f32_ptr  (float  [total_elems])
 *   desc[2]: (ulong)total_elems | ((ulong)as_uint(x_pre) << 32)
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_f32_to_f16(
    __global const ulong * restrict desc
) {
    __global ushort *out_f16    = (__global ushort *)desc[0];
    __global const float *in_f32 = (__global const float *)desc[1];
    uint total_elems            = (uint)(desc[2] & 0xFFFFFFFFul);
    float x_pre                 = as_float((uint)(desc[2] >> 32));

    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id();
    uint i4  = get_group_id(0) * 256u + tid;
    uint n4  = total_elems >> 2;
    if (i4 >= n4) return;

    float4 v = vload4(i4, in_f32) * x_pre;
    vstore4(as_ushort4(convert_half4(v)), i4, out_f16);
}
