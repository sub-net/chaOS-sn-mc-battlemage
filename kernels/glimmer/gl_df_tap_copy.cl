/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 Target Tap Capture (`gl_df_tap_copy`).
 *
 * Copies completed target layer residual `res_in[r, 0..H)` into `taps_out[r, slot_idx * H .. +H)`
 * for `slot_idx in 0..5` (target layers `[1, 13, 25, 37, 49]`).
 *
 * Launch grid: groups_x = B, groups_y = 1, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 4 x u64):
 *   desc[0]: taps_out_ptr (float [B, 5 * H])
 *   desc[1]: res_in_ptr   (float [B, H])
 *   desc[2]: (ulong)slot_idx | ((ulong)hidden_size << 32)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_df_tap_copy(
    __global const ulong * restrict desc
) {
    __global float *taps_out     = (__global float *)desc[0];
    __global const float *res_in = (__global const float *)desc[1];
    uint slot_idx                = (uint)(desc[2] & 0xFFFFFFFFul);
    uint hidden_size             = (uint)(desc[2] >> 32);

    uint r   = get_group_id(0);
    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id();
    uint n4  = hidden_size >> 2;

    __global const float *src = res_in + (ulong)r * (ulong)hidden_size;
    __global float *dst       = taps_out + ((ulong)r * 5ul + (ulong)slot_idx) * (ulong)hidden_size;

    __attribute__((opencl_unroll_hint(1)))
    for (uint i = tid; i < n4; i += 256u) {
        vstore4(vload4(i, src), i, dst);
    }
}
