/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) 16-Lane Parallel Batched LM Head Reduce (Mode 0 argmax, Mode 1 top-16).
 *
 * Launch grid: groups_x = B (1..16), groups_y = 1, groups_z = 1, local = (16, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 5 x u64):
 *   desc[0]: out_vals_ptr  (mode 0: float [B] or 0; mode 1: float [B, 16] sorted descending)
 *   desc[1]: out_ids_ptr   (mode 0: uint  [B];      mode 1: uint  [B, 16] sorted descending)
 *   desc[2]: part_vals_ptr (mode 0: float [B, grid_x]; mode 1: float [B, grid_x, 16] unsorted or sorted)
 *   desc[3]: part_ids_ptr  (mode 0: uint  [B, grid_x]; mode 1: uint  [B, grid_x, 16])
 *   desc[4]: (ulong)grid_x | ((ulong)mode << 32)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gl_lm_head_m16_reduce(
    __global const ulong * restrict desc
) {
    __global float *out_vals        = (__global float *)desc[0];
    __global uint *out_ids          = (__global uint *)desc[1];
    __global const float *part_vals = (__global const float *)desc[2];
    __global const uint *part_ids   = (__global const uint *)desc[3];
    uint grid_x                     = (uint)(desc[4] & 0xFFFFFFFFul);
    uint mode                       = (uint)(desc[4] >> 32);

    uint s    = get_group_id(0);
    uint lane = get_sub_group_local_id();

    if (mode == 0u) {
        __global const float *pv = part_vals + (ulong)s * (ulong)grid_x;
        __global const uint  *pi = part_ids  + (ulong)s * (ulong)grid_x;
        float bv = -1.0e30f;
        uint  bi = 0u;
        __attribute__((opencl_unroll_hint(1)))
        for (uint i = lane; i < grid_x; i += 16u) {
            float v = pv[i];
            if (v > bv) {
                bv = v;
                bi = pi[i];
            }
        }
        float mx = sub_group_reduce_max(bv);
        uint  id = sub_group_reduce_min((bv == mx) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) {
            out_ids[s] = id;
            if (out_vals != 0) out_vals[s] = mx;
        }
    } else {
        // 16-lane parallel merge of `grid_x x 16` unsorted candidates -> global descending-sorted top-16!
        __global const float *pv = part_vals + (ulong)s * (ulong)grid_x * 16ul;
        __global const uint  *pi = part_ids  + (ulong)s * (ulong)grid_x * 16ul;
        float tv     = -1.0e30f;
        uint  ti     = 0u;
        float thresh = -1.0e30f;

        __attribute__((opencl_unroll_hint(1)))
        for (uint g = 0u; g < grid_x; ++g) {
            ulong idx = (ulong)g * 16ul + (ulong)lane;
            float v   = pv[idx];
            uint  id  = pi[idx];
            while (sub_group_any(v > thresh)) {
                float mx    = sub_group_reduce_max(v);
                uint  wlane = sub_group_reduce_min((v == mx) ? lane : 16u);
                uint  mid   = sub_group_broadcast(id, wlane);
                uint  ins   = sub_group_reduce_min((mx > tv) ? lane : 16u);
                float sh_v  = intel_sub_group_shuffle_up(tv, tv, 1);
                uint  sh_i  = intel_sub_group_shuffle_up(ti, ti, 1);
                if (lane > ins) {
                    tv = sh_v;
                    ti = sh_i;
                } else if (lane == ins) {
                    tv = mx;
                    ti = mid;
                }
                thresh = sub_group_broadcast(tv, 15u);
                if (lane == wlane) v = -1.0e30f;
            }
        }
        out_vals[(ulong)s * 16ul + (ulong)lane] = tv;
        out_ids[(ulong)s * 16ul + (ulong)lane]  = ti;
    }
}
