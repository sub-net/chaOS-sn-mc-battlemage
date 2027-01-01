/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Full-Vocab LM Head Argmax Reduce (Part 2).
 *
 * Reduces `grid_x` `(part_vals, part_ids)` pairs from `gl_lm_head_part.cl` into final winning
 * `out_tok[0]` (uint) and `out_logit[0]` (float).
 *
 * Launch grid: groups_x = 1, groups_y = 1, groups_z = 1, local = (16, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 5 x u64):
 *   desc[0]: out_tok_ptr   (uint [1])
 *   desc[1]: out_logit_ptr (float [1])
 *   desc[2]: part_vals_ptr (float [grid_x])
 *   desc[3]: part_ids_ptr  (uint [grid_x])
 *   desc[4]: (ulong)grid_x
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gl_lm_head_reduce(
    __global const ulong * restrict desc
) {
    __global uint *out_tok          = (__global uint *)desc[0];
    __global float *out_logit       = (__global float *)desc[1];
    __global const float *part_vals = (__global const float *)desc[2];
    __global const uint *part_ids   = (__global const uint *)desc[3];
    uint grid_x                     = (uint)(desc[4] & 0xFFFFFFFFul);

    uint lane = get_sub_group_local_id();
    float bv = -1.0e30f;
    uint bi  = 0u;
    __attribute__((opencl_unroll_hint(1)))
    for (uint i = lane; i < grid_x; i += 16u) {
        float v = part_vals[i];
        uint id = part_ids[i];
        if (v > bv) {
            bv = v;
            bi = id;
        }
    }

    __local float s_v[16];
    __local uint s_i[16];
    s_v[lane] = bv;
    s_i[lane] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lane == 0u) {
        float best_v = s_v[0];
        uint best_i  = s_i[0];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) {
            if (s_v[k] > best_v) {
                best_v = s_v[k];
                best_i = s_i[k];
            }
        }
        out_tok[0]   = best_i;
        out_logit[0] = best_v;
    }
}
