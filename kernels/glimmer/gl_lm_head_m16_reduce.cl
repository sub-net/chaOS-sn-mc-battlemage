/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) Batched LM Head Reduce (Mode 0 argmax, Mode 1 top-16).
 *
 * Launch grid: groups_x = B (1..16), groups_y = 1, groups_z = 1, local = (16, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: out_vals_ptr  (mode 0: float [B] or 0; mode 1: float [B, 16])
 *   desc[1]: out_ids_ptr   (mode 0: uint  [B];      mode 1: uint  [B, 16])
 *   desc[2]: part_vals_ptr (mode 0: float [B, grid_x]; mode 1: float [B, grid_x, 16])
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

    __local float s_v[16];
    __local uint  s_i[16];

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
        s_v[lane] = bv;
        s_i[lane] = bi;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane == 0u) {
            float best_v = s_v[0];
            uint  best_i = s_i[0];
            #pragma unroll
            for (uint k = 1u; k < 16u; ++k) {
                if (s_v[k] > best_v) {
                    best_v = s_v[k];
                    best_i = s_i[k];
                }
            }
            out_ids[s] = best_i;
            if (out_vals != 0) out_vals[s] = best_v;
        }
    } else {
        // Merge `grid_x x 16` sorted candidates -> global sorted top-16 for draft slot `s`.
        s_v[lane] = -1.0e30f;
        s_i[lane] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        __global const float *pv = part_vals + (ulong)s * (ulong)grid_x * 16ul;
        __global const uint  *pi = part_ids  + (ulong)s * (ulong)grid_x * 16ul;
        if (lane == 0u) {
            for (uint g = 0u; g < grid_x; ++g) {
                uint base = g * 16u;
                for (uint k = 0u; k < 16u; ++k) {
                    float v = pv[base + k];
                    if (v <= s_v[15]) break; // per-WG list is sorted descending!
                    uint id = pi[base + k];
                    int pos = 15;
                    while (pos > 0 && v > s_v[pos - 1]) {
                        s_v[pos] = s_v[pos - 1];
                        s_i[pos] = s_i[pos - 1];
                        --pos;
                    }
                    s_v[pos] = v;
                    s_i[pos] = id;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        out_vals[(ulong)s * 16ul + (ulong)lane] = s_v[lane];
        out_ids[(ulong)s * 16ul + (ulong)lane]  = s_i[lane];
    }
}
