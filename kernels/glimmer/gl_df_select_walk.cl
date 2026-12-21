/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 CandidateSelector Lattice Walk.
 *
 * Walks the `15 x 16 x 16` bilinear score lattice (with optional Zero-Entropy Gumbel-Max noise
 * matching the target verify kernel's exact per-slot seed!) and writes `draft_ids[0..16]`:
 *   `draft_ids[0] = anchor_tok`, `draft_ids[1..15] = selected draft tokens`.
 *
 * Launch grid: groups_x = 1, groups_y = 1, groups_z = 1, local = (16, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 7 x u64):
 *   desc[0]: draft_ids_out_ptr (uint [16])
 *   desc[1]: scores_in_ptr     (float [15, 16, 16])
 *   desc[2]: cand_ids_ptr      (uint  [15, 16])
 *   desc[3]: (ulong)anchor_tok | ((ulong)num_slots << 32)
 *   desc[4]: (ulong)as_uint(out_mult) | ((ulong)as_uint(softcap) << 32)
 *   desc[5]: (ulong)as_uint(inv_temp)
 *   desc[6]: rng_seed (u64)
 */

static inline float gumbel_noise(ulong seed, uint idx) {
    ulong z = seed + (ulong)idx * 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z ^= (z >> 31);
    float u = fmax((float)(z >> 40) * (1.0f / 16777216.0f), 1.0e-7f);
    u = fmin(u, 1.0f - 1.0e-7f);
    return -log(-log(u));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void gl_df_select_walk(
    __global const ulong * restrict desc
) {
    __global uint *draft_ids     = (__global uint *)desc[0];
    __global const float *scores = (__global const float *)desc[1];
    __global const uint *cand_id = (__global const uint *)desc[2];
    uint anchor_tok              = (uint)(desc[3] & 0xFFFFFFFFul);
    uint num_slots               = (uint)(desc[3] >> 32);
    float out_mult               = as_float((uint)(desc[4] & 0xFFFFFFFFul));
    float softcap                = as_float((uint)(desc[4] >> 32));
    float inv_temp               = as_float((uint)(desc[5] & 0xFFFFFFFFul));
    ulong base_seed              = desc[6];

    uint lane = get_sub_group_local_id(); // 0..15
    if (lane == 0u) {
        draft_ids[0] = anchor_tok;
    }

    __local float s_v[16];
    uint cur_p = 0u;

    __attribute__((opencl_unroll_hint(1)))
    for (uint e = 0u; e < num_slots; ++e) {
        float val = scores[((ulong)e * 16ul + (ulong)cur_p) * 16ul + (ulong)lane];
        if (inv_temp > 0.0f) {
            uint tok = cand_id[(ulong)e * 16ul + (ulong)lane];
            // Target verify slot `e` samples draft_ids[e + 1] using slot `e` seed!
            ulong sd = base_seed ^ ((ulong)e * 0x517CC1B727220A95ul);
            float sv = val * out_mult;
            if (softcap > 0.0f) sv = softcap * tanh(sv / softcap);
            val = sv * inv_temp + gumbel_noise(sd, tok);
        }
        s_v[lane] = val;
        barrier(CLK_LOCAL_MEM_FENCE);

        uint best_c = 0u;
        float best_v = s_v[0];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) {
            if (s_v[k] > best_v) {
                best_v = s_v[k];
                best_c = k;
            }
        }
        if (lane == 0u) {
            draft_ids[e + 1u] = cand_id[(ulong)e * 16ul + (ulong)best_c];
        }
        cur_p = best_c;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
