/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) DFlash-2 CandidateSelector Bilinear Pair Scores.
 *
 * Computes `scores[e, p, c] = cand_vals[e, c] + dot(pred_cb[pred(e, p)] * sel_h[e], succ_cb[cand_ids[e, c]])`
 * where `pred(0, p) = anchor_tok` and `pred(e > 0, p) = cand_ids[e - 1, p]`.
 *
 * Launch grid: groups_x = 15, groups_y = 16, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 * Descriptor (`__global const ulong *desc`, 9 x u64):
 *   desc[0]: scores_out_ptr   (float [15, 16, 16])
 *   desc[1]: cand_vals_ptr    (float [15, 16])
 *   desc[2]: cand_ids_ptr     (uint  [15, 16])
 *   desc[3]: sel_h_ptr        (float [15, 256])
 *   desc[4]: pred_cb_bf16_ptr (ushort [V, 256])
 *   desc[5]: succ_cb_bf16_ptr (ushort [V, 256])
 *   desc[6]: (ulong)anchor_tok | ((ulong)num_slots << 32)
 *   desc[7]: (ulong)rank
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void gl_df_pair_scores(
    __global const ulong * restrict desc
) {
    __global float *scores_out     = (__global float *)desc[0];
    __global const float *cand_v   = (__global const float *)desc[1];
    __global const uint *cand_id   = (__global const uint *)desc[2];
    __global const float *sel_h    = (__global const float *)desc[3];
    __global const ushort *pred_cb = (__global const ushort *)desc[4];
    __global const ushort *succ_cb = (__global const ushort *)desc[5];
    uint anchor_tok                = (uint)(desc[6] & 0xFFFFFFFFul);
    uint num_slots                 = (uint)(desc[6] >> 32);
    uint rank                      = (uint)(desc[7] & 0xFFFFFFFFul);

    uint e = get_group_id(0); // 0..14
    uint p = get_group_id(1); // 0..15
    if (e >= num_slots || (e == 0u && p > 0u)) return;

    uint sg   = get_sub_group_id();       // 0..15 -> 1 subgroup per candidate c!
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    uint pred_tok = (e == 0u) ? anchor_tok : cand_id[(ulong)(e - 1u) * 16ul + (ulong)p];
    __global const ushort *pred_row = pred_cb + (ulong)pred_tok * (ulong)rank;
    __global const float  *h_row    = sel_h + (ulong)e * (ulong)rank;

    __local float s_ph[256];
    if (tid < rank) {
        s_ph[tid] = bf16_to_f32(pred_row[tid]) * h_row[tid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint c = sg; // 0..15
    uint cand_tok = cand_id[(ulong)e * 16ul + (ulong)c];
    __global const ushort *succ_row = succ_cb + (ulong)cand_tok * (ulong)rank;
    float dot_v = 0.0f;
    __attribute__((opencl_unroll_hint(1)))
    for (uint k = lane; k < rank; k += 16u) {
        dot_v = fma(s_ph[k], bf16_to_f32(succ_row[k]), dot_v);
    }
    dot_v = sub_group_reduce_add(dot_v);
    if (lane == 0u) {
        scores_out[((ulong)e * 16ul + (ulong)p) * 16ul + (ulong)c] =
            cand_v[(ulong)e * 16ul + (ulong)c] + dot_v;
    }
}
