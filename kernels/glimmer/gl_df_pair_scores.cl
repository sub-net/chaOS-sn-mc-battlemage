/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Vectorized DFlash-2 CandidateSelector Bilinear Pair Scores.
 *
 * Computes `scores[e, p, c] = cand_vals[e, c] + dot(pred_cb[pred(e, p)] * sel_h[e], succ_cb[cand_ids[e, c]])`
 * using 256B coalesced `intel_sub_group_block_read_us8` (2 block reads for `rank = 256` instead of 16 32B loads!).
 *
 * Launch grid: groups_x = 15, groups_y = 16, groups_z = 1, local = (256, 1, 1) (128-GRF, 0 B spill).
 * Descriptor: unchanged ABI.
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
    if (rank == 256u) {
        ushort8 v0 = intel_sub_group_block_read_us8(succ_row);
        ushort8 v1 = intel_sub_group_block_read_us8(succ_row + 128u);
        dot_v = fma(s_ph[  0u + lane], bf16_to_f32(v0.s0), dot_v);
        dot_v = fma(s_ph[ 16u + lane], bf16_to_f32(v0.s1), dot_v);
        dot_v = fma(s_ph[ 32u + lane], bf16_to_f32(v0.s2), dot_v);
        dot_v = fma(s_ph[ 48u + lane], bf16_to_f32(v0.s3), dot_v);
        dot_v = fma(s_ph[ 64u + lane], bf16_to_f32(v0.s4), dot_v);
        dot_v = fma(s_ph[ 80u + lane], bf16_to_f32(v0.s5), dot_v);
        dot_v = fma(s_ph[ 96u + lane], bf16_to_f32(v0.s6), dot_v);
        dot_v = fma(s_ph[112u + lane], bf16_to_f32(v0.s7), dot_v);
        dot_v = fma(s_ph[128u + lane], bf16_to_f32(v1.s0), dot_v);
        dot_v = fma(s_ph[144u + lane], bf16_to_f32(v1.s1), dot_v);
        dot_v = fma(s_ph[160u + lane], bf16_to_f32(v1.s2), dot_v);
        dot_v = fma(s_ph[176u + lane], bf16_to_f32(v1.s3), dot_v);
        dot_v = fma(s_ph[192u + lane], bf16_to_f32(v1.s4), dot_v);
        dot_v = fma(s_ph[208u + lane], bf16_to_f32(v1.s5), dot_v);
        dot_v = fma(s_ph[224u + lane], bf16_to_f32(v1.s6), dot_v);
        dot_v = fma(s_ph[240u + lane], bf16_to_f32(v1.s7), dot_v);
    } else {
        __attribute__((opencl_unroll_hint(1)))
        for (uint k = lane; k < rank; k += 16u) {
            dot_v = fma(s_ph[k], bf16_to_f32(succ_row[k]), dot_v);
        }
    }
    dot_v = sub_group_reduce_add(dot_v);
    if (lane == 0u) {
        scores_out[((ulong)e * 16ul + (ulong)p) * 16ul + (ulong)c] =
            cand_v[(ulong)e * 16ul + (ulong)c] + dot_v;
    }
}
