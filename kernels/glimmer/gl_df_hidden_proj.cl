/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Transposed XMX FP16 DPAS DFlash-2 CandidateSelector Hidden Projection.
 *
 * Computes `out[num_slots, rank] = X_f16[num_slots, H] @ W_bf16[rank, H]^T` via hardware Xe2 XMX FP16 DPAS:
 *   - Transposed formulation `C[2, 16] = W[2, K] @ X^T[K, 16]` maps the 15 draft slots directly onto the
 *     16 SIMD lanes (N=16) and the 2 output rows onto M=0..1 -> ONE `f16_f16_matrix_mad_k16` computes
 *     ALL 2 rows x ALL 15 slots x 16 K-dims (480 FMAs) in 1 instruction with ZERO subgroup reductions!
 *   - All 8 SGs split K=6656 into 8 contiguous chunks (`52` K16 blocks = `26` K32 pairs per SG), using
 *     64B coalesced `block_read_us2` on W and contiguous `vload8` on L1-hot `X_f16` (VNNI-native!).
 *
 * Launch grid: groups_x = ceil(rank / 2) (128), groups_y = 1, groups_z = 1, local = (128, 1, 1) (128-GRF, 0 B spill).
 * Descriptor: unchanged ABI.
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline ushort bf16_to_f16_u(ushort h) {
    return as_ushort((half)as_float((uint)h << 16));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_df_hidden_proj(
    __global const ulong * restrict desc
) {
    __global float *out_f32       = (__global float *)desc[0];
    __global const uint *x_u32    = (__global const uint *)desc[1];
    __global const ushort *w_bf16 = (__global const ushort *)desc[2];
    uint num_slots                = (uint)(desc[3] & 0xFFFFFFFFul);
    uint hidden_size              = (uint)(desc[3] >> 32);
    uint rank                     = (uint)(desc[4] & 0xFFFFFFFFul);

    uint sg   = get_sub_group_id();       // 0..7 -> 8 K-splits
    uint lane = get_sub_group_local_id(); // 0..15 -> draft slot 0..14
    uint row0 = get_group_id(0) * 2u;
    uint row1 = row0 + 1u;

    __local float s_red[2][8][16]; // 1,024 B

    float8 acc = (float8)(0.0f);

    if (row0 < rank) {
        uint h_u32   = hidden_size >> 1;
        uint k16_tot = hidden_size >> 4;
        uint k16_per = (k16_tot + 7u) >> 3;
        uint k16_beg = sg * k16_per;
        uint k16_end = min(k16_beg + k16_per, k16_tot);

        __global const ushort *wr0 = w_bf16 + (ulong)row0 * (ulong)hidden_size;
        __global const ushort *wr1 = (row1 < rank) ? (w_bf16 + (ulong)row1 * (ulong)hidden_size) : wr0;
        __global const uint *xs    = (lane < num_slots) ? (x_u32 + (ulong)lane * (ulong)h_u32) : x_u32;

        uint k16 = k16_beg;
        __attribute__((opencl_unroll_hint(1)))
        for (; k16 + 1u < k16_end; k16 += 2u) {
            uint k = k16 << 4;
            ushort2 w0p = intel_sub_group_block_read_us2(wr0 + (ulong)k);
            ushort2 w1p = (row1 < rank) ? intel_sub_group_block_read_us2(wr1 + (ulong)k) : (ushort2)(0u);

            uint8 xv0 = (lane < num_slots) ? vload8(0, xs + (ulong)(k16 * 8u)) : (uint8)(0u);
            uint8 xv1 = (lane < num_slots) ? vload8(0, xs + (ulong)((k16 + 1u) * 8u)) : (uint8)(0u);

            short8 a0 = as_short8((ushort8)(
                bf16_to_f16_u(w0p.s0), bf16_to_f16_u(w1p.s0), 0u, 0u, 0u, 0u, 0u, 0u
            ));
            short8 a1 = as_short8((ushort8)(
                bf16_to_f16_u(w0p.s1), bf16_to_f16_u(w1p.s1), 0u, 0u, 0u, 0u, 0u, 0u
            ));
            acc = intel_sub_group_f16_f16_matrix_mad_k16(a0, as_int8(xv0), acc);
            acc = intel_sub_group_f16_f16_matrix_mad_k16(a1, as_int8(xv1), acc);
        }
        if (k16 < k16_end) {
            uint k = k16 << 4;
            ushort w0s = wr0[(ulong)(k + lane)];
            ushort w1s = (row1 < rank) ? wr1[(ulong)(k + lane)] : 0u;
            uint8 xv0 = (lane < num_slots) ? vload8(0, xs + (ulong)(k16 * 8u)) : (uint8)(0u);
            short8 a0 = as_short8((ushort8)(
                bf16_to_f16_u(w0s), bf16_to_f16_u(w1s), 0u, 0u, 0u, 0u, 0u, 0u
            ));
            acc = intel_sub_group_f16_f16_matrix_mad_k16(a0, as_int8(xv0), acc);
        }
    }

    s_red[0][sg][lane] = acc.s0;
    s_red[1][sg][lane] = acc.s1;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < 2u && (row0 + sg) < rank && lane < num_slots) {
        float tot = s_red[sg][0][lane] + s_red[sg][1][lane] + s_red[sg][2][lane] + s_red[sg][3][lane]
                  + s_red[sg][4][lane] + s_red[sg][5][lane] + s_red[sg][6][lane] + s_red[sg][7][lane];
        out_f32[(ulong)lane * (ulong)rank + (ulong)(row0 + sg)] = tot;
    }
}
