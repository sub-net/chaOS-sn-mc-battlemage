/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Tile16x256 SOA Direct-FP16 Split-K GGML Decode Matvec.
 *
 * Compiled once per `QTYPE=0..12` via `-DQTYPE=N` (zero branch divergence, 128-GRF, 0 spill).
 * Supports `out_col_off` and `out_row_stride` so separate projections (`q/k/v/gate`, `ffn_gate/up`)
 * write directly into the exact same `QKVG` (`[sk, B, 8704]`) and `GATE_UP` (`[1, B, 39936]`) buffers
 * used by the shared RMSNorm/RoPE/GQA/SwiGLU kernels!
 *
 * Launch grid: groups_x = ceil(N / 128), groups_y = B, groups_z = split_k, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 8 x u64):
 *   desc[0]: out_f32_ptr  (float [split_k, B, out_row_stride])
 *   desc[1]: x_f16_ptr    (ushort [B, K])
 *   desc[2]: w_soa_ptr    (Tile16x256 SOA weights)
 *   desc[3]: tables_ptr   (32 KiB GGML_TABLES blob)
 *   desc[4]: (ulong)N | ((ulong)K << 32)
 *   desc[5]: (ulong)grid_x | ((ulong)split_k << 32)
 *   desc[6]: (ulong)B | ((ulong)out_col_off << 32)
 *   desc[7]: (ulong)out_row_stride
 */

#include "ggml_tile16.h"

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_ggml_matvec(
    __global const ulong * restrict desc
) {
    __global float *out_f32         = (__global float *)desc[0];
    __global const uint *x_u32      = (__global const uint *)desc[1];
    __global const uchar *w_soa     = (__global const uchar *)desc[2];
    __global const uint *tables_u32 = (__global const uint *)desc[3];
    uint N                          = (uint)(desc[4] & 0xFFFFFFFFul);
    uint K                          = (uint)(desc[4] >> 32);
    uint grid_x                     = (uint)(desc[5] & 0xFFFFFFFFul);
    uint split_k                    = (uint)(desc[5] >> 32);
    uint B                          = (uint)(desc[6] & 0xFFFFFFFFul);
    uint out_col_off                = (uint)(desc[6] >> 32);
    uint out_row_stride             = (uint)(desc[7] & 0xFFFFFFFFul);

    uint wg   = get_group_id(0);
    uint r    = get_group_id(1);
    uint sk   = get_group_id(2);
    uint sg   = get_sub_group_id();       // 0..7
    uint tid  = sg * 16u + get_sub_group_local_id();
#if QTYPE == QT_IQ4_XS
    __local half s_kv[16];
    ggml_load_iq4xs_lut(tid, s_kv);
#elif defined(HAS_SLM_LUT2)
    __local uint2 s_lut[SLM_LUT_ELEMS];
    ggml_load_slm_lut2(tid, tables_u32, s_lut);
#endif

    uint nb_tot   = K >> 8;
    uint nb_start = (sk * nb_tot) / split_k;
    uint nb_end   = ((sk + 1u) * nb_tot) / split_k;

    __global const uint *xr = x_u32 + (ulong)r * (ulong)(K >> 1);
    __global uint *orow     = (__global uint *)(
        out_f32 + ((ulong)sk * (ulong)B + (ulong)r) * (ulong)out_row_stride + (ulong)out_col_off
    );

    uint n_tiles     = N >> 4;
    uint tile_stride = grid_x * 8u;
    ulong row_tile_bytes = (ulong)nb_tot * TILE_BYTES;

    __attribute__((opencl_unroll_hint(1)))
    for (uint nt = wg * 8u + sg; nt < n_tiles; nt += tile_stride) {
        __global const uchar *wt = w_soa + (ulong)nt * row_tile_bytes;
        float acc = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint nb = nb_start; nb < nb_end; ++nb) {
            acc += ggml_dot_tile256(
                wt + (ulong)nb * TILE_BYTES, xr + (ulong)(nb << 7), tables_u32
#if QTYPE == QT_IQ4_XS
                , s_kv
#elif defined(HAS_SLM_LUT2)
                , s_lut
#endif
            );
        }
        intel_sub_group_block_write(orow + nt * 16u, as_uint(acc));
    }
}
