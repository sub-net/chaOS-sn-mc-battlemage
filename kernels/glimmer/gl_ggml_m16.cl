/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Tile16x256 SOA M=2..128 XMX FP16 DPAS GGML GEMM.
 *
 * Compiled once per `QTYPE=0..12` via `-DQTYPE=N` (128-GRF, 0 spill, XMX DPAS).
 * Handles both `M=2..16` DFlash-2 verify (`groups_y = 1`) and `M=17..128` prefill (`groups_y = ceil(M/16)`),
 * with `out_col_off` and `out_row_stride` to write directly into `QKVG` / `GATE_UP` / `SPLIT_DELTA`!
 *
 * Launch grid: groups_x = ceil(N / 128), groups_y = ceil(M / 16), groups_z = split_k, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 8 x u64):
 *   desc[0]: out_f32_ptr  (float [split_k, M, out_row_stride])
 *   desc[1]: x_f16_ptr    (ushort [M, K])
 *   desc[2]: w_soa_ptr    (Tile16x256 SOA weights)
 *   desc[3]: tables_ptr   (32 KiB GGML_TABLES blob)
 *   desc[4]: (ulong)M | ((ulong)N << 32)
 *   desc[5]: (ulong)K | ((ulong)split_k << 32)
 *   desc[6]: (ulong)out_col_off | ((ulong)out_row_stride << 32)
 */

#include "ggml_tile16.h"

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_ggml_m16(
    __global const ulong * restrict desc
) {
    __global float *out_f32         = (__global float *)desc[0];
    __global const ushort *x_f16    = (__global const ushort *)desc[1];
    __global const uchar *w_soa     = (__global const uchar *)desc[2];
    __global const uint *tables_u32 = (__global const uint *)desc[3];
    uint M                          = (uint)(desc[4] & 0xFFFFFFFFul);
    uint N                          = (uint)(desc[4] >> 32);
    uint K                          = (uint)(desc[5] & 0xFFFFFFFFul);
    uint split_k                    = (uint)(desc[5] >> 32);
    uint out_col_off                = (uint)(desc[6] & 0xFFFFFFFFul);
    uint out_row_stride             = (uint)(desc[6] >> 32);

#ifdef GGML_M64
    // M-inner (`groups_x = ceil(M/64)`), N-outer (`groups_y = ceil(N/128)`):
    // Keeps all M-tiles for the same N-stripe resident in L2 simultaneously,
    // cutting prefill DRAM weight reads by ~2x on M=128!
    uint wg_m = get_group_id(0);
    uint wg_n = get_group_id(1);
#else
    uint wg_n = get_group_id(0);
    uint wg_m = get_group_id(1);
#endif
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

    uint n_tiles = N >> 4;
    uint nt_raw  = wg_n * 8u + sg;
    if (nt_raw >= n_tiles) return;

    uint nb_tot   = K >> 8;
    uint nb_start = (sk * nb_tot) / split_k;
    uint nb_end   = ((sk + 1u) * nb_tot) / split_k;

    int xb     = (int)(K * 2u);
    int m_i    = (int)M;
#ifdef GGML_M64
    int m_base = (int)(wg_m * 64u);
#else
    int m_base = (int)(wg_m * 16u);
#endif

    __global const uchar *wt = w_soa + (ulong)nt_raw * (ulong)nb_tot * TILE_BYTES;

    float8 c0 = (float8)(0.0f);
    float8 c1 = (float8)(0.0f);
#ifdef GGML_M64
    float8 c2 = (float8)(0.0f);
    float8 c3 = (float8)(0.0f);
    float8 c4 = (float8)(0.0f);
    float8 c5 = (float8)(0.0f);
    float8 c6 = (float8)(0.0f);
    float8 c7 = (float8)(0.0f);
#endif

    __attribute__((opencl_unroll_hint(1)))
    for (uint nb = nb_start; nb < nb_end; ++nb) {
        ggml_dpas_tile256(
            wt + (ulong)nb * TILE_BYTES,
            x_f16, xb, m_i, m_base, (int)(nb << 8),
            tables_u32,
#if QTYPE == QT_IQ4_XS
            s_kv,
#elif defined(HAS_SLM_LUT2)
            s_lut,
#endif
            &c0, &c1
#ifdef GGML_M64
            , &c2, &c3, &c4, &c5, &c6, &c7
#endif
        );
    }

    ulong c_base = (ulong)out_col_off + (ulong)(nt_raw * 16u);
    __global uint *out_sk = (__global uint *)(out_f32 + (ulong)sk * (ulong)M * (ulong)out_row_stride);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint r0 = (uint)(m_base + r);
        uint r1 = (uint)(m_base + r + 8);
        if (r0 < M) intel_sub_group_block_write(out_sk + (ulong)r0 * (ulong)out_row_stride + c_base, as_uint(c0[r]));
        if (r1 < M) intel_sub_group_block_write(out_sk + (ulong)r1 * (ulong)out_row_stride + c_base, as_uint(c1[r]));
#ifdef GGML_M64
        uint r2 = (uint)(m_base + r + 16);
        uint r3 = (uint)(m_base + r + 24);
        uint r4 = (uint)(m_base + r + 32);
        uint r5 = (uint)(m_base + r + 40);
        uint r6 = (uint)(m_base + r + 48);
        uint r7 = (uint)(m_base + r + 56);
        if (r2 < M) intel_sub_group_block_write(out_sk + (ulong)r2 * (ulong)out_row_stride + c_base, as_uint(c2[r]));
        if (r3 < M) intel_sub_group_block_write(out_sk + (ulong)r3 * (ulong)out_row_stride + c_base, as_uint(c3[r]));
        if (r4 < M) intel_sub_group_block_write(out_sk + (ulong)r4 * (ulong)out_row_stride + c_base, as_uint(c4[r]));
        if (r5 < M) intel_sub_group_block_write(out_sk + (ulong)r5 * (ulong)out_row_stride + c_base, as_uint(c5[r]));
        if (r6 < M) intel_sub_group_block_write(out_sk + (ulong)r6 * (ulong)out_row_stride + c_base, as_uint(c6[r]));
        if (r7 < M) intel_sub_group_block_write(out_sk + (ulong)r7 * (ulong)out_row_stride + c_base, as_uint(c7[r]));
#endif
    }
}
