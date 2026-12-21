/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) W4A16 NVFP4 XMX DPAS Prefill GEMM (`CHGL4NV4` v1).
 *
 * Computes `C[M, N] (FP32) = w_s2 * X[M, K] (FP32) * dequant_nvfp4(W[N, K])^T` directly from raw
 * ModelOpt NVFP4 weights using native Xe2 FP16 systolic XMX DPAS (`intel_sub_group_f16_f16_matrix_mad_k16`):
 *   - Macro-tile: 32M x 64N x 32K across 8 SIMD16 subgroups (`local = (128, 1, 1)`)
 *   - 4 M-SGs (8 rows each = 32M) x 2 N-SGs (32 cols each = 64N); each SG holds 2 float8 accumulators
 *   - Cooperative SLM staging (`s_x[32 * 32]` = 2 KiB + `s_w[32 * 64]` = 4 KiB -> 6 KiB total SLM,
 *     well below the 32 KiB Xe2 occupancy cliff!) with on-the-fly E2M1 + FP8 block-16 dequantization
 *   - 128 GRF mode (64 hardware threads/Xe2-core), 0 B register spills, handles arbitrary M >= 1
 *
 * Constraints: N multiple of 64, K multiple of 32 (all Glimmer dims satisfy this).
 * Launch grid: groups_x = N / 64, groups_y = ceil(M / 32), groups_z = 1, local = (128, 1, 1).
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: out_f32_ptr  (float [M, N])
 *   desc[1]: x_f32_ptr    (float [M, K])
 *   desc[2]: w_data_ptr   (uchar [N, K/2])
 *   desc[3]: w_scales_ptr (uchar [N, K/16])
 *   desc[4]: (ulong)M | ((ulong)N << 32)
 *   desc[5]: (ulong)K | ((ulong)as_uint(w_s2) << 32)
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float e2m1_to_f32(uint nib) {
    uint mag = nib & 7u;
    uint bits = (mag >= 2u)
        ? ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22))
        : ((mag == 1u) ? 0x3F000000u : 0u);
    return as_float(bits | ((nib & 8u) << 28));
}

static inline float ue4m3_to_f32(uint b) {
    uint mag = b & 0x7Fu;
    if (mag == 0u || mag == 0x7Fu) return 0.0f;
    if (mag < 8u) return (float)mag * (1.0f / 512.0f);
    return as_float((((mag >> 3) + 120u) << 23) | ((mag & 7u) << 20));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_nvfp4_gemm_prefill(
    __global const ulong * restrict desc
) {
    __global float *out_f32        = (__global float *)desc[0];
    __global const float *x_f32    = (__global const float *)desc[1];
    __global const uint *w_data    = (__global const uint *)desc[2];
    __global const uchar *w_scales = (__global const uchar *)desc[3];
    uint M                         = (uint)(desc[4] & 0xFFFFFFFFul);
    uint N                         = (uint)(desc[4] >> 32);
    uint K                         = (uint)(desc[5] & 0xFFFFFFFFul);
    float w_s2                     = as_float((uint)(desc[5] >> 32));

    uint wg_n = get_group_id(0);
    uint wg_m = get_group_id(1);
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint tid  = sg * 16u + lane;

    uint m_base = wg_m * 32u;
    uint n_base = wg_n * 64u;
    uint sg_n   = sg & 1u;  // 0..1 -> 32 cols each
    uint sg_m   = sg >> 1;  // 0..3 -> 8 rows each

    // 6 KiB SLM: s_x[32 rows][32 K] + s_w[32 K][64 cols] (half)
    __local ushort s_x[32 * 32];
    __local ushort s_w[32 * 64];

    float8 acc0 = (float8)(0.0f);
    float8 acc1 = (float8)(0.0f);

    uint k_u32_stride = K >> 3;
    uint k_sc_stride  = K >> 4;

    __attribute__((opencl_unroll_hint(1)))
    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        // 1. Cooperative load of X[m_base..m_base+32, k0..k0+32]: 128 threads x 8 floats = 1024 elems.
        uint xm_row = tid >> 2;         // 0..31
        uint xk_off = (tid & 3u) * 8u;  // 0, 8, 16, 24
        uint gm = m_base + xm_row;
        if (gm < M) {
            __global const float *xp = x_f32 + (ulong)gm * (ulong)K + (ulong)(k0 + xk_off);
            float4 v0 = vload4(0, xp);
            float4 v1 = vload4(1, xp);
            uint dst = xm_row * 32u + xk_off;
            s_x[dst + 0u] = as_ushort((half)v0.s0);
            s_x[dst + 1u] = as_ushort((half)v0.s1);
            s_x[dst + 2u] = as_ushort((half)v0.s2);
            s_x[dst + 3u] = as_ushort((half)v0.s3);
            s_x[dst + 4u] = as_ushort((half)v1.s0);
            s_x[dst + 5u] = as_ushort((half)v1.s1);
            s_x[dst + 6u] = as_ushort((half)v1.s2);
            s_x[dst + 7u] = as_ushort((half)v1.s3);
        } else {
            uint dst = xm_row * 32u + xk_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) s_x[dst + j] = 0u;
        }

        // 2. Cooperative NVFP4 dequant of W[n_base..n_base+64, k0..k0+32] -> transposed s_w[32][64]:
        //    128 threads = 64 rows x 2 block-16 halves (each thread decodes 16 weights = 1 block-16!).
        uint wn_loc = tid >> 1;          // 0..63
        uint half_k = tid & 1u;          // 0 or 1 (k0 + 0..15 or k0 + 16..31)
        uint gn     = n_base + wn_loc;
        uint blk    = (k0 >> 4) + half_k;
        if (gn < N) {
            uint2 w2 = vload2(blk, w_data + (ulong)gn * (ulong)k_u32_stride);
            float sc = ue4m3_to_f32((uint)w_scales[(ulong)gn * (ulong)k_sc_stride + (ulong)blk]);
            uint kk0 = half_k * 16u;
            uint wlo = w2.s0;
            uint whi = w2.s1;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                s_w[(kk0 + j) * 64u + wn_loc]      = as_ushort((half)(e2m1_to_f32((wlo >> (j * 4u)) & 0xFu) * sc));
                s_w[(kk0 + 8u + j) * 64u + wn_loc] = as_ushort((half)(e2m1_to_f32((whi >> (j * 4u)) & 0xFu) * sc));
            }
        } else {
            uint kk0 = half_k * 16u;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) s_w[(kk0 + j) * 64u + wn_loc] = 0u;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Execute 2 K=16 XMX DPAS steps (s_x[8, 16] x s_w[16, 32] -> 2 x float8).
        uint sm_row0 = sg_m * 8u;
        uint sn_col0 = sg_n * 32u + lane;
        uint sn_col1 = sn_col0 + 16u;

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 16u) {
            short8 a_frag = as_short8((ushort8)(
                s_x[(sm_row0 + 0u) * 32u + ks + lane],
                s_x[(sm_row0 + 1u) * 32u + ks + lane],
                s_x[(sm_row0 + 2u) * 32u + ks + lane],
                s_x[(sm_row0 + 3u) * 32u + ks + lane],
                s_x[(sm_row0 + 4u) * 32u + ks + lane],
                s_x[(sm_row0 + 5u) * 32u + ks + lane],
                s_x[(sm_row0 + 6u) * 32u + ks + lane],
                s_x[(sm_row0 + 7u) * 32u + ks + lane]
            ));
            int8 b0 = (int8)(
                (int)((uint)s_w[(ks +  0u) * 64u + sn_col0] | ((uint)s_w[(ks +  1u) * 64u + sn_col0] << 16)),
                (int)((uint)s_w[(ks +  2u) * 64u + sn_col0] | ((uint)s_w[(ks +  3u) * 64u + sn_col0] << 16)),
                (int)((uint)s_w[(ks +  4u) * 64u + sn_col0] | ((uint)s_w[(ks +  5u) * 64u + sn_col0] << 16)),
                (int)((uint)s_w[(ks +  6u) * 64u + sn_col0] | ((uint)s_w[(ks +  7u) * 64u + sn_col0] << 16)),
                (int)((uint)s_w[(ks +  8u) * 64u + sn_col0] | ((uint)s_w[(ks +  9u) * 64u + sn_col0] << 16)),
                (int)((uint)s_w[(ks + 10u) * 64u + sn_col0] | ((uint)s_w[(ks + 11u) * 64u + sn_col0] << 16)),
                (int)((uint)s_w[(ks + 12u) * 64u + sn_col0] | ((uint)s_w[(ks + 13u) * 64u + sn_col0] << 16)),
                (int)((uint)s_w[(ks + 14u) * 64u + sn_col0] | ((uint)s_w[(ks + 15u) * 64u + sn_col0] << 16))
            );
            int8 b1 = (int8)(
                (int)((uint)s_w[(ks +  0u) * 64u + sn_col1] | ((uint)s_w[(ks +  1u) * 64u + sn_col1] << 16)),
                (int)((uint)s_w[(ks +  2u) * 64u + sn_col1] | ((uint)s_w[(ks +  3u) * 64u + sn_col1] << 16)),
                (int)((uint)s_w[(ks +  4u) * 64u + sn_col1] | ((uint)s_w[(ks +  5u) * 64u + sn_col1] << 16)),
                (int)((uint)s_w[(ks +  6u) * 64u + sn_col1] | ((uint)s_w[(ks +  7u) * 64u + sn_col1] << 16)),
                (int)((uint)s_w[(ks +  8u) * 64u + sn_col1] | ((uint)s_w[(ks +  9u) * 64u + sn_col1] << 16)),
                (int)((uint)s_w[(ks + 10u) * 64u + sn_col1] | ((uint)s_w[(ks + 11u) * 64u + sn_col1] << 16)),
                (int)((uint)s_w[(ks + 12u) * 64u + sn_col1] | ((uint)s_w[(ks + 13u) * 64u + sn_col1] << 16)),
                (int)((uint)s_w[(ks + 14u) * 64u + sn_col1] | ((uint)s_w[(ks + 15u) * 64u + sn_col1] << 16))
            );
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(a_frag, b0, acc0);
            acc1 = intel_sub_group_f16_f16_matrix_mad_k16(a_frag, b1, acc1);
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    uint out_m0 = m_base + sg_m * 8u;
    uint out_c0 = n_base + sg_n * 32u + lane;
    uint out_c1 = out_c0 + 16u;
    #define STORE_R(IDX, COMP) do { \
        uint _gm = out_m0 + (IDX); \
        if (_gm < M) { \
            if (out_c0 < N) out_f32[(ulong)_gm * (ulong)N + (ulong)out_c0] = acc0.COMP * w_s2; \
            if (out_c1 < N) out_f32[(ulong)_gm * (ulong)N + (ulong)out_c1] = acc1.COMP * w_s2; \
        } \
    } while (0)
    STORE_R(0u, s0);
    STORE_R(1u, s1);
    STORE_R(2u, s2);
    STORE_R(3u, s3);
    STORE_R(4u, s4);
    STORE_R(5u, s5);
    STORE_R(6u, s6);
    STORE_R(7u, s7);
    #undef STORE_R
}
