/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) XMX FP16 DPAS Q=16 DFlash-2 Bidirectional Window GQA (`32 Q / 8 KV`).
 *
 * Processes all 16 draft tokens simultaneously per Q head (`16x` KV ring cache reuse + native Xe2 XMX DPAS
 * for BOTH `S = Q @ K^T` and `O += P @ V`, plus direct FP16 output eliminating 5 `F32_TO_F16` launches!):
 *   - Attends to committed BF16 context ring `[max(0, ctx_len - 2048) .. ctx_len)` in 16-token XMX tiles
 *   - Plus ALL 16 draft block tokens `[0..16)` in FP32 `k_blk` / `v_blk` (non-causal bidirectional!)
 *   - Scale = `1 / sqrt(128) * log2(e) = 0.12751744f`, `128-GRF`, `0 B` spill, `DPAS=True`
 *
 * Launch grid: groups_x = 32 (Q heads), groups_y = 1, groups_z = 1, local = (128, 1, 1).
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: attn_out_ptr   (ushort [16, 4096] if out_is_f16 else float [16, 4096])
 *   desc[1]: q_rot_ptr      (float [16, 4096])
 *   desc[2]: k_blk_ptr      (float [16, 1024])
 *   desc[3]: v_blk_ptr      (float [16, 1024])
 *   desc[4]: ring_layer_ptr (ushort [2048, 2048], BF16)
 *   desc[5]: (ulong)ctx_len | ((ulong)(block_size | (out_is_f16 << 31)) << 32)
 */

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

static inline ushort8 bf16x8_to_f16u8(ushort8 kr) {
    half8 hv = (half8)(
        (half)bf16_to_f32(kr.s0), (half)bf16_to_f32(kr.s1),
        (half)bf16_to_f32(kr.s2), (half)bf16_to_f32(kr.s3),
        (half)bf16_to_f32(kr.s4), (half)bf16_to_f32(kr.s5),
        (half)bf16_to_f32(kr.s6), (half)bf16_to_f32(kr.s7)
    );
    return as_ushort8(hv);
}

static inline ushort8 f32x8_to_f16u8(float8 v) {
    return as_ushort8(convert_half8(v));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void gl_df_window_gqa(
    __global const ulong * restrict desc
) {
    __global float *attn_out        = (__global float *)desc[0];
    __global ushort *attn_out_f16   = (__global ushort *)desc[0];
    __global const float *q_rot     = (__global const float *)desc[1];
    __global const float *k_blk     = (__global const float *)desc[2];
    __global const float *v_blk     = (__global const float *)desc[3];
    __global const ushort *ring     = (__global const ushort *)desc[4];
    uint ctx_len                    = (uint)(desc[5] & 0xFFFFFFFFul);
    uint blk_raw                    = (uint)(desc[5] >> 32);
    uint out_is_f16                 = blk_raw >> 31;
    uint block_size                 = blk_raw & 0x7FFFFFFFu;

    uint qh   = get_group_id(0);          // 0..31
    uint sg   = get_sub_group_id();       // 0..7
    uint lane = get_sub_group_local_id(); // 0..15
    uint kvh  = qh >> 2;                  // 0..7
    uint d    = sg * 16u + lane;          // 0..127

    const float scale_log2e = 0.12751744f; // (1 / sqrt(128)) * log2(e)

    ushort q0_arr[8], q1_arr[8];
    #pragma unroll
    for (uint rr = 0u; rr < 8u; ++rr) {
        float v0 = (rr < block_size) ? (q_rot[(ulong)rr * 4096ul + (ulong)(qh * 128u + d)] * scale_log2e) : 0.0f;
        float v1 = (rr + 8u < block_size) ? (q_rot[(ulong)(rr + 8u) * 4096ul + (ulong)(qh * 128u + d)] * scale_log2e) : 0.0f;
        q0_arr[rr] = as_ushort((half)v0);
        q1_arr[rr] = as_ushort((half)v1);
    }
    short8 qa0 = as_short8(vload8(0, q0_arr));
    short8 qa1 = as_short8(vload8(0, q1_arr));

    __local uint   s_kv[1040];       // 4,160 B: aliases `s_k[16][130]` ushort & `s_v[8][128]` uint
    __local float  s_red[8 * 256];   // 8,192 B
    __local ushort s_p[16 * 17];     //   544 B
    __local float  s_corr[16];       //    64 B
    __local float  s_inv_l[16];      //    64 B

    __local ushort *s_k = (__local ushort *)s_kv;

    float8 o0 = (float8)(0.0f);
    float8 o1 = (float8)(0.0f);

    uint r_a = sg * 2u;
    uint r_b = r_a + 1u;
    float m_a = -1.0e30f, l_a = 0.0f;
    float m_b = -1.0e30f, l_b = 0.0f;

    uint start_t = (ctx_len > 2048u) ? (ctx_len - 2048u) : 0u;
    uint total_ctx = ctx_len - start_t;
    uint total_tiles = ((total_ctx + 15u) >> 4) + 1u; // ctx tiles + 1 bidirectional block tile

    __attribute__((opencl_unroll_hint(1)))
    for (uint ti = 0u; ti < total_tiles; ++ti) {
        bool is_blk = (ti + 1u == total_tiles);
        uint t0 = start_t + ti * 16u;
        uint tk0 = sg * 2u;
        uint tk1 = tk0 + 1u;

        // 1. Load K tile into `s_k[16][130]` (FP16).
        ushort8 ku0 = (ushort8)(0u);
        ushort8 ku1 = (ushort8)(0u);
        if (!is_blk) {
            if (t0 + tk0 < ctx_len) {
                uint cp0 = (t0 + tk0) & 2047u;
                ku0 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(
                    ring + (ulong)cp0 * 2048ul + (ulong)(kvh * 128u)
                ));
            }
            if (t0 + tk1 < ctx_len) {
                uint cp1 = (t0 + tk1) & 2047u;
                ku1 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(
                    ring + (ulong)cp1 * 2048ul + (ulong)(kvh * 128u)
                ));
            }
        } else {
            if (tk0 < block_size) {
                ku0 = f32x8_to_f16u8(as_float8(intel_sub_group_block_read8(
                    (__global const uint *)(k_blk + (ulong)tk0 * 1024ul + (ulong)(kvh * 128u))
                )));
            }
            if (tk1 < block_size) {
                ku1 = f32x8_to_f16u8(as_float8(intel_sub_group_block_read8(
                    (__global const uint *)(k_blk + (ulong)tk1 * 1024ul + (ulong)(kvh * 128u))
                )));
            }
        }
        __local ushort *sk0 = s_k + tk0 * 130u;
        __local ushort *sk1 = s_k + tk1 * 130u;
        sk0[  0u + lane] = ku0.s0; sk0[ 16u + lane] = ku0.s1; sk0[ 32u + lane] = ku0.s2; sk0[ 48u + lane] = ku0.s3;
        sk0[ 64u + lane] = ku0.s4; sk0[ 80u + lane] = ku0.s5; sk0[ 96u + lane] = ku0.s6; sk0[112u + lane] = ku0.s7;
        sk1[  0u + lane] = ku1.s0; sk1[ 16u + lane] = ku1.s1; sk1[ 32u + lane] = ku1.s2; sk1[ 48u + lane] = ku1.s3;
        sk1[ 64u + lane] = ku1.s4; sk1[ 80u + lane] = ku1.s5; sk1[ 96u + lane] = ku1.s6; sk1[112u + lane] = ku1.s7;
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. XMX FP16 DPAS `S = Q @ K^T`.
        __local const uint *k_lane = (__local const uint *)(s_k + lane * 130u) + sg * 8u;
        int8 kb = (int8)(
            (int)k_lane[0], (int)k_lane[1], (int)k_lane[2], (int)k_lane[3],
            (int)k_lane[4], (int)k_lane[5], (int)k_lane[6], (int)k_lane[7]
        );
        float8 s0 = intel_sub_group_f16_f16_matrix_mad_k16(qa0, kb, (float8)(0.0f));
        float8 s1 = intel_sub_group_f16_f16_matrix_mad_k16(qa1, kb, (float8)(0.0f));

        uint rb = sg * 256u + lane;
        s_red[rb +  0u * 16u] = s0.s0; s_red[rb +  1u * 16u] = s0.s1;
        s_red[rb +  2u * 16u] = s0.s2; s_red[rb +  3u * 16u] = s0.s3;
        s_red[rb +  4u * 16u] = s0.s4; s_red[rb +  5u * 16u] = s0.s5;
        s_red[rb +  6u * 16u] = s0.s6; s_red[rb +  7u * 16u] = s0.s7;
        s_red[rb +  8u * 16u] = s1.s0; s_red[rb +  9u * 16u] = s1.s1;
        s_red[rb + 10u * 16u] = s1.s2; s_red[rb + 11u * 16u] = s1.s3;
        s_red[rb + 12u * 16u] = s1.s4; s_red[rb + 13u * 16u] = s1.s5;
        s_red[rb + 14u * 16u] = s1.s6; s_red[rb + 15u * 16u] = s1.s7;
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Reduce + Online Softmax (bidirectional: all valid tokens in tile attend!).
        bool col_valid = is_blk ? (lane < block_size) : (t0 + lane < ctx_len);
        {
            uint o_a = r_a * 16u + lane;
            float sc = s_red[o_a] + s_red[256u + o_a] + s_red[512u + o_a] + s_red[768u + o_a]
                     + s_red[1024u + o_a] + s_red[1280u + o_a] + s_red[1536u + o_a] + s_red[1792u + o_a];
            bool valid = (r_a < block_size) && col_valid;
            sc = valid ? sc : -1.0e30f;
            float tmax = sub_group_reduce_max(sc);
            float corr = 1.0f;
            float pv   = 0.0f;
            if (tmax > -1.0e20f) {
                float m_new = fmax(m_a, tmax);
                corr = (l_a > 0.0f) ? native_exp2(m_a - m_new) : 0.0f;
                pv = valid ? native_exp2(sc - m_new) : 0.0f;
                l_a = l_a * corr + sub_group_reduce_add(pv);
                m_a = m_new;
            }
            s_p[r_a * 17u + lane] = as_ushort((half)pv);
            if (lane == 0u) s_corr[r_a] = corr;
        }
        {
            uint o_b = r_b * 16u + lane;
            float sc = s_red[o_b] + s_red[256u + o_b] + s_red[512u + o_b] + s_red[768u + o_b]
                     + s_red[1024u + o_b] + s_red[1280u + o_b] + s_red[1536u + o_b] + s_red[1792u + o_b];
            bool valid = (r_b < block_size) && col_valid;
            sc = valid ? sc : -1.0e30f;
            float tmax = sub_group_reduce_max(sc);
            float corr = 1.0f;
            float pv   = 0.0f;
            if (tmax > -1.0e20f) {
                float m_new = fmax(m_b, tmax);
                corr = (l_b > 0.0f) ? native_exp2(m_b - m_new) : 0.0f;
                pv = valid ? native_exp2(sc - m_new) : 0.0f;
                l_b = l_b * corr + sub_group_reduce_add(pv);
                m_b = m_new;
            }
            s_p[r_b * 17u + lane] = as_ushort((half)pv);
            if (lane == 0u) s_corr[r_b] = corr;
        }

        // Load V tile into `s_kv[8][128]` as FP16x2 VNNI pairs.
        ushort8 vu0 = (ushort8)(0u);
        ushort8 vu1 = (ushort8)(0u);
        if (!is_blk) {
            if (t0 + tk0 < ctx_len) {
                uint cp0 = (t0 + tk0) & 2047u;
                vu0 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(
                    ring + (ulong)cp0 * 2048ul + 1024ul + (ulong)(kvh * 128u)
                ));
            }
            if (t0 + tk1 < ctx_len) {
                uint cp1 = (t0 + tk1) & 2047u;
                vu1 = bf16x8_to_f16u8(intel_sub_group_block_read_us8(
                    ring + (ulong)cp1 * 2048ul + 1024ul + (ulong)(kvh * 128u)
                ));
            }
        } else {
            if (tk0 < block_size) {
                vu0 = f32x8_to_f16u8(as_float8(intel_sub_group_block_read8(
                    (__global const uint *)(v_blk + (ulong)tk0 * 1024ul + (ulong)(kvh * 128u))
                )));
            }
            if (tk1 < block_size) {
                vu1 = f32x8_to_f16u8(as_float8(intel_sub_group_block_read8(
                    (__global const uint *)(v_blk + (ulong)tk1 * 1024ul + (ulong)(kvh * 128u))
                )));
            }
        }
        __local uint *sv = s_kv + sg * 128u;
        sv[  0u + lane] = (uint)vu0.s0 | ((uint)vu1.s0 << 16);
        sv[ 16u + lane] = (uint)vu0.s1 | ((uint)vu1.s1 << 16);
        sv[ 32u + lane] = (uint)vu0.s2 | ((uint)vu1.s2 << 16);
        sv[ 48u + lane] = (uint)vu0.s3 | ((uint)vu1.s3 << 16);
        sv[ 64u + lane] = (uint)vu0.s4 | ((uint)vu1.s4 << 16);
        sv[ 80u + lane] = (uint)vu0.s5 | ((uint)vu1.s5 << 16);
        sv[ 96u + lane] = (uint)vu0.s6 | ((uint)vu1.s6 << 16);
        sv[112u + lane] = (uint)vu0.s7 | ((uint)vu1.s7 << 16);
        barrier(CLK_LOCAL_MEM_FENCE);

        // 4. Rescale `o0, o1` and accumulate `O += P @ V` via XMX FP16 DPAS!
        o0 *= (float8)(s_corr[0], s_corr[1], s_corr[2], s_corr[3], s_corr[4], s_corr[5], s_corr[6], s_corr[7]);
        o1 *= (float8)(s_corr[8], s_corr[9], s_corr[10], s_corr[11], s_corr[12], s_corr[13], s_corr[14], s_corr[15]);

        short8 pa0 = as_short8((ushort8)(
            s_p[0u * 17u + lane], s_p[1u * 17u + lane], s_p[2u * 17u + lane], s_p[3u * 17u + lane],
            s_p[4u * 17u + lane], s_p[5u * 17u + lane], s_p[6u * 17u + lane], s_p[7u * 17u + lane]
        ));
        short8 pa1 = as_short8((ushort8)(
            s_p[ 8u * 17u + lane], s_p[ 9u * 17u + lane], s_p[10u * 17u + lane], s_p[11u * 17u + lane],
            s_p[12u * 17u + lane], s_p[13u * 17u + lane], s_p[14u * 17u + lane], s_p[15u * 17u + lane]
        ));
        int8 vb = (int8)(
            (int)s_kv[0u * 128u + d], (int)s_kv[1u * 128u + d],
            (int)s_kv[2u * 128u + d], (int)s_kv[3u * 128u + d],
            (int)s_kv[4u * 128u + d], (int)s_kv[5u * 128u + d],
            (int)s_kv[6u * 128u + d], (int)s_kv[7u * 128u + d]
        );
        o0 = intel_sub_group_f16_f16_matrix_mad_k16(pa0, vb, o0);
        o1 = intel_sub_group_f16_f16_matrix_mad_k16(pa1, vb, o1);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0u) {
        s_inv_l[r_a] = (l_a > 0.0f) ? (1.0f / l_a) : 0.0f;
        s_inv_l[r_b] = (l_b > 0.0f) ? (1.0f / l_b) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float o_arr[16] = {
        o0.s0, o0.s1, o0.s2, o0.s3, o0.s4, o0.s5, o0.s6, o0.s7,
        o1.s0, o1.s1, o1.s2, o1.s3, o1.s4, o1.s5, o1.s6, o1.s7
    };

    __attribute__((opencl_unroll_hint(1)))
    for (uint rr = 0u; rr < block_size; ++rr) {
        float out_v = o_arr[rr] * s_inv_l[rr];
        ulong out_off = (ulong)rr * 4096ul + (ulong)(qh * 128u + d);
        if (out_is_f16 != 0u) {
            attn_out_f16[out_off] = as_ushort((half)out_v);
        } else {
            attn_out[out_off] = out_v;
        }
    }
}
