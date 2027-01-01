/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) F32 AlphaVAE Spatial Utility kernel (256-GRF, 0 spill).
 *
 * Dispatched by `op`:
 *   op = 0: 2x nearest upsample `[C, H, W] -> [C, 2H, 2W]` (F32)
 *   op = 1: Single-head 512-dim mid-block self-attention on NCHW `[512, H, W]` (F32):
 *           Stores each SG's 512-dim Q in 8 KiB SLM (`4 SGs * 512 * 4 B`) and accumulates
 *           all 512 output dims in registers in ONE single pass over `k_pos` (0 B spill!).
 *   op = 2: Encode patchify + BN normalize `[32, 2*Hp, 2*Wp]` F32 -> `[Hp*Wp, 128]` BF16
 *   op = 3: Decode inv-BN + unpatchify `[Hp*Wp, 128]` F32 -> `[32, 2*Hp, 2*Wp]` F32
 */

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void vae_spatial_f32(
    __global const ulong * restrict desc
) {
    ulong p0 = desc[0];
    ulong p1 = desc[1];
    ulong p2 = desc[2];
    ulong p3 = desc[3];
    uint op  = (uint)(desc[4] & 0xFFFFFFFFul);
    uint a1  = (uint)(desc[4] >> 32);
    uint a2  = (uint)(desc[5] & 0xFFFFFFFFul);
    uint a3  = (uint)(desc[5] >> 32);

    __local float q_smem[4 * 512];

    if (op == 0u) {
        uint C    = a1;
        uint H_in = a2;
        uint W_in = a3;
        uint H_o  = H_in * 2u;
        uint W_o  = W_in * 2u;
        uint ox   = get_group_id(0) * 16u + get_sub_group_local_id();
        uint oy   = get_group_id(1) * 4u  + get_sub_group_id();
        uint c    = get_group_id(2);
        if (ox >= W_o || oy >= H_o || c >= C) return;
        __global const float *inp = (__global const float *)p0;
        __global float *out       = (__global float *)p1;
        long i_idx = (long)c * (long)(H_in * W_in) + (long)(oy >> 1) * (long)W_in + (long)(ox >> 1);
        long o_idx = (long)c * (long)(H_o * W_o)   + (long)oy * (long)W_o + (long)ox;
        out[o_idx] = inp[i_idx];
    } else if (op == 1u) {
        uint HW    = a3;
        uint sg    = get_sub_group_id();
        uint lane  = get_sub_group_local_id();
        uint q_pos = get_group_id(0) * 4u + sg;
        if (q_pos >= HW) return;

        __global const float *Q = (__global const float *)p0;
        __global const float *K = (__global const float *)p1;
        __global const float *V = (__global const float *)p2;
        __global float *O       = (__global float *)p3;

        const float scale = 0.04419417382415922f; // 1.0 / sqrt(512.0)
        long hw = (long)HW;
        long qp = (long)q_pos;
        uint qb = sg * 512u;

        // Stage scaled Q[0..512] into SLM once per SG (zero Q re-reads, zero Q GRFs!)
        for (uint c = lane; c < 512u; c += 16u) {
            q_smem[qb + c] = Q[(long)c * hw + qp] * scale;
        }

        float8 o0 = (float8)(0.0f), o1 = (float8)(0.0f), o2 = (float8)(0.0f), o3 = (float8)(0.0f);
        float m_run = -1.0e30f;
        float l_run = 0.0f;

        __attribute__((opencl_unroll_hint(1)))
        for (uint k_pos = 0u; k_pos < HW; ++k_pos) {
            long kp = (long)k_pos;
            float dot = 0.0f;
            for (uint c = lane; c < 512u; c += 16u) {
                dot += q_smem[qb + c] * K[(long)c * hw + kp];
            }
            float score = sub_group_reduce_add(dot);

            float m_new = fmax(m_run, score);
            float alpha = exp(m_run - m_new);
            float p     = exp(score - m_new);
            l_run = l_run * alpha + p;
            m_run = m_new;

            o0 = o0 * alpha + (float8)(
                V[(long)(lane +   0u) * hw + kp], V[(long)(lane +  16u) * hw + kp],
                V[(long)(lane +  32u) * hw + kp], V[(long)(lane +  48u) * hw + kp],
                V[(long)(lane +  64u) * hw + kp], V[(long)(lane +  80u) * hw + kp],
                V[(long)(lane +  96u) * hw + kp], V[(long)(lane + 112u) * hw + kp]
            ) * p;
            o1 = o1 * alpha + (float8)(
                V[(long)(lane + 128u) * hw + kp], V[(long)(lane + 144u) * hw + kp],
                V[(long)(lane + 160u) * hw + kp], V[(long)(lane + 176u) * hw + kp],
                V[(long)(lane + 192u) * hw + kp], V[(long)(lane + 208u) * hw + kp],
                V[(long)(lane + 224u) * hw + kp], V[(long)(lane + 240u) * hw + kp]
            ) * p;
            o2 = o2 * alpha + (float8)(
                V[(long)(lane + 256u) * hw + kp], V[(long)(lane + 272u) * hw + kp],
                V[(long)(lane + 288u) * hw + kp], V[(long)(lane + 304u) * hw + kp],
                V[(long)(lane + 320u) * hw + kp], V[(long)(lane + 336u) * hw + kp],
                V[(long)(lane + 352u) * hw + kp], V[(long)(lane + 368u) * hw + kp]
            ) * p;
            o3 = o3 * alpha + (float8)(
                V[(long)(lane + 384u) * hw + kp], V[(long)(lane + 400u) * hw + kp],
                V[(long)(lane + 416u) * hw + kp], V[(long)(lane + 432u) * hw + kp],
                V[(long)(lane + 448u) * hw + kp], V[(long)(lane + 464u) * hw + kp],
                V[(long)(lane + 480u) * hw + kp], V[(long)(lane + 496u) * hw + kp]
            ) * p;
        }

        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        o0 *= inv_l; o1 *= inv_l; o2 *= inv_l; o3 *= inv_l;

        #define STORE8(VEC, BASE_C) do { \
            O[(long)(lane + (BASE_C) +   0u) * hw + qp] = (VEC).s0; \
            O[(long)(lane + (BASE_C) +  16u) * hw + qp] = (VEC).s1; \
            O[(long)(lane + (BASE_C) +  32u) * hw + qp] = (VEC).s2; \
            O[(long)(lane + (BASE_C) +  48u) * hw + qp] = (VEC).s3; \
            O[(long)(lane + (BASE_C) +  64u) * hw + qp] = (VEC).s4; \
            O[(long)(lane + (BASE_C) +  80u) * hw + qp] = (VEC).s5; \
            O[(long)(lane + (BASE_C) +  96u) * hw + qp] = (VEC).s6; \
            O[(long)(lane + (BASE_C) + 112u) * hw + qp] = (VEC).s7; \
        } while (0)

        STORE8(o0,   0u);
        STORE8(o1, 128u);
        STORE8(o2, 256u);
        STORE8(o3, 384u);
        #undef STORE8
    } else if (op == 2u) {
        uint Hp = a1;
        uint Wp = a2;
        uint s  = get_group_id(0) * 64u + get_sub_group_id() * 16u + get_sub_group_local_id();
        if (s >= Hp * Wp) return;
        uint hp = s / Wp;
        uint wp = s % Wp;
        uint H_lat = Hp * 2u;
        uint W_lat = Wp * 2u;
        float eps  = as_float((uint)(desc[6] & 0xFFFFFFFFul));

        __global const float *inp     = (__global const float *)p0;
        __global ushort *out          = (__global ushort *)p1;
        __global const float *bn_mean = (__global const float *)p2;
        __global const float *bn_var  = (__global const float *)p3;

        long hw_lat = (long)H_lat * (long)W_lat;
        long o_base = (long)s * 128L;
        for (uint c = 0u; c < 32u; ++c) {
            for (uint dh = 0u; dh < 2u; ++dh) {
                for (uint dw = 0u; dw < 2u; ++dw) {
                    uint pc = c * 4u + dh * 2u + dw;
                    long i_idx = (long)c * hw_lat + (long)(hp * 2u + dh) * (long)W_lat + (long)(wp * 2u + dw);
                    float v = (inp[i_idx] - bn_mean[pc]) * rsqrt(bn_var[pc] + eps);
                    out[o_base + (long)pc] = f32_to_bf16(v);
                }
            }
        }
    } else if (op == 3u) {
        uint Hp = a1;
        uint Wp = a2;
        uint s  = get_group_id(0) * 64u + get_sub_group_id() * 16u + get_sub_group_local_id();
        if (s >= Hp * Wp) return;
        uint hp = s / Wp;
        uint wp = s % Wp;
        uint H_lat = Hp * 2u;
        uint W_lat = Wp * 2u;
        float eps  = as_float((uint)(desc[6] & 0xFFFFFFFFul));

        __global const float *inp     = (__global const float *)p0;
        __global float *out           = (__global float *)p1;
        __global const float *bn_mean = (__global const float *)p2;
        __global const float *bn_var  = (__global const float *)p3;

        long hw_lat = (long)H_lat * (long)W_lat;
        long i_base = (long)s * 128L;
        for (uint c = 0u; c < 32u; ++c) {
            for (uint dh = 0u; dh < 2u; ++dh) {
                for (uint dw = 0u; dw < 2u; ++dw) {
                    uint pc = c * 4u + dh * 2u + dw;
                    float v = inp[i_base + (long)pc] * sqrt(bn_var[pc] + eps) + bn_mean[pc];
                    long o_idx = (long)c * hw_lat + (long)(hp * 2u + dh) * (long)W_lat + (long)(wp * 2u + dw);
                    out[o_idx] = v;
                }
            }
        }
    }
}
