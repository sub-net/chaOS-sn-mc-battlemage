/* Clean-room MIT Intel Xe2-HPG (BMG-G31) F32 AlphaVAE Spatial Utility kernel.
 *
 * Dispatched by `op`:
 *   op = 0: 2x nearest upsample `[C, H, W] -> [C, 2H, 2W]` (F32)
 *           grid: groups_x = ceil(2W/16), groups_y = ceil(2H/8), groups_z = C
 *   op = 1: Single-head 512-dim mid-block self-attention on NCHW `[512, H, W]` (F32):
 *           Q, K, V `[512, HW]`, writes `out[512, HW]` (`scale = 1 / sqrt(512)`).
 *           grid: groups_x = ceil(HW / 4), groups_y = 1, groups_z = 1 (local = (16, 4, 1) -> 4 SGs/WG).
 *           Wait: uses `local = (16, 4, 1)` for all ops!
 *           In op=1, each SG (16 lanes) owns 1 query pixel `q_pos = wg_x*4 + sg`, loops over `k_pos in 0..HW-1`,
 *           maintains 32 F32 accumulators per lane (`16 * 32 = 512` dims -> fits in 128-GRF with 0 spills!).
 *   op = 2: Encode patchify + BN normalize:
 *           `in[32, 2*Hp, 2*Wp]` (F32) -> `out[Hp*Wp, 128]` (BF16)
 *           grid: groups_x = ceil(Hp*Wp / 64), groups_y = 1, groups_z = 1
 *   op = 3: Decode inv-BN + unpatchify:
 *           `in[Hp*Wp, 128]` (F32) -> `out[32, 2*Hp, 2*Wp]` (F32)
 *           grid: groups_x = ceil(Hp*Wp / 64), groups_y = 1, groups_z = 1
 *
 * Descriptor (`__global const ulong *desc`, 8 x u64):
 *   desc[0]: ptr0 (in / Q)
 *   desc[1]: ptr1 (out / K)
 *   desc[2]: ptr2 (bn_mean / V)
 *   desc[3]: ptr3 (bn_var / out_attn)
 *   desc[4]: (ulong)op | ((ulong)C_or_Hp << 32)
 *   desc[5]: (ulong)H_or_Wp | ((ulong)W_or_HW << 32)
 *   desc[6]: (ulong)as_uint(bn_eps)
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

    if (op == 0u) {
        // 2x nearest upsample: a1=C, a2=H_in, a3=W_in; local=(16, 4, 1) -> 16x4 tile
        uint C    = a1;
        uint H_in = a2;
        uint W_in = a3;
        uint H_o  = H_in * 2u;
        uint W_o  = W_in * 2u;
        uint ox   = get_group_id(0) * 16u + get_local_id(0);
        uint oy   = get_group_id(1) * 4u  + get_local_id(1);
        uint c    = get_group_id(2);
        if (ox >= W_o || oy >= H_o || c >= C) return;
        __global const float *inp = (__global const float *)p0;
        __global float *out       = (__global float *)p1;
        long i_idx = (long)c * (long)(H_in * W_in) + (long)(oy >> 1) * (long)W_in + (long)(ox >> 1);
        long o_idx = (long)c * (long)(H_o * W_o)   + (long)oy * (long)W_o + (long)ox;
        out[o_idx] = inp[i_idx];
    } else if (op == 1u) {
        // Single-head 512-dim self-attention on NCHW [512, HW] (a3 = HW).
        // Two-pass softmax over k_pos (no 32-float register array needed -> tiny GRF pressure, 0 spill!).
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

        // Pass 1: find max score and denom using online softmax, accumulating output in 4 chunks of 128 dims
        // (each chunk needs only 8 floats per lane -> 8 GRFs! Zero spill guaranteed!).
        float m_run = -1.0e30f;
        float l_run = 0.0f;
        for (uint k_pos = 0u; k_pos < HW; ++k_pos) {
            float dot = 0.0f;
            for (uint c = lane; c < 512u; c += 16u) {
                dot += Q[(long)c * (long)HW + (long)q_pos] * K[(long)c * (long)HW + (long)k_pos];
            }
            float score = sub_group_reduce_add(dot) * scale;
            float m_new = fmax(m_run, score);
            l_run = l_run * exp(m_run - m_new) + exp(score - m_new);
            m_run = m_new;
        }
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;

        // Pass 2: compute weighted sum of V in 4 passes of 128 channels (8 floats per lane).
        for (uint c_blk = 0u; c_blk < 512u; c_blk += 128u) {
            float a0 = 0.0f, a1v = 0.0f, a2v = 0.0f, a3v = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (uint k_pos = 0u; k_pos < HW; ++k_pos) {
                float dot = 0.0f;
                for (uint c = lane; c < 512u; c += 16u) {
                    dot += Q[(long)c * (long)HW + (long)q_pos] * K[(long)c * (long)HW + (long)k_pos];
                }
                float score = sub_group_reduce_add(dot) * scale;
                float w = exp(score - m_run) * inv_l;
                uint c0 = c_blk + lane;
                a0  += w * V[(long)(c0 +   0u) * (long)HW + (long)k_pos];
                a1v += w * V[(long)(c0 +  16u) * (long)HW + (long)k_pos];
                a2v += w * V[(long)(c0 +  32u) * (long)HW + (long)k_pos];
                a3v += w * V[(long)(c0 +  48u) * (long)HW + (long)k_pos];
                a4  += w * V[(long)(c0 +  64u) * (long)HW + (long)k_pos];
                a5  += w * V[(long)(c0 +  80u) * (long)HW + (long)k_pos];
                a6  += w * V[(long)(c0 +  96u) * (long)HW + (long)k_pos];
                a7  += w * V[(long)(c0 + 112u) * (long)HW + (long)k_pos];
            }
            uint c0 = c_blk + lane;
            O[(long)(c0 +   0u) * (long)HW + (long)q_pos] = a0;
            O[(long)(c0 +  16u) * (long)HW + (long)q_pos] = a1v;
            O[(long)(c0 +  32u) * (long)HW + (long)q_pos] = a2v;
            O[(long)(c0 +  48u) * (long)HW + (long)q_pos] = a3v;
            O[(long)(c0 +  64u) * (long)HW + (long)q_pos] = a4;
            O[(long)(c0 +  80u) * (long)HW + (long)q_pos] = a5;
            O[(long)(c0 +  96u) * (long)HW + (long)q_pos] = a6;
            O[(long)(c0 + 112u) * (long)HW + (long)q_pos] = a7;
        }
    } else if (op == 2u) {
        // Encode patchify + BN normalize: in[32, 2*Hp, 2*Wp] F32 -> out[Hp*Wp, 128] BF16
        uint Hp = a1;
        uint Wp = a2;
        uint s  = get_group_id(0) * 64u + get_local_id(1) * 16u + get_local_id(0);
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
        // Decode inv-BN + unpatchify: in[Hp*Wp, 128] F32 -> out[32, 2*Hp, 2*Wp] F32
        uint Hp = a1;
        uint Wp = a2;
        uint s  = get_group_id(0) * 64u + get_local_id(1) * 16u + get_local_id(0);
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
