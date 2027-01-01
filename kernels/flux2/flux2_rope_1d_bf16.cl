/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) Qwen3 1D half-split RoPE kernel (D = 128).
 *
 * Applies Qwen3 half-split RoPE (`pairs (d, d + 64)`, `theta = 1_000_000.0`) in-place to
 * fused QKV `[seq_len, qkv_stride]` (Q heads `0..Hq-1` at `q_off`, K heads `0..Hkv-1` at `k_off`).
 *
 * Launch grid: groups_x = Hq + Hkv, groups_y = seq_len, local = (16, 4, 1) (64 threads = 64 pairs).
 *
 * Descriptor (`__global const ulong *desc`, 6 x u64):
 *   desc[0]: qkv_ptr (BF16, modified in-place)
 *   desc[1]: (ulong)seq_len | ((ulong)qkv_stride << 32)
 *   desc[2]: (ulong)hq | ((ulong)hkv << 32)
 *   desc[3]: (ulong)q_off | ((ulong)k_off << 32)
 *   desc[4]: (ulong)as_uint(rope_theta)
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

static inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    uint lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (ushort)(u >> 16);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void flux2_rope_1d_bf16(
    __global const ulong * restrict desc
) {
    __global ushort *qkv = (__global ushort *)desc[0];
    uint seq_len         = (uint)(desc[1] & 0xFFFFFFFFul);
    uint qkv_stride      = (uint)(desc[1] >> 32);
    uint hq              = (uint)(desc[2] & 0xFFFFFFFFul);
    uint hkv             = (uint)(desc[2] >> 32);
    uint q_off           = (uint)(desc[3] & 0xFFFFFFFFul);
    uint k_off           = (uint)(desc[3] >> 32);
    float theta          = as_float((uint)(desc[4] & 0xFFFFFFFFul));

    uint g_h = get_group_id(0);
    uint s   = get_group_id(1);
    if (s >= seq_len || g_h >= (hq + hkv)) {
        return;
    }

    uint pair = get_sub_group_id() * 16u + get_sub_group_local_id(); // 0..63
    long base = (long)s * (long)qkv_stride;
    if (g_h < hq) {
        base += (long)q_off + (long)g_h * 128L;
    } else {
        base += (long)k_off + (long)(g_h - hq) * 128L;
    }

    float inv_freq = exp(-log(theta) * ((float)(2u * pair) / 128.0f));
    float angle = (float)s * inv_freq;
    float c = cos(angle);
    float sn = sin(angle);

    float x0 = bf16_to_f32(qkv[base + pair]);
    float x1 = bf16_to_f32(qkv[base + pair + 64u]);

    qkv[base + pair]       = f32_to_bf16(x0 * c - x1 * sn);
    qkv[base + pair + 64u] = f32_to_bf16(x1 * c + x0 * sn);
}
