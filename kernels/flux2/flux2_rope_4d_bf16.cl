/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) FLUX.2 4D interleaved-pair RoPE kernel (D = 128).
 *
 * Applies FLUX.2 adjacent-pair RoPE (`pairs (2k, 2k + 1)`) using precomputed F32 cos/sin tables
 * `[seq_len, 128]` (where `cos[s, 2k] == cos[s, 2k+1]`) in-place to Q and K heads (`D = 128`).
 *
 * Launch grid: groups_x = 2 * num_heads, groups_y = seq_len, local = (16, 4, 1) (64 pairs).
 *
 * Descriptor (`__global const ulong *desc`, 7 x u64):
 *   desc[0]: q_ptr (BF16, modified in-place)
 *   desc[1]: k_ptr (BF16, modified in-place; may equal q_ptr with different col_off)
 *   desc[2]: cos_ptr (F32 [seq_len, 128])
 *   desc[3]: sin_ptr (F32 [seq_len, 128])
 *   desc[4]: (ulong)seq_len | ((ulong)num_heads << 32)
 *   desc[5]: (ulong)q_stride | ((ulong)k_stride << 32)
 *   desc[6]: (ulong)q_col_off | ((ulong)k_col_off << 32)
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
__kernel void flux2_rope_4d_bf16(
    __global const ulong * restrict desc
) {
    __global ushort *Q      = (__global ushort *)desc[0];
    __global ushort *K      = (__global ushort *)desc[1];
    __global const float *C = (__global const float *)desc[2];
    __global const float *S = (__global const float *)desc[3];
    uint seq_len            = (uint)(desc[4] & 0xFFFFFFFFul);
    uint num_heads          = (uint)(desc[4] >> 32);
    uint q_stride           = (uint)(desc[5] & 0xFFFFFFFFul);
    uint k_stride           = (uint)(desc[5] >> 32);
    uint q_col_off          = (uint)(desc[6] & 0xFFFFFFFFul);
    uint k_col_off          = (uint)(desc[6] >> 32);

    uint g_h = get_group_id(0);
    uint s   = get_group_id(1);
    if (s >= seq_len || g_h >= (2u * num_heads)) {
        return;
    }

    uint pair = get_sub_group_id() * 16u + get_sub_group_local_id(); // 0..63
    uint d0   = 2u * pair;
    float c   = C[(long)s * 128L + (long)d0];
    float sn  = S[(long)s * 128L + (long)d0];

    __global ushort *buf;
    long base;
    if (g_h < num_heads) {
        buf  = Q;
        base = (long)s * (long)q_stride + (long)q_col_off + (long)g_h * 128L;
    } else {
        buf  = K;
        base = (long)s * (long)k_stride + (long)k_col_off + (long)(g_h - num_heads) * 128L;
    }

    float x0 = bf16_to_f32(buf[base + d0]);
    float x1 = bf16_to_f32(buf[base + d0 + 1u]);
    buf[base + d0]      = f32_to_bf16(x0 * c - x1 * sn);
    buf[base + d0 + 1u] = f32_to_bf16(x1 * c + x0 * sn);
}
