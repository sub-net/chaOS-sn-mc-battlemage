/* Clean-room MIT Intel Xe2-HPG (BMG-G31) F32 NCHW Conv2D kernel for AlphaVAE.
 *
 * Supports:
 *   - 3x3 stride=1 pad=1 (ResNet conv1/conv2, conv_in, conv_out, upsampler conv)
 *   - 3x3 stride=2 asym_pad=(0,1,0,1) (Downsample2D: iy = oy*2 + ky, ix = ox*2 + kx, pad right/bottom)
 *   - 1x1 stride=1 pad=0 (conv_shortcut, quant_conv, post_quant_conv, mid-block Q/K/V/O)
 *   - Bias + optional residual skip add (`skip_ptr != 0`)
 *
 * Launch grid:
 *   groups_x = ceil(W_out / 16), groups_y = ceil(H_out / 8), groups_z = C_out
 *   local    = (16, 8, 1) (128 spatial pixels per WG for output channel oc = get_group_id(2))
 *
 * Descriptor (`__global const ulong *desc`, 9 x u64):
 *   desc[0]: x_ptr    (F32 [C_in, H_in, W_in])
 *   desc[1]: w_ptr    (F32 [C_out, C_in, K, K])
 *   desc[2]: bias_ptr (F32 [C_out])
 *   desc[3]: skip_ptr (F32 [C_out, H_out, W_out] or 0)
 *   desc[4]: out_ptr  (F32 [C_out, H_out, W_out])
 *   desc[5]: (ulong)C_in  | ((ulong)C_out << 32)
 *   desc[6]: (ulong)H_in  | ((ulong)W_in  << 32)
 *   desc[7]: (ulong)H_out | ((ulong)W_out << 32)
 *   desc[8]: (ulong)ksize | ((ulong)stride << 32)  (ksize=1 or 3; stride=1 uses pad=ksize/2, stride=2 uses pad=0 asym)
 */

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void vae_conv2d_f32(
    __global const ulong * restrict desc
) {
    __global const float *x    = (__global const float *)desc[0];
    __global const float *w    = (__global const float *)desc[1];
    __global const float *bias = (__global const float *)desc[2];
    ulong skip_addr            = desc[3];
    __global float *out        = (__global float *)desc[4];

    int C_in   = (int)(desc[5] & 0xFFFFFFFFul);
    int C_out  = (int)(desc[5] >> 32);
    int H_in   = (int)(desc[6] & 0xFFFFFFFFul);
    int W_in   = (int)(desc[6] >> 32);
    int H_out  = (int)(desc[7] & 0xFFFFFFFFul);
    int W_out  = (int)(desc[7] >> 32);
    int ksize  = (int)(desc[8] & 0xFFFFFFFFul);
    int stride = (int)(desc[8] >> 32);

    int ox = (int)get_group_id(0) * 16 + (int)get_local_id(0);
    int oy = (int)get_group_id(1) * 8  + (int)get_local_id(1);
    int oc = (int)get_group_id(2);
    if (ox >= W_out || oy >= H_out || oc >= C_out) {
        return;
    }

    float acc = bias[oc];
    long hw_in = (long)H_in * (long)W_in;

    if (ksize == 1) {
        long w_base = (long)oc * (long)C_in;
        long xy_in  = (long)oy * (long)W_in + (long)ox;
        for (int ic = 0; ic < C_in; ++ic) {
            acc += x[(long)ic * hw_in + xy_in] * w[w_base + ic];
        }
    } else {
        int pad = (stride == 1) ? 1 : 0;
        long w_oc = (long)oc * (long)C_in * 9L;
        int iy0 = oy * stride - pad;
        int ix0 = ox * stride - pad;

        for (int ic = 0; ic < C_in; ++ic) {
            long x_c = (long)ic * hw_in;
            long w_c = w_oc + (long)ic * 9L;
            for (int ky = 0; ky < 3; ++ky) {
                int iy = iy0 + ky;
                if (iy >= 0 && iy < H_in) {
                    long x_row = x_c + (long)iy * (long)W_in;
                    long w_row = w_c + (long)ky * 3L;
                    int ix_a = ix0;
                    int ix_b = ix0 + 1;
                    int ix_c = ix0 + 2;
                    if (ix_a >= 0 && ix_a < W_in) acc += x[x_row + ix_a] * w[w_row + 0L];
                    if (ix_b >= 0 && ix_b < W_in) acc += x[x_row + ix_b] * w[w_row + 1L];
                    if (ix_c >= 0 && ix_c < W_in) acc += x[x_row + ix_c] * w[w_row + 2L];
                }
            }
        }
    }

    long o_idx = (long)oc * (long)H_out * (long)W_out + (long)oy * (long)W_out + (long)ox;
    if (skip_addr != 0ul) {
        __global const float *skip = (__global const float *)skip_addr;
        acc += skip[o_idx];
    }
    out[o_idx] = acc;
}
