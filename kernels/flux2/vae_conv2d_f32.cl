/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) SLM-tiled F32 NCHW Conv2D kernel for AlphaVAE.
 *
 * Optimizations:
 *   - 8 output channels per thread (`groups_z = ceil(C_out / 8)`), cutting input traffic 8x
 *   - For 3x3 stride=1 pad=1: cooperative 18x10 SLM tile (`720 B` SLM) shared across the 16x8 WG,
 *     cutting GDDR6 input reads another ~9x (~72x total bandwidth reduction)
 *   - Also supports 3x3 stride=2 asym_pad=(0,1,0,1) and 1x1 stride=1 pad=0
 *   - Bias + optional residual skip add (`skip_ptr != 0`)
 *
 * Launch grid:
 *   groups_x = ceil(W_out / 16), groups_y = ceil(H_out / 8), groups_z = ceil(C_out / 8)
 *   local    = (16, 8, 1) (128 threads/WG)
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

    int lx  = (int)get_sub_group_local_id();
    int ly  = (int)get_sub_group_id();
    int tid = ly * 16 + lx;
    int gx0 = (int)get_group_id(0) * 16;
    int gy0 = (int)get_group_id(1) * 8;
    int ox  = gx0 + lx;
    int oy  = gy0 + ly;
    int oc0 = (int)get_group_id(2) * 8;
    int oc_rem = C_out - oc0;
    if (oc_rem <= 0) {
        return;
    }
    int n_oc = (oc_rem < 8) ? oc_rem : 8;

    float a0 = (n_oc > 0) ? bias[oc0 + 0] : 0.0f;
    float a1 = (n_oc > 1) ? bias[oc0 + 1] : 0.0f;
    float a2 = (n_oc > 2) ? bias[oc0 + 2] : 0.0f;
    float a3 = (n_oc > 3) ? bias[oc0 + 3] : 0.0f;
    float a4 = (n_oc > 4) ? bias[oc0 + 4] : 0.0f;
    float a5 = (n_oc > 5) ? bias[oc0 + 5] : 0.0f;
    float a6 = (n_oc > 6) ? bias[oc0 + 6] : 0.0f;
    float a7 = (n_oc > 7) ? bias[oc0 + 7] : 0.0f;

    long hw_in  = (long)H_in * (long)W_in;
    long hw_out = (long)H_out * (long)W_out;
    bool in_bounds = (ox < W_out && oy < H_out);

    __local float tile[180]; // 10 rows x 18 cols for 3x3 stride=1 pad=1

    if (ksize == 1) {
        if (in_bounds) {
            long xy = (long)oy * (long)W_in + (long)ox;
            for (int ic = 0; ic < C_in; ++ic) {
                float xv = x[(long)ic * hw_in + xy];
                if (n_oc > 0) a0 += xv * w[(long)(oc0 + 0) * (long)C_in + ic];
                if (n_oc > 1) a1 += xv * w[(long)(oc0 + 1) * (long)C_in + ic];
                if (n_oc > 2) a2 += xv * w[(long)(oc0 + 2) * (long)C_in + ic];
                if (n_oc > 3) a3 += xv * w[(long)(oc0 + 3) * (long)C_in + ic];
                if (n_oc > 4) a4 += xv * w[(long)(oc0 + 4) * (long)C_in + ic];
                if (n_oc > 5) a5 += xv * w[(long)(oc0 + 5) * (long)C_in + ic];
                if (n_oc > 6) a6 += xv * w[(long)(oc0 + 6) * (long)C_in + ic];
                if (n_oc > 7) a7 += xv * w[(long)(oc0 + 7) * (long)C_in + ic];
            }
        }
    } else if (stride == 1) {
        // 3x3 stride=1 pad=1 with cooperative 18x10 SLM tile
        long w_oc_stride = (long)C_in * 9L;
        for (int ic = 0; ic < C_in; ++ic) {
            long x_c = (long)ic * hw_in;
            // Cooperative load of 180 elements by 128 threads (2 iterations max)
            for (int idx = tid; idx < 180; idx += 128) {
                int tr = idx / 18;
                int tc = idx - tr * 18;
                int iy = gy0 + tr - 1;
                int ix = gx0 + tc - 1;
                tile[idx] = (iy >= 0 && iy < H_in && ix >= 0 && ix < W_in)
                    ? x[x_c + (long)iy * (long)W_in + (long)ix]
                    : 0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (in_bounds) {
                int r0 = ly * 18 + lx;
                int r1 = r0 + 18;
                int r2 = r1 + 18;
                float v0 = tile[r0 + 0], v1 = tile[r0 + 1], v2 = tile[r0 + 2];
                float v3 = tile[r1 + 0], v4 = tile[r1 + 1], v5 = tile[r1 + 2];
                float v6 = tile[r2 + 0], v7 = tile[r2 + 1], v8 = tile[r2 + 2];

                #define ACC_OC(K, ACC) do { \
                    if (n_oc > (K)) { \
                        long _wb = (long)(oc0 + (K)) * w_oc_stride + (long)ic * 9L; \
                        (ACC) += v0*w[_wb+0] + v1*w[_wb+1] + v2*w[_wb+2] \
                               + v3*w[_wb+3] + v4*w[_wb+4] + v5*w[_wb+5] \
                               + v6*w[_wb+6] + v7*w[_wb+7] + v8*w[_wb+8]; \
                    } \
                } while (0)

                ACC_OC(0, a0); ACC_OC(1, a1); ACC_OC(2, a2); ACC_OC(3, a3);
                ACC_OC(4, a4); ACC_OC(5, a5); ACC_OC(6, a6); ACC_OC(7, a7);
                #undef ACC_OC
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    } else {
        // 3x3 stride=2 asym_pad=(0,1,0,1)
        if (in_bounds) {
            long w_oc_stride = (long)C_in * 9L;
            int iy0 = oy * 2;
            int ix0 = ox * 2;
            for (int ic = 0; ic < C_in; ++ic) {
                long x_c = (long)ic * hw_in;
                float vs[9];
                for (int ky = 0; ky < 3; ++ky) {
                    int iy = iy0 + ky;
                    for (int kx = 0; kx < 3; ++kx) {
                        int ix = ix0 + kx;
                        vs[ky * 3 + kx] = (iy < H_in && ix < W_in)
                            ? x[x_c + (long)iy * (long)W_in + (long)ix]
                            : 0.0f;
                    }
                }
                #define ACC_OC2(K, ACC) do { \
                    if (n_oc > (K)) { \
                        long _wb = (long)(oc0 + (K)) * w_oc_stride + (long)ic * 9L; \
                        (ACC) += vs[0]*w[_wb+0] + vs[1]*w[_wb+1] + vs[2]*w[_wb+2] \
                               + vs[3]*w[_wb+3] + vs[4]*w[_wb+4] + vs[5]*w[_wb+5] \
                               + vs[6]*w[_wb+6] + vs[7]*w[_wb+7] + vs[8]*w[_wb+8]; \
                    } \
                } while (0)
                ACC_OC2(0, a0); ACC_OC2(1, a1); ACC_OC2(2, a2); ACC_OC2(3, a3);
                ACC_OC2(4, a4); ACC_OC2(5, a5); ACC_OC2(6, a6); ACC_OC2(7, a7);
                #undef ACC_OC2
            }
        }
    }

    if (!in_bounds) {
        return;
    }

    long xy_o = (long)oy * (long)W_out + (long)ox;
    float accs[8] = { a0, a1, a2, a3, a4, a5, a6, a7 };
    if (skip_addr != 0ul) {
        __global const float *skip = (__global const float *)skip_addr;
        for (int k = 0; k < n_oc; ++k) {
            long o_idx = (long)(oc0 + k) * hw_out + xy_o;
            out[o_idx] = accs[k] + skip[o_idx];
        }
    } else {
        for (int k = 0; k < n_oc; ++k) {
            long o_idx = (long)(oc0 + k) * hw_out + xy_o;
            out[o_idx] = accs[k];
        }
    }
}
