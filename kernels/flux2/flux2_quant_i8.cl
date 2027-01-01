/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) Symmetric INT8 Quantization kernel (Activations & Weights).
 *
 * Dispatched by `op`:
 *   op = 0: Dynamic per-token activation quantization:
 *           X_bf16[M, K] (row stride `src_stride`, col offset `src_col_off`) -> X_i8[M, K] + A_sc[M] (F32)
 *           Launch grid: groups_x = 1, groups_y = M, local = (16, 8, 1) (128 threads/token, SLM = 32 B)
 *   op = 1: Per-column weight quantization (runs once on GPU at `ModelFinalize`):
 *           W_bf16[K, N] -> W_i8[K, N] + W_sc[N] (F32)
 *           Launch grid: groups_x = ceil(N / 128), groups_y = 1, local = (16, 8, 1) (128 cols/WG, 100% coalesced)
 *
 * Descriptor (`__global const ulong *desc`, 7 x u64 = 56 B):
 *   desc[0]: src_bf16_ptr (ushort *)
 *   desc[1]: dst_i8_ptr   (char *)
 *   desc[2]: scales_ptr   (float *)
 *   desc[3]: (ulong)op | ((ulong)rows << 32)       (op=0: M, op=1: K)
 *   desc[4]: (ulong)cols | ((ulong)src_stride << 32) (op=0: K, op=1: N)
 *   desc[5]: (ulong)src_col_off
 */

static inline float bf16_to_f32(ushort h) {
    return as_float((uint)h << 16);
}

static inline char quant_s8(float v, float inv_scale) {
    float q = rint(v * inv_scale);
    q = clamp(q, -127.0f, 127.0f);
    return (char)((int)q);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void flux2_quant_i8(
    __global const ulong * restrict desc
) {
    __global const ushort *src = (__global const ushort *)desc[0];
    __global char *dst         = (__global char *)desc[1];
    __global float *scales     = (__global float *)desc[2];
    uint op         = (uint)(desc[3] & 0xFFFFFFFFul);
    uint rows       = (uint)(desc[3] >> 32);
    uint cols       = (uint)(desc[4] & 0xFFFFFFFFul);
    uint src_stride = (uint)(desc[4] >> 32);
    uint src_off    = (uint)(desc[5] & 0xFFFFFFFFul);

    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint tid  = sg * 16u + lane;

    __local float smem[8];

    if (op == 0u) {
        // Dynamic per-token quantization: 1 workgroup (128 threads) per token row `m`
        uint m = get_group_id(1);
        if (m >= rows) {
            return;
        }
        long sb = (long)m * (long)src_stride + (long)src_off;
        long db = (long)m * (long)cols;

        float amax = 0.0f;
        for (uint k = tid; k < cols; k += 128u) {
            amax = fmax(amax, fabs(bf16_to_f32(src[sb + (long)k])));
        }
        amax = sub_group_reduce_max(amax);
        if (lane == 0u) {
            smem[sg] = amax;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float row_max = fmax(
            fmax(fmax(smem[0], smem[1]), fmax(smem[2], smem[3])),
            fmax(fmax(smem[4], smem[5]), fmax(smem[6], smem[7]))
        );
        float sc = fmax(row_max * (1.0f / 127.0f), 1.0e-8f);
        float inv_sc = 1.0f / sc;
        if (tid == 0u) {
            scales[m] = sc;
        }

        for (uint k = tid; k < cols; k += 128u) {
            dst[db + (long)k] = quant_s8(bf16_to_f32(src[sb + (long)k]), inv_sc);
        }
    } else if (op == 1u) {
        // Per-column weight quantization: 128 threads = 128 contiguous columns `n`
        uint n = get_group_id(0) * 128u + tid;
        if (n >= cols) {
            return;
        }
        long n_l = (long)n;
        long stride_l = (long)src_stride;
        long cols_l = (long)cols;

        float amax = 0.0f;
        __attribute__((opencl_unroll_hint(1)))
        for (uint k = 0u; k < rows; ++k) {
            amax = fmax(amax, fabs(bf16_to_f32(src[(long)k * stride_l + n_l])));
        }
        float sc = fmax(amax * (1.0f / 127.0f), 1.0e-8f);
        float inv_sc = 1.0f / sc;
        scales[n] = sc;

        __attribute__((opencl_unroll_hint(1)))
        for (uint k = 0u; k < rows; ++k) {
            dst[(long)k * cols_l + n_l] = quant_s8(bf16_to_f32(src[(long)k * stride_l + n_l]), inv_sc);
        }
    }
}
