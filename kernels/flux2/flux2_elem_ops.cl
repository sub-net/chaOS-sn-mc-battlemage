/* Clean-room MIT Intel Xe2-HPG (BMG-G31) BF16/F32 Elementwise Utility kernel.
 *
 * Dispatched by `op`:
 *   op = 0: Gated residual  y[s, d] += gate[d] * x[s, d]   (BF16; groups_x=ceil(dim/128), groups_y=seq_len)
 *   op = 1: Plain residual  y[i] += x[i]                   (BF16; groups_x=ceil(count/128), groups_y=1)
 *   op = 2: SiLU            y[i] = silu(x[i])              (BF16; groups_x=ceil(count/128), groups_y=1)
 *   op = 3: Euler CFG step  lat_f32[i] += dt * (neg[i] + cfg * (pos[i] - neg[i])),
 *                           lat_bf16[i] = bf16(lat_f32[i]) (groups_x=ceil(count/128), groups_y=1)
 *   op = 4: Strided BF16 copy  dst[s * dst_stride + dst_off + d] = src[s * src_stride + src_off + d]
 *                           (groups_x=ceil(dim/128), groups_y=seq_len)
 *   op = 5: F32 -> BF16 cast   dst_bf16[i] = bf16(src_f32[i])
 *   op = 6: BF16 -> F32 cast   dst_f32[i]  = f32(src_bf16[i])
 *
 * Launch grid: local = (16, 8, 1) (128 threads/WG).
 *
 * Descriptor (`__global const ulong *desc`, 8 x u64):
 *   desc[0]: ptr0 (y / dst / lat_f32)
 *   desc[1]: ptr1 (x / src / pos_bf16)
 *   desc[2]: ptr2 (gate / neg_bf16)
 *   desc[3]: ptr3 (lat_bf16 for op=3)
 *   desc[4]: (ulong)op | ((ulong)count_or_dim << 32)
 *   desc[5]: (ulong)seq_len | ((ulong)src_stride << 32)
 *   desc[6]: (ulong)dst_stride | ((ulong)src_col_off << 32)
 *   desc[7]: op=3: (ulong)as_uint(dt) | ((ulong)as_uint(cfg) << 32); else dst_col_off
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
__attribute__((reqd_work_group_size(16, 8, 1)))
__kernel void flux2_elem_ops(
    __global const ulong * restrict desc
) {
    ulong p0         = desc[0];
    ulong p1         = desc[1];
    ulong p2         = desc[2];
    ulong p3         = desc[3];
    uint op          = (uint)(desc[4] & 0xFFFFFFFFul);
    uint count       = (uint)(desc[4] >> 32);
    uint seq_len     = (uint)(desc[5] & 0xFFFFFFFFul);
    uint src_stride  = (uint)(desc[5] >> 32);
    uint dst_stride  = (uint)(desc[6] & 0xFFFFFFFFul);
    uint src_col_off = (uint)(desc[6] >> 32);

    uint tid = get_sub_group_id() * 16u + get_sub_group_local_id();
    uint idx = get_group_id(0) * 128u + tid;

    if (op == 0u) {
        uint s = get_group_id(1);
        if (s >= seq_len || idx >= count) return;
        __global ushort *y          = (__global ushort *)p0;
        __global const ushort *x    = (__global const ushort *)p1;
        __global const ushort *gate = (__global const ushort *)p2;
        long off = (long)s * (long)count + (long)idx;
        float v = bf16_to_f32(y[off]) + bf16_to_f32(gate[idx]) * bf16_to_f32(x[off]);
        y[off] = f32_to_bf16(v);
    } else if (op == 1u) {
        if (idx >= count) return;
        __global ushort *y       = (__global ushort *)p0;
        __global const ushort *x = (__global const ushort *)p1;
        y[idx] = f32_to_bf16(bf16_to_f32(y[idx]) + bf16_to_f32(x[idx]));
    } else if (op == 2u) {
        if (idx >= count) return;
        __global ushort *y       = (__global ushort *)p0;
        __global const ushort *x = (__global const ushort *)p1;
        float v = bf16_to_f32(x[idx]);
        y[idx] = f32_to_bf16(v / (1.0f + exp(-v)));
    } else if (op == 3u) {
        if (idx >= count) return;
        __global float *lat_f32    = (__global float *)p0;
        __global const ushort *pos = (__global const ushort *)p1;
        __global const ushort *neg = (__global const ushort *)p2;
        __global ushort *lat_bf16  = (__global ushort *)p3;
        float dt  = as_float((uint)(desc[7] & 0xFFFFFFFFul));
        float cfg = as_float((uint)(desc[7] >> 32));
        float vp  = bf16_to_f32(pos[idx]);
        float vn  = bf16_to_f32(neg[idx]);
        float vel = vn + cfg * (vp - vn);
        float nxt = lat_f32[idx] + dt * vel;
        lat_f32[idx]  = nxt;
        lat_bf16[idx] = f32_to_bf16(nxt);
    } else if (op == 4u) {
        uint s = get_group_id(1);
        if (s >= seq_len || idx >= count) return;
        uint dst_col_off = (uint)(desc[7] & 0xFFFFFFFFul);
        __global ushort *dst       = (__global ushort *)p0;
        __global const ushort *src = (__global const ushort *)p1;
        long s_off = (long)s * (long)src_stride + (long)src_col_off + (long)idx;
        long d_off = (long)s * (long)dst_stride + (long)dst_col_off + (long)idx;
        dst[d_off] = src[s_off];
    } else if (op == 5u) {
        if (idx >= count) return;
        __global ushort *dst      = (__global ushort *)p0;
        __global const float *src = (__global const float *)p1;
        dst[idx] = f32_to_bf16(src[idx]);
    } else if (op == 6u) {
        if (idx >= count) return;
        __global float *dst        = (__global float *)p0;
        __global const ushort *src = (__global const ushort *)p1;
        dst[idx] = bf16_to_f32(src[idx]);
    }
}
