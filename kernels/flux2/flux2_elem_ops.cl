/* Clean-room MITNC-1.1 Intel Xe2-HPG (BMG-G31) BF16/F32 Elementwise & Guidance Utility kernel.
 *
 * Dispatched by `op`:
 *   op =  0: Gated residual  y[s, d] += gate[d] * x[s, d]   (BF16; groups_x=ceil(dim/128), groups_y=seq_len)
 *   op =  1: Plain residual  y[i] += x[i]                   (BF16; groups_x=ceil(count/128), groups_y=1)
 *   op =  2: SiLU            y[i] = silu(x[i])              (BF16; groups_x=ceil(count/128), groups_y=1)
 *   op =  3: Vanilla Euler CFG step:
 *            lat_f32[i] += dt * (neg[i] + cfg * (pos[i] - neg[i])), lat_bf16[i] = bf16(lat_f32[i])
 *   op =  4: Strided BF16 copy  dst[s * dst_stride + dst_off + d] = src[s * src_stride + src_off + d]
 *            (groups_x=ceil(dim/128), groups_y=seq_len)
 *   op =  5: F32 -> BF16 cast   dst_bf16[i] = bf16(src_f32[i])
 *   op =  6: BF16 -> F32 cast   dst_f32[i]  = f32(src_bf16[i])
 *   op =  7: Vector dot-product stats reduction (1 WG, groups=(1,1,1)):
 *            stats_f32[0]=dot(a,a), [1]=dot(a,b), [2]=dot(b,b), [3]=dot(a-b,a-b)
 *            Used by CFG-Zero* (arxiv:2503.18886), APG (arxiv:2410.02416), and RA-CFGCache (arxiv:2609.36433).
 *   op =  8: Guided Euler V2 (CFG-Zero* optimized scale + APG orthogonal projection):
 *            desc[8] = stats_f32_ptr, desc[9] = (ulong)as_uint(apg_eta) | ((ulong)cfg_flags << 32)
 *            cfg_flags bit 0 = CFG-Zero* s*, bit 1 = APG parallel projection attenuation
 *   op =  9: HiCache / TaylorSeer 3-anchor linear forecast (arxiv:2508.16984):
 *            dst_bf16[i] = bf16(w0*f0[i] + w1*f1[i] + w2*f2[i])
 *            p0=dst, p1=f0, p2=f1, p3=f2, desc[7]=w0|w1, desc[8]=w2
 *   op = 10: ConceptAttention output-space dot-product accumulator (arxiv:2502.04320):
 *            scores_f32[p * n_concepts + c] = (clear ? 0 : old) + weight * dot(o_x[p], o_c[c])
 *            groups_x = s_noise, groups_y = n_concepts
 *            p0=scores_f32, p1=o_x_bf16, p2=o_c_bf16, count=dim(3072), seq_len=s_noise,
 *            src_stride=x_stride, dst_stride=c_stride, desc[7]=n_concepts|(clear<<32), desc[8]=as_uint(weight)
 *
 * Launch grid: local = (16, 8, 1) (128 threads/WG, 8 SIMD16 subgroups). SLM = 128 B (for op=7,10).
 *
 * Descriptor (`__global const ulong *desc`, up to 10 x u64):
 *   desc[0]: ptr0
 *   desc[1]: ptr1
 *   desc[2]: ptr2
 *   desc[3]: ptr3
 *   desc[4]: (ulong)op | ((ulong)count_or_dim << 32)
 *   desc[5]: (ulong)seq_len | ((ulong)src_stride << 32)
 *   desc[6]: (ulong)dst_stride | ((ulong)src_col_off << 32)
 *   desc[7]: op-specific packed u32/f32 pair
 *   desc[8]: op-specific ptr or f32
 *   desc[9]: op-specific packed u32/f32 pair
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

    uint sg   = get_sub_group_id();
    uint lane = get_sub_group_local_id();
    uint tid  = sg * 16u + lane;
    uint idx  = get_group_id(0) * 128u + tid;

    __local float smem[32]; // 8 subgroups x 4 floats (128 B)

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
    } else if (op == 7u) {
        __global float *stats    = (__global float *)p0;
        __global const ushort *a = (__global const ushort *)p1;
        __global const ushort *b = (__global const ushort *)p2;
        float saa = 0.0f, sab = 0.0f, sbb = 0.0f, sdd = 0.0f;
        for (uint i = tid; i < count; i += 128u) {
            float va = bf16_to_f32(a[i]);
            float vb = bf16_to_f32(b[i]);
            float vd = va - vb;
            saa += va * va;
            sab += va * vb;
            sbb += vb * vb;
            sdd += vd * vd;
        }
        saa = sub_group_reduce_add(saa);
        sab = sub_group_reduce_add(sab);
        sbb = sub_group_reduce_add(sbb);
        sdd = sub_group_reduce_add(sdd);
        if (lane == 0u) {
            smem[sg * 4u + 0u] = saa;
            smem[sg * 4u + 1u] = sab;
            smem[sg * 4u + 2u] = sbb;
            smem[sg * 4u + 3u] = sdd;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0u) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (uint g = 0u; g < 8u; ++g) {
                t0 += smem[g * 4u + 0u];
                t1 += smem[g * 4u + 1u];
                t2 += smem[g * 4u + 2u];
                t3 += smem[g * 4u + 3u];
            }
            stats[0] = t0;
            stats[1] = t1;
            stats[2] = t2;
            stats[3] = t3;
        }
    } else if (op == 8u) {
        if (idx >= count) return;
        __global float *lat_f32      = (__global float *)p0;
        __global const ushort *pos   = (__global const ushort *)p1;
        __global const ushort *neg   = (__global const ushort *)p2;
        __global ushort *lat_bf16    = (__global ushort *)p3;
        __global const float *stats  = (__global const float *)desc[8];
        float dt       = as_float((uint)(desc[7] & 0xFFFFFFFFul));
        float cfg      = as_float((uint)(desc[7] >> 32));
        float apg_eta  = as_float((uint)(desc[9] & 0xFFFFFFFFul));
        uint cfg_flags = (uint)(desc[9] >> 32);

        float dot_pp = stats[0];
        float dot_pn = stats[1];
        float dot_nn = stats[2];

        float s_star = 1.0f;
        if ((cfg_flags & 1u) != 0u) {
            s_star = clamp(dot_pn / (dot_nn + 1.0e-8f), 0.5f, 1.5f);
        }
        float vp = bf16_to_f32(pos[idx]);
        float vn = bf16_to_f32(neg[idx]);
        float diff = vp - s_star * vn;
        if ((cfg_flags & 2u) != 0u) {
            float proj = (dot_pp - s_star * dot_pn) / (dot_pp + 1.0e-8f);
            diff = diff + (apg_eta - 1.0f) * proj * vp;
        }
        float vel = vp + (cfg - 1.0f) * diff;
        float nxt = lat_f32[idx] + dt * vel;
        lat_f32[idx]  = nxt;
        lat_bf16[idx] = f32_to_bf16(nxt);
    } else if (op == 9u) {
        if (idx >= count) return;
        __global ushort *dst      = (__global ushort *)p0;
        __global const ushort *f0 = (__global const ushort *)p1;
        __global const ushort *f1 = (__global const ushort *)p2;
        __global const ushort *f2 = (__global const ushort *)p3;
        float w0 = as_float((uint)(desc[7] & 0xFFFFFFFFul));
        float w1 = as_float((uint)(desc[7] >> 32));
        float w2 = as_float((uint)(desc[8] & 0xFFFFFFFFul));
        float v  = w0 * bf16_to_f32(f0[idx])
                 + w1 * bf16_to_f32(f1[idx])
                 + w2 * bf16_to_f32(f2[idx]);
        dst[idx] = f32_to_bf16(v);
    } else if (op == 10u) {
        uint patch = get_group_id(0);
        uint cid   = get_group_id(1);
        uint n_concepts = (uint)(desc[7] & 0xFFFFFFFFul);
        uint clear_flag = (uint)(desc[7] >> 32);
        float weight    = as_float((uint)(desc[8] & 0xFFFFFFFFul));
        __global float *scores     = (__global float *)p0;
        __global const ushort *ox  = (__global const ushort *)p1;
        __global const ushort *oc  = (__global const ushort *)p2;

        float acc = 0.0f;
        if (patch < seq_len && cid < n_concepts) {
            long xb = (long)patch * (long)src_stride;
            long cb = (long)cid   * (long)dst_stride;
            for (uint d = tid; d < count; d += 128u) {
                acc += bf16_to_f32(ox[xb + (long)d]) * bf16_to_f32(oc[cb + (long)d]);
            }
        }
        acc = sub_group_reduce_add(acc);
        if (lane == 0u) {
            smem[sg] = acc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0u && patch < seq_len && cid < n_concepts) {
            float total = 0.0f;
            for (uint g = 0u; g < 8u; ++g) {
                total += smem[g];
            }
            long out_idx = (long)patch * (long)n_concepts + (long)cid;
            float prev = (clear_flag != 0u) ? 0.0f : scores[out_idx];
            scores[out_idx] = prev + weight * total;
        }
    }
}
