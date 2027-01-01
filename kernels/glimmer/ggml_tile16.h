/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) Tile16x256 SOA GGML Quant Dequantizers.
 *
 * Shared compile-time-specialized header (`-DQTYPE=0..12`) for `gl_ggml_matvec.cl`,
 * `gl_ggml_m16.cl`, `gl_ggml_lm_head_iq4xs.cl`, and `gl_ggml_lm_head_m16_iq4xs.cl`.
 *
 * Every format is stored in zero-padding Xe2 `Tile16x256` SOA layout:
 *   - First `W32 * 16` `uint32` words (16 contiguous rows per stripe -> `intel_sub_group_block_read*`)
 *   - Optional trailing `16` `uint16` words for odd-halfword `d` (`intel_sub_group_block_read_us`)
 *
 * Pre-expanded FP16 `RCO_TABLES_FP16` (66 KiB in L1-cached VRAM scratch, zero SLM):
 *   u32 off    0 ( 512 u32 =  256 x uint2): iq3xxs_h4[256]
 *   u32 off  512 (1024 u32 =  512 x uint2): iq3s_h4[512]
 *   u32 off 1536 (1024 u32 =  256 x uint4): iq2xxs_h8[256]
 *   u32 off 2560 (2048 u32 =  512 x uint4): iq2xs_h8[512]
 *   u32 off 4608 (4096 u32 = 1024 x uint4): iq2s_h8[1024]
 *   u32 off 8704 (8192 u32 = 2048 x uint4): iq1s_h8[2048]
 */

#ifndef GGML_TILE16_H
#define GGML_TILE16_H

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define QT_Q8_0     0
#define QT_Q4_K     1
#define QT_IQ4_XS   2
#define QT_IQ3_S    3
#define QT_Q3_K     4
#define QT_IQ3_XXS  5
#define QT_Q2_K     6
#define QT_IQ2_S    7
#define QT_IQ2_XS   8
#define QT_Q2_0     9
#define QT_IQ2_XXS 10
#define QT_IQ1_M   11
#define QT_IQ1_S   12

#if QTYPE == QT_Q8_0
  #define TILE_BYTES     (272ul * 16ul)
  #define SLM_LUT_WORDS  1u
#elif QTYPE == QT_Q4_K
  #define TILE_BYTES     (144ul * 16ul)
  #define SLM_LUT_WORDS  1u
#elif QTYPE == QT_IQ4_XS
  #define TILE_BYTES     (136ul * 16ul)
  #define SLM_LUT_WORDS  16u
#elif QTYPE == QT_IQ3_S
  #define TILE_BYTES     (110ul * 16ul)
  #define TABLE_FP16_U32_OFF  512u
  #define HAS_SLM_LUT2   1
  #define SLM_LUT_ELEMS  512u
#elif QTYPE == QT_Q3_K
  #define TILE_BYTES     (110ul * 16ul)
#elif QTYPE == QT_IQ3_XXS
  #define TILE_BYTES     (98ul * 16ul)
  #define TABLE_FP16_U32_OFF  0u
  #define HAS_SLM_LUT2   1
  #define SLM_LUT_ELEMS  256u
#elif QTYPE == QT_Q2_K
  #define TILE_BYTES     (84ul * 16ul)
#elif QTYPE == QT_IQ2_S
  #define TILE_BYTES     (82ul * 16ul)
  #define TABLE_FP16_U32_OFF  4608u
#elif QTYPE == QT_IQ2_XS
  #define TILE_BYTES     (74ul * 16ul)
  #define TABLE_FP16_U32_OFF  2560u
#elif QTYPE == QT_Q2_0
  #define TILE_BYTES     (72ul * 16ul)
#elif QTYPE == QT_IQ2_XXS
  #define TILE_BYTES     (66ul * 16ul)
  #define TABLE_FP16_U32_OFF  1536u
#elif QTYPE == QT_IQ1_M
  #define TILE_BYTES     (56ul * 16ul)
  #define TABLE_FP16_U32_OFF  8704u
#elif QTYPE == QT_IQ1_S
  #define TILE_BYTES     (50ul * 16ul)
  #define TABLE_FP16_U32_OFF  8704u
#endif

#if QTYPE == QT_IQ4_XS
static inline void ggml_load_iq4xs_lut(uint tid, __local half *s_kv) {
    if (tid < 16u) {
        int v = (tid == 0u) ? -127 : (tid == 1u) ? -104 : (tid == 2u) ? -83 : (tid == 3u) ? -65 :
                (tid == 4u) ?  -49 : (tid == 5u) ?  -35 : (tid == 6u) ? -22 : (tid == 7u) ? -10 :
                (tid == 8u) ?    1 : (tid == 9u) ?   13 : (tid == 10u) ? 25 : (tid == 11u) ? 38 :
                (tid == 12u) ?  53 : (tid == 13u) ?  69 : (tid == 14u) ? 89 : 113;
        s_kv[tid] = (half)v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#elif defined(HAS_SLM_LUT2)
static inline void ggml_load_slm_lut2(uint tid, __global const uint *tables_u32, __local uint2 *s_lut) {
    __global const uint4 *src = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    __local uint4 *dst = (__local uint4 *)s_lut;
    #pragma unroll
    for (uint i = tid; i < (SLM_LUT_ELEMS >> 1); i += 128u) {
        dst[i] = src[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#endif

static inline uint ggml_ksign(uint s7) {
    return s7 | ((popcount(s7) & 1u) << 7);
}

static inline uint ggml_u32x3_byte(uint w0, uint w1, uint w2, uint idx) {
    uint w = (idx < 4u) ? w0 : ((idx < 8u) ? w1 : w2);
    return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}

static inline uint ggml_u32x4_byte(uint w0, uint w1, uint w2, uint w3, uint idx) {
    uint w = (idx < 4u) ? w0 : ((idx < 8u) ? w1 : ((idx < 12u) ? w2 : w3));
    return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}

static inline float ggml_sign_f(uint sg, uint bit) {
    return (sg & (1u << bit)) ? -1.0f : 1.0f;
}

static inline half ggml_sign_h(uint sg, uint bit) {
    return (sg & (1u << bit)) ? (half)(-1.0f) : (half)(1.0f);
}

static inline float2 f16_u32_to_f32x2(uint u) {
    half2 h = as_half2(u);
    return (float2)((float)h.s0, (float)h.s1);
}

/* Branchless FP16 sign-XOR dot of 8 pre-expanded FP16 magnitudes in `w` (`uint4`) with sign byte `sg` against 8 FP16 in `xp_u32[0..3]`. */
static inline float dot_h8_signed(uint4 w, uint sg, __global const uint *xp_u32) {
    uint4 u = vload4(0, xp_u32);
#if QTYPE == QT_IQ2_S
    uint sx0 = ( sg       * 0x40008000u) & 0x80008000u;
    uint sx1 = ((sg >> 2) * 0x40008000u) & 0x80008000u;
    uint sx2 = ((sg >> 4) * 0x40008000u) & 0x80008000u;
    uint sx3 = ((sg >> 6) * 0x40008000u) & 0x80008000u;
#else
    uint sx0 = ((sg & 0x01u) << 15) | ((sg & 0x02u) << 30);
    uint sx1 = ((sg & 0x04u) << 13) | ((sg & 0x08u) << 28);
    uint sx2 = ((sg & 0x10u) << 11) | ((sg & 0x20u) << 26);
    uint sx3 = ((sg & 0x40u) <<  9) | ((sg & 0x80u) << 24);
#endif
    half2 s = as_half2(w.s0 ^ sx0) * as_half2(u.s0);
    s = fma(as_half2(w.s1 ^ sx1), as_half2(u.s1), s);
    s = fma(as_half2(w.s2 ^ sx2), as_half2(u.s2), s);
    s = fma(as_half2(w.s3 ^ sx3), as_half2(u.s3), s);
    return (float)s.s0 + (float)s.s1;
}

/* Branchless FP16 sign-XOR pack of 8 pre-expanded FP16 magnitudes `w` (`uint4`) with sign byte `sg` and scale `sc` into `int4`. */
static inline int4 pack_h8_signed_h2(uint4 w, uint sg, half sc) {
    half2 sc2 = (half2)(sc, sc);
#if defined(GGML_M64) || (QTYPE == QT_IQ2_S)
    uint sx0 = ( sg       * 0x40008000u) & 0x80008000u;
    uint sx1 = ((sg >> 2) * 0x40008000u) & 0x80008000u;
    uint sx2 = ((sg >> 4) * 0x40008000u) & 0x80008000u;
    uint sx3 = ((sg >> 6) * 0x40008000u) & 0x80008000u;
#else
    uint sx0 = ((sg & 0x01u) << 15) | ((sg & 0x02u) << 30);
    uint sx1 = ((sg & 0x04u) << 13) | ((sg & 0x08u) << 28);
    uint sx2 = ((sg & 0x10u) << 11) | ((sg & 0x20u) << 26);
    uint sx3 = ((sg & 0x40u) <<  9) | ((sg & 0x80u) << 24);
#endif
    return (int4)(
        as_int(as_half2(w.s0 ^ sx0) * sc2),
        as_int(as_half2(w.s1 ^ sx1) * sc2),
        as_int(as_half2(w.s2 ^ sx2) * sc2),
        as_int(as_half2(w.s3 ^ sx3) * sc2)
    );
}

/* =========================================================================
 * 1) B=1 DECODE DOT PRODUCT OVER ONE Tile16x256 BLOCK (256 weights/lane)
 * ========================================================================= */
static inline float ggml_dot_tile256(
    __global const uchar *tile_ptr,
    __global const uint *xp_u32,
    __global const uint *tables_u32
#if QTYPE == QT_IQ4_XS
    , __local const half *kv
#elif defined(HAS_SLM_LUT2)
    , __local const uint2 *lut
#endif
) {
    __global const uint *wp = (__global const uint *)tile_ptr;
    (void)tables_u32;
    float acc = 0.0f;

#if QTYPE == QT_Q8_0
    uint4 dv = intel_sub_group_block_read4(wp);
    float ds[8];
    half2 dh0 = as_half2(dv.s0), dh1 = as_half2(dv.s1), dh2 = as_half2(dv.s2), dh3 = as_half2(dv.s3);
    ds[0] = (float)dh0.s0; ds[1] = (float)dh0.s1; ds[2] = (float)dh1.s0; ds[3] = (float)dh1.s1;
    ds[4] = (float)dh2.s0; ds[5] = (float)dh2.s1; ds[6] = (float)dh3.s0; ds[7] = (float)dh3.s1;
    uint8 qw = intel_sub_group_block_read8(wp + 4u * 16u);
    const half2 c1152 = (half2)(1152.0h, 1152.0h);
    __attribute__((opencl_unroll_hint(1)))
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint8 qw_next;
        if (ib + 1u < 8u) {
            qw_next = intel_sub_group_block_read8(wp + (4u + (ib + 1u) * 8u) * 16u);
        }
        uint w[8] = { qw.s0, qw.s1, qw.s2, qw.s3, qw.s4, qw.s5, qw.s6, qw.s7 };
        half2 sub = (half2)(0.0h, 0.0h);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint2 xu = vload2(0, xp_u32 + ib * 16u + j * 2u);
            uint q = w[j] ^ 0x80808080u;
            half2 v01 = as_half2(0x64006400u | (q & 0xFFu) | ((q & 0xFF00u) << 8)) - c1152;
            half2 v23 = as_half2(0x64006400u | ((q >> 16) & 0xFFu) | ((q >> 8) & 0x00FF0000u)) - c1152;
            sub = fma(v01, as_half2(xu.s0), fma(v23, as_half2(xu.s1), sub));
        }
        acc = fma((float)sub.s0 + (float)sub.s1, ds[ib], acc);
        qw = qw_next;
    }

#elif QTYPE == QT_Q4_K
    uint4 hdr = intel_sub_group_block_read4(wp);
    half2 dm = as_half2(hdr.s0);
    float d = (float)dm.s0, dmin = (float)dm.s1;
    uint scw0 = hdr.s1, scw1 = hdr.s2, scw2 = hdr.s3;
    uint8 qw = intel_sub_group_block_read8(wp + 4u * 16u);
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < 4u; ++g) {
        uint8 qw_next;
        if (g + 1u < 4u) {
            qw_next = intel_sub_group_block_read8(wp + (4u + (g + 1u) * 8u) * 16u);
        }
        uint j0 = g * 2u, j1 = g * 2u + 1u;
        uint sc0 = (j0 < 4u) ? (ggml_u32x3_byte(scw0, scw1, scw2, j0) & 63u)
                             : ((ggml_u32x3_byte(scw0, scw1, scw2, j0 + 4u) & 0xFu) | ((ggml_u32x3_byte(scw0, scw1, scw2, j0 - 4u) >> 6) << 4));
        uint m0  = (j0 < 4u) ? (ggml_u32x3_byte(scw0, scw1, scw2, j0 + 4u) & 63u)
                             : ((ggml_u32x3_byte(scw0, scw1, scw2, j0 + 4u) >> 4) | ((ggml_u32x3_byte(scw0, scw1, scw2, j0) >> 6) << 4));
        uint sc1 = (j1 < 4u) ? (ggml_u32x3_byte(scw0, scw1, scw2, j1) & 63u)
                             : ((ggml_u32x3_byte(scw0, scw1, scw2, j1 + 4u) & 0xFu) | ((ggml_u32x3_byte(scw0, scw1, scw2, j1 - 4u) >> 6) << 4));
        uint m1  = (j1 < 4u) ? (ggml_u32x3_byte(scw0, scw1, scw2, j1 + 4u) & 63u)
                             : ((ggml_u32x3_byte(scw0, scw1, scw2, j1 + 4u) >> 4) | ((ggml_u32x3_byte(scw0, scw1, scw2, j1) >> 6) << 4));
        float d1 = d * (float)sc0, mm1 = dmin * (float)m0;
        float d2 = d * (float)sc1, mm2 = dmin * (float)m1;
        uint w[8] = { qw.s0, qw.s1, qw.s2, qw.s3, qw.s4, qw.s5, qw.s6, qw.s7 };
        half2 sq1 = (half2)(0.0h, 0.0h), sx1 = (half2)(0.0h, 0.0h);
        half2 sq2 = (half2)(0.0h, 0.0h), sx2 = (half2)(0.0h, 0.0h);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            uint2 xu1 = vload2(0, xp_u32 + g * 32u + k * 2u);
            uint2 xu2 = vload2(0, xp_u32 + g * 32u + 16u + k * 2u);
            half2 a0 = as_half2(xu1.s0), a1 = as_half2(xu1.s1);
            half2 b0 = as_half2(xu2.s0), b1 = as_half2(xu2.s1);
            uint q = w[k];
            uint qlo = q & 0x0F0F0F0Fu;
            uint qhi = (q >> 4) & 0x0F0F0F0Fu;
            const half2 c1024 = (half2)(1024.0h, 1024.0h);
            sq1 = fma(as_half2(0x64006400u | (qlo & 0xFu) | ((qlo & 0xF00u) << 8)) - c1024, a0, sq1);
            sq1 = fma(as_half2(0x64006400u | ((qlo >> 16) & 0xFu) | ((qlo >> 8) & 0x000F0000u)) - c1024, a1, sq1);
            sx1 += a0 + a1;
            sq2 = fma(as_half2(0x64006400u | (qhi & 0xFu) | ((qhi & 0xF00u) << 8)) - c1024, b0, sq2);
            sq2 = fma(as_half2(0x64006400u | ((qhi >> 16) & 0xFu) | ((qhi >> 8) & 0x000F0000u)) - c1024, b1, sq2);
            sx2 += b0 + b1;
        }
        acc = fma(d1, (float)sq1.s0 + (float)sq1.s1, fma(-mm1, (float)sx1.s0 + (float)sx1.s1,
              fma(d2, (float)sq2.s0 + (float)sq2.s1, fma(-mm2, (float)sx2.s0 + (float)sx2.s1, acc))));
        qw = qw_next;
    }

#elif QTYPE == QT_IQ4_XS
    uint2 hdr = intel_sub_group_block_read2(wp);
    float d = (float)as_half((ushort)(hdr.s0 & 0xFFFFu));
    uint sh = hdr.s0 >> 16;
    uint sl = hdr.s1;
    __attribute__((opencl_unroll_hint(1)))
    for (uint ib = 0u; ib < 8u; ++ib) {
        int ls = (int)(((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4)) - 32;
        float dl = d * (float)ls;
        uint4 qw = intel_sub_group_block_read4(wp + (2u + ib * 4u) * 16u);
        uint w[4] = { qw.s0, qw.s1, qw.s2, qw.s3 };
        half2 sub = (half2)(0.0h, 0.0h);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint2 xu1 = vload2(0, xp_u32 + ib * 16u + k * 2u);
            uint2 xu2 = vload2(0, xp_u32 + ib * 16u + 8u + k * 2u);
            uint q = w[k];
            sub = fma((half2)(kv[ q        & 0xFu], kv[(q >>  8) & 0xFu]), as_half2(xu1.s0), sub);
            sub = fma((half2)(kv[(q >> 16) & 0xFu], kv[(q >> 24) & 0xFu]), as_half2(xu1.s1), sub);
            sub = fma((half2)(kv[(q >>  4) & 0xFu], kv[(q >> 12) & 0xFu]), as_half2(xu2.s0), sub);
            sub = fma((half2)(kv[(q >> 20) & 0xFu], kv[(q >> 28) & 0xFu]), as_half2(xu2.s1), sub);
        }
        acc = fma(dl, (float)sub.s0 + (float)sub.s1, acc);
    }

#elif QTYPE == QT_IQ3_S
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 27u * 16u)));
    uint2 qhw = intel_sub_group_block_read2(wp + 16u * 16u);
    uint  scw = intel_sub_group_block_read(wp + 26u * 16u);
    uint8 q8_0 = intel_sub_group_block_read8(wp);
    uint8 sg8  = intel_sub_group_block_read8(wp + 18u * 16u);
    uint qa[8] = { q8_0.s0, q8_0.s1, q8_0.s2, q8_0.s3, q8_0.s4, q8_0.s5, q8_0.s6, q8_0.s7 };
    uint sa[8] = { sg8.s0, sg8.s1, sg8.s2, sg8.s3, sg8.s4, sg8.s5, sg8.s6, sg8.s7 };
    #define IQ3S_DOT_SUB(IB, Q0, Q1, QHB, SGW) do { \
        float _db = d * (float)(1u + 2u * ((scw >> (4u * (IB))) & 0xFu)); \
        float _sub = 0.0f; \
        _sub += dot_h8_signed((uint4)(lut[( (Q0)        & 0xFFu) | (((QHB) << 8) & 256u)], lut[(((Q0) >>  8) & 0xFFu) | (((QHB) << 7) & 256u)]),  (SGW)        & 0xFFu, xp_u32 + (IB) * 16u +  0u); \
        _sub += dot_h8_signed((uint4)(lut[(((Q0) >> 16) & 0xFFu) | (((QHB) << 6) & 256u)], lut[(((Q0) >> 24) & 0xFFu) | (((QHB) << 5) & 256u)]), ((SGW) >>  8) & 0xFFu, xp_u32 + (IB) * 16u +  4u); \
        _sub += dot_h8_signed((uint4)(lut[( (Q1)        & 0xFFu) | (((QHB) << 4) & 256u)], lut[(((Q1) >>  8) & 0xFFu) | (((QHB) << 3) & 256u)]), ((SGW) >> 16) & 0xFFu, xp_u32 + (IB) * 16u +  8u); \
        _sub += dot_h8_signed((uint4)(lut[(((Q1) >> 16) & 0xFFu) | (((QHB) << 2) & 256u)], lut[(((Q1) >> 24) & 0xFFu) | (((QHB) << 1) & 256u)]), ((SGW) >> 24) & 0xFFu, xp_u32 + (IB) * 16u + 12u); \
        acc = fma(_db, _sub, acc); \
    } while (0)
    IQ3S_DOT_SUB(0u, qa[0], qa[1],  qhw.s0        & 0xFFu, sa[0]);
    IQ3S_DOT_SUB(1u, qa[2], qa[3], (qhw.s0 >>  8) & 0xFFu, sa[1]);
    uint8 q8_1 = intel_sub_group_block_read8(wp + 8u * 16u);
    IQ3S_DOT_SUB(2u, qa[4], qa[5], (qhw.s0 >> 16) & 0xFFu, sa[2]);
    IQ3S_DOT_SUB(3u, qa[6], qa[7], (qhw.s0 >> 24) & 0xFFu, sa[3]);
    IQ3S_DOT_SUB(4u, q8_1.s0, q8_1.s1,  qhw.s1        & 0xFFu, sa[4]);
    IQ3S_DOT_SUB(5u, q8_1.s2, q8_1.s3, (qhw.s1 >>  8) & 0xFFu, sa[5]);
    IQ3S_DOT_SUB(6u, q8_1.s4, q8_1.s5, (qhw.s1 >> 16) & 0xFFu, sa[6]);
    IQ3S_DOT_SUB(7u, q8_1.s6, q8_1.s7, (qhw.s1 >> 24) & 0xFFu, sa[7]);
    #undef IQ3S_DOT_SUB

#elif QTYPE == QT_Q3_K
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 27u * 16u)));
    uint2 sc01 = intel_sub_group_block_read2(wp + 24u * 16u);
    uint  sc2  = intel_sub_group_block_read(wp + 26u * 16u);
    uint aux[4];
    aux[0] = (sc01.s0 & 0x0f0f0f0fu) | (( sc2        & 0x03030303u) << 4);
    aux[1] = (sc01.s1 & 0x0f0f0f0fu) | (((sc2 >>  2) & 0x03030303u) << 4);
    aux[2] = ((sc01.s0 >> 4) & 0x0f0f0f0fu) | (((sc2 >>  4) & 0x03030303u) << 4);
    aux[3] = ((sc01.s1 >> 4) & 0x0f0f0f0fu) | (((sc2 >>  6) & 0x03030303u) << 4);
    uint8 hm_all = intel_sub_group_block_read8(wp);
    uint hmw[8] = { hm_all.s0, hm_all.s1, hm_all.s2, hm_all.s3, hm_all.s4, hm_all.s5, hm_all.s6, hm_all.s7 };
    uint8 q_all = intel_sub_group_block_read8(wp + 8u * 16u);
    __attribute__((opencl_unroll_hint(1)))
    for (uint n = 0u; n < 2u; ++n) {
        uint8 q_next;
        if (n == 0u) {
            q_next = intel_sub_group_block_read8(wp + 16u * 16u);
        }
        uint qw[8] = { q_all.s0, q_all.s1, q_all.s2, q_all.s3, q_all.s4, q_all.s5, q_all.s6, q_all.s7 };
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint shift = j * 2u;
            uint h_shift = n * 4u + j;
            #pragma unroll
            for (uint half16 = 0u; half16 < 2u; ++half16) {
                uint is = n * 8u + j * 2u + half16;
                int sv = (int)((aux[is >> 2] >> ((is & 3u) * 8u)) & 0xFFu) - 32;
                float dl = d * (float)sv;
                half2 sub = (half2)(0.0h, 0.0h);
                const half2 c1028 = (half2)(1028.0h, 1028.0h);
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint q3  = ((qw[half16 * 4u + w] >> shift) & 0x03030303u)
                             | (((hmw[half16 * 4u + w] >> h_shift) & 0x01010101u) << 2);
                    uint2 xu = vload2(0, xp_u32 + (n * 64u + j * 16u + half16 * 8u) + w * 2u);
                    half2 v01 = as_half2(0x64006400u | (q3 & 0x7u) | ((q3 & 0x700u) << 8)) - c1028;
                    half2 v23 = as_half2(0x64006400u | ((q3 >> 16) & 0x7u) | ((q3 >> 8) & 0x00070000u)) - c1028;
                    sub = fma(v01, as_half2(xu.s0), fma(v23, as_half2(xu.s1), sub));
                }
                acc = fma(dl, (float)sub.s0 + (float)sub.s1, acc);
            }
        }
        q_all = q_next;
    }

#elif QTYPE == QT_IQ3_XXS
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 24u * 16u)));
    uint8 q8_0 = intel_sub_group_block_read8(wp);
    uint8 ss8  = intel_sub_group_block_read8(wp + 16u * 16u);
    #define IQ3X_DOT_SUB(IB, Q0, Q1, AUX) do { \
        float _db = d * (0.5f + (float)((AUX) >> 28)) * 0.5f; \
        float _sub = 0.0f; \
        _sub += dot_h8_signed((uint4)(lut[ (Q0)        & 0xFFu], lut[((Q0) >>  8) & 0xFFu]), ggml_ksign( (AUX)        & 127u), xp_u32 + (IB) * 16u +  0u); \
        _sub += dot_h8_signed((uint4)(lut[((Q0) >> 16) & 0xFFu], lut[((Q0) >> 24) & 0xFFu]), ggml_ksign(((AUX) >>  7) & 127u), xp_u32 + (IB) * 16u +  4u); \
        _sub += dot_h8_signed((uint4)(lut[ (Q1)        & 0xFFu], lut[((Q1) >>  8) & 0xFFu]), ggml_ksign(((AUX) >> 14) & 127u), xp_u32 + (IB) * 16u +  8u); \
        _sub += dot_h8_signed((uint4)(lut[((Q1) >> 16) & 0xFFu], lut[((Q1) >> 24) & 0xFFu]), ggml_ksign(((AUX) >> 21) & 127u), xp_u32 + (IB) * 16u + 12u); \
        acc = fma(_db, _sub, acc); \
    } while (0)
    IQ3X_DOT_SUB(0u, q8_0.s0, q8_0.s1, ss8.s0);
    IQ3X_DOT_SUB(1u, q8_0.s2, q8_0.s3, ss8.s1);
    uint8 q8_1 = intel_sub_group_block_read8(wp + 8u * 16u);
    IQ3X_DOT_SUB(2u, q8_0.s4, q8_0.s5, ss8.s2);
    IQ3X_DOT_SUB(3u, q8_0.s6, q8_0.s7, ss8.s3);
    IQ3X_DOT_SUB(4u, q8_1.s0, q8_1.s1, ss8.s4);
    IQ3X_DOT_SUB(5u, q8_1.s2, q8_1.s3, ss8.s5);
    IQ3X_DOT_SUB(6u, q8_1.s4, q8_1.s5, ss8.s6);
    IQ3X_DOT_SUB(7u, q8_1.s6, q8_1.s7, ss8.s7);
    #undef IQ3X_DOT_SUB

#elif QTYPE == QT_Q2_K
    uint4 scv = intel_sub_group_block_read4(wp);
    uint  dmw = intel_sub_group_block_read(wp + 20u * 16u);
    half2 dm = as_half2(dmw);
    float d = (float)dm.s0, dmin = (float)dm.s1;
    uint scw[4] = { scv.s0, scv.s1, scv.s2, scv.s3 };
    uint8 q_all = intel_sub_group_block_read8(wp + 4u * 16u);
    __attribute__((opencl_unroll_hint(1)))
    for (uint n = 0u; n < 2u; ++n) {
        uint8 q_next;
        if (n == 0u) {
            q_next = intel_sub_group_block_read8(wp + 12u * 16u);
        }
        uint qw[8] = { q_all.s0, q_all.s1, q_all.s2, q_all.s3, q_all.s4, q_all.s5, q_all.s6, q_all.s7 };
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint shift = j * 2u;
            #pragma unroll
            for (uint half16 = 0u; half16 < 2u; ++half16) {
                uint is = n * 8u + j * 2u + half16;
                uint sc = (scw[is >> 2] >> ((is & 3u) * 8u)) & 0xFFu;
                float dl = d * (float)(sc & 0xFu);
                float ml = dmin * (float)(sc >> 4);
                half2 sq = (half2)(0.0h, 0.0h), sx = (half2)(0.0h, 0.0h);
                const half2 c1024 = (half2)(1024.0h, 1024.0h);
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint qs = (qw[half16 * 4u + w] >> shift) & 0x03030303u;
                    uint2 xu = vload2(0, xp_u32 + (n * 64u + j * 16u + half16 * 8u) + w * 2u);
                    half2 x0 = as_half2(xu.s0), x1 = as_half2(xu.s1);
                    sq = fma(as_half2(0x64006400u | (qs & 3u) | ((qs & 0x300u) << 8)) - c1024, x0, sq);
                    sq = fma(as_half2(0x64006400u | ((qs >> 16) & 3u) | ((qs >> 8) & 0x00030000u)) - c1024, x1, sq);
                    sx += x0 + x1;
                }
                acc = fma(dl, (float)sq.s0 + (float)sq.s1, fma(-ml, (float)sx.s0 + (float)sx.s1, acc));
            }
        }
        q_all = q_next;
    }

#elif QTYPE == QT_IQ2_S
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 20u * 16u)));
    uint4 qhs  = intel_sub_group_block_read4(wp + 16u * 16u);
    uint4 q4_0  = intel_sub_group_block_read4(wp);
    uint4 sg4_0 = intel_sub_group_block_read4(wp + 8u * 16u);
    #define IQ2S_DOT_SUB(IB, QSW, SGW, QHB, SCB) do { \
        float _db0 = d * (0.5f + (float)((SCB) & 0xFu)) * 0.25f; \
        float _db1 = d * (0.5f + (float)((SCB) >> 4))   * 0.25f; \
        uint _i0 = ( (QSW)        & 0xFFu) | (((QHB) << 8) & 0x300u); \
        uint _i1 = (((QSW) >>  8) & 0xFFu) | (((QHB) << 6) & 0x300u); \
        uint _i2 = (((QSW) >> 16) & 0xFFu) | (((QHB) << 4) & 0x300u); \
        uint _i3 = (((QSW) >> 24) & 0xFFu) | (((QHB) << 2) & 0x300u); \
        float _s0 = dot_h8_signed(lut[_i0],  (SGW)        & 0xFFu, xp_u32 + (IB) * 16u +  0u) \
                  + dot_h8_signed(lut[_i1], ((SGW) >>  8) & 0xFFu, xp_u32 + (IB) * 16u +  4u); \
        float _s1 = dot_h8_signed(lut[_i2], ((SGW) >> 16) & 0xFFu, xp_u32 + (IB) * 16u +  8u) \
                  + dot_h8_signed(lut[_i3], ((SGW) >> 24) & 0xFFu, xp_u32 + (IB) * 16u + 12u); \
        acc = fma(_db0, _s0, fma(_db1, _s1, acc)); \
    } while (0)
    IQ2S_DOT_SUB(0u, q4_0.s0, sg4_0.s0,  qhs.s0        & 0xFFu,  qhs.s2        & 0xFFu);
    IQ2S_DOT_SUB(1u, q4_0.s1, sg4_0.s1, (qhs.s0 >>  8) & 0xFFu, (qhs.s2 >>  8) & 0xFFu);
    uint4 q4_1  = intel_sub_group_block_read4(wp + 4u * 16u);
    uint4 sg4_1 = intel_sub_group_block_read4(wp + 12u * 16u);
    IQ2S_DOT_SUB(2u, q4_0.s2, sg4_0.s2, (qhs.s0 >> 16) & 0xFFu, (qhs.s2 >> 16) & 0xFFu);
    IQ2S_DOT_SUB(3u, q4_0.s3, sg4_0.s3, (qhs.s0 >> 24) & 0xFFu, (qhs.s2 >> 24) & 0xFFu);
    IQ2S_DOT_SUB(4u, q4_1.s0, sg4_1.s0,  qhs.s1        & 0xFFu,  qhs.s3        & 0xFFu);
    IQ2S_DOT_SUB(5u, q4_1.s1, sg4_1.s1, (qhs.s1 >>  8) & 0xFFu, (qhs.s3 >>  8) & 0xFFu);
    IQ2S_DOT_SUB(6u, q4_1.s2, sg4_1.s2, (qhs.s1 >> 16) & 0xFFu, (qhs.s3 >> 16) & 0xFFu);
    IQ2S_DOT_SUB(7u, q4_1.s3, sg4_1.s3, (qhs.s1 >> 24) & 0xFFu, (qhs.s3 >> 24) & 0xFFu);
    #undef IQ2S_DOT_SUB

#elif QTYPE == QT_IQ2_XS
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 18u * 16u)));
    uint2 scv = intel_sub_group_block_read2(wp + 16u * 16u);
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint8 q8 = intel_sub_group_block_read8(wp + (hh * 8u) * 16u);
        uint qa[8] = { q8.s0, q8.s1, q8.s2, q8.s3, q8.s4, q8.s5, q8.s6, q8.s7 };
        uint sc_w = (hh == 0u) ? scv.s0 : scv.s1;
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            uint scb = (sc_w >> (b4 * 8u)) & 0xFFu;
            float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
            float db1 = d * (0.5f + (float)(scb >> 4))   * 0.25f;
            uint w0 = qa[b4 * 2u + 0u], w1 = qa[b4 * 2u + 1u];
            uint e0 = w0 & 0xFFFFu, e1 = w0 >> 16, e2 = w1 & 0xFFFFu, e3 = w1 >> 16;
            float sub0 = dot_h8_signed(lut[e0 & 511u], ggml_ksign(e0 >> 9), xp_u32 + ib * 16u +  0u)
                       + dot_h8_signed(lut[e1 & 511u], ggml_ksign(e1 >> 9), xp_u32 + ib * 16u +  4u);
            float sub1 = dot_h8_signed(lut[e2 & 511u], ggml_ksign(e2 >> 9), xp_u32 + ib * 16u +  8u)
                       + dot_h8_signed(lut[e3 & 511u], ggml_ksign(e3 >> 9), xp_u32 + ib * 16u + 12u);
            acc = fma(db0, sub0, fma(db1, sub1, acc));
        }
    }

#elif QTYPE == QT_Q2_0
    uint2 dv = intel_sub_group_block_read2(wp);
    half2 dh0 = as_half2(dv.s0), dh1 = as_half2(dv.s1);
    float ds[4] = { (float)dh0.s0, (float)dh0.s1, (float)dh1.s0, (float)dh1.s1 };
    __attribute__((opencl_unroll_hint(1)))
    for (uint ib = 0u; ib < 4u; ++ib) {
        uint4 qw = intel_sub_group_block_read4(wp + (2u + ib * 4u) * 16u);
        uint w[4] = { qw.s0, qw.s1, qw.s2, qw.s3 };
        half2 sub = (half2)(0.0h, 0.0h);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint q = w[k];
            uint4 u0 = vload4(0, xp_u32 + ib * 32u + k * 8u);
            uint4 u1 = vload4(1, xp_u32 + ib * 32u + k * 8u);
            uint xu[8] = { u0.s0, u0.s1, u0.s2, u0.s3, u1.s0, u1.s1, u1.s2, u1.s3 };
            const half2 c1025 = (half2)(1025.0h, 1025.0h);
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                uint qp = (q >> (4u * p)) & 0xFu;
                half2 v = as_half2(0x64006400u | (qp & 3u) | ((qp & 0xCu) << 14)) - c1025;
                sub = fma(v, as_half2(xu[p]), sub);
            }
        }
        acc = fma(ds[ib], (float)sub.s0 + (float)sub.s1, acc);
    }

#elif QTYPE == QT_IQ2_XXS
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 16u * 16u)));
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint8 q8 = intel_sub_group_block_read8(wp + (hh * 8u) * 16u);
        uint qa[8] = { q8.s0, q8.s1, q8.s2, q8.s3, q8.s4, q8.s5, q8.s6, q8.s7 };
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            uint a0 = qa[b4 * 2u + 0u], a1 = qa[b4 * 2u + 1u];
            float db = d * (0.5f + (float)(a1 >> 28)) * 0.25f;
            float sub = dot_h8_signed(lut[ a0        & 0xFFu], ggml_ksign( a1        & 127u), xp_u32 + ib * 16u +  0u)
                      + dot_h8_signed(lut[(a0 >>  8) & 0xFFu], ggml_ksign((a1 >>  7) & 127u), xp_u32 + ib * 16u +  4u)
                      + dot_h8_signed(lut[(a0 >> 16) & 0xFFu], ggml_ksign((a1 >> 14) & 127u), xp_u32 + ib * 16u +  8u)
                      + dot_h8_signed(lut[(a0 >> 24) & 0xFFu], ggml_ksign((a1 >> 21) & 127u), xp_u32 + ib * 16u + 12u);
            acc = fma(db, sub, acc);
        }
    }

#elif QTYPE == QT_IQ1_M
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    uint2 scv = intel_sub_group_block_read2(wp + 12u * 16u);
    uint sc[4] = { scv.s0 & 0xFFFFu, scv.s0 >> 16, scv.s1 & 0xFFFFu, scv.s1 >> 16 };
    ushort d_u16 = (ushort)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    float d = (float)as_half(d_u16);
    uint4 qhv = intel_sub_group_block_read4(wp + 8u * 16u);
    uint qha[4] = { qhv.s0, qhv.s1, qhv.s2, qhv.s3 };
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint4 q4 = intel_sub_group_block_read4(wp + (hh * 4u) * 16u);
        uint qa[4] = { q4.s0, q4.s1, q4.s2, q4.s3 };
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            uint qsw = qa[b4];
            uint qhp = (qha[ib >> 1] >> ((ib & 1u) * 16u)) & 0xFFFFu;
            uint qh0 = qhp & 0xFFu, qh1 = qhp >> 8;
            uint scu = sc[ib >> 1];
            float dl0 = d * (float)(2u * ((scu >> (6u * (ib & 1u) + 0u)) & 7u) + 1u);
            float dl1 = d * (float)(2u * ((scu >> (6u * (ib & 1u) + 3u)) & 7u) + 1u);
            uint idxs[4] = {
                ( qsw        & 0xFFu) | ((qh0 << 8) & 0x700u),
                ((qsw >>  8) & 0xFFu) | ((qh0 << 4) & 0x700u),
                ((qsw >> 16) & 0xFFu) | ((qh1 << 8) & 0x700u),
                ((qsw >> 24) & 0xFFu) | ((qh1 << 4) & 0x700u),
            };
            half deltas[4] = {
                (qh0 & 0x08u) ? (half)(-1.125f) : (half)(-0.875f),
                (qh0 & 0x80u) ? (half)(-1.125f) : (half)(-0.875f),
                (qh1 & 0x08u) ? (half)(-1.125f) : (half)(-0.875f),
                (qh1 & 0x80u) ? (half)(-1.125f) : (half)(-0.875f),
            };
            float sub0 = 0.0f, sub1 = 0.0f;
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                uint4 w = lut[idxs[l]];
                uint4 u = vload4(0, xp_u32 + ib * 16u + l * 4u);
                half2 dl2 = (half2)(deltas[l], deltas[l]);
                half2 s = (as_half2(w.s0) + dl2) * as_half2(u.s0);
                s = fma(as_half2(w.s1) + dl2, as_half2(u.s1), s);
                s = fma(as_half2(w.s2) + dl2, as_half2(u.s2), s);
                s = fma(as_half2(w.s3) + dl2, as_half2(u.s3), s);
                float v = (float)s.s0 + (float)s.s1;
                if (l < 2u) sub0 += v; else sub1 += v;
            }
            acc = fma(dl0, sub0, fma(dl1, sub1, acc));
        }
    }

#elif QTYPE == QT_IQ1_S
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 12u * 16u)));
    uint4 qhv = intel_sub_group_block_read4(wp + 8u * 16u);
    uint qha[4] = { qhv.s0, qhv.s1, qhv.s2, qhv.s3 };
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint4 q4 = intel_sub_group_block_read4(wp + (hh * 4u) * 16u);
        uint qa[4] = { q4.s0, q4.s1, q4.s2, q4.s3 };
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            uint qsw = qa[b4];
            uint qhu = (qha[ib >> 1] >> ((ib & 1u) * 16u)) & 0xFFFFu;
            float dl = d * (float)(2u * ((qhu >> 12) & 7u) + 1u);
            half delta = (qhu & 0x8000u) ? (half)(-1.125f) : (half)(-0.875f);
            half2 dl2 = (half2)(delta, delta);
            float sub = 0.0f;
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                uint idx = ((qsw >> (8u * l)) & 0xFFu) | (((qhu >> (3u * l)) & 7u) << 8);
                uint4 w = lut[idx];
                uint4 u = vload4(0, xp_u32 + ib * 16u + l * 4u);
                half2 s = (as_half2(w.s0) + dl2) * as_half2(u.s0);
                s = fma(as_half2(w.s1) + dl2, as_half2(u.s1), s);
                s = fma(as_half2(w.s2) + dl2, as_half2(u.s2), s);
                s = fma(as_half2(w.s3) + dl2, as_half2(u.s3), s);
                sub += (float)s.s0 + (float)s.s1;
            }
            acc = fma(dl, sub, acc);
        }
    }
#endif

    return acc;
}

/* =========================================================================
 * 2) M=16 (128-GRF) / M=64 (256-GRF, -DGGML_M64) XMX FP16 DPAS OVER Tile16x256
 * ========================================================================= */
#ifdef GGML_M64
#define PREFETCH_X32(KX) do { } while (0)
#define DPAS_USE32(KX, B0, B1) DPAS_PAIR32((KX), (B0), (B1))
#define DPAS_PAIR32(KX, B0, B1) do { \
    int8 _b0 = (B0), _b1 = (B1); \
    ushort _ab0[16], _ab1[16]; \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base +  0), _ab0); \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base +  8), _ab1); \
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[0])), _b0, c0); \
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[0])), _b0, c1); \
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[8])), _b1, c0); \
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[8])), _b1, c1); \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base + 16), _ab0); \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base + 24), _ab1); \
    c2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[0])), _b0, c2); \
    c3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[0])), _b0, c3); \
    c2 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[8])), _b1, c2); \
    c3 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[8])), _b1, c3); \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base + 32), _ab0); \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base + 40), _ab1); \
    c4 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[0])), _b0, c4); \
    c5 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[0])), _b0, c5); \
    c4 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[8])), _b1, c4); \
    c5 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[8])), _b1, c5); \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base + 48), _ab0); \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base + 56), _ab1); \
    c6 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[0])), _b0, c6); \
    c7 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[0])), _b0, c7); \
    c6 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[8])), _b1, c6); \
    c7 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[8])), _b1, c7); \
} while (0)

static inline void ggml_dpas_tile256(
    __global const uchar *tile_ptr,
    __global const ushort *x_f16,
    int xb, int m_i, int m_base, int kx_base,
    __global const uint *tables_u32,
#if QTYPE == QT_IQ4_XS
    __local const half *kv,
#elif defined(HAS_SLM_LUT2)
    __local const uint2 *lut,
#endif
    float8 *c0_io, float8 *c1_io, float8 *c2_io, float8 *c3_io,
    float8 *c4_io, float8 *c5_io, float8 *c6_io, float8 *c7_io
) {
    __global const uint *wp = (__global const uint *)tile_ptr;
    (void)tables_u32;
    float8 c0 = *c0_io, c1 = *c1_io, c2 = *c2_io, c3 = *c3_io;
    float8 c4 = *c4_io, c5 = *c5_io, c6 = *c6_io, c7 = *c7_io;
#else
#define PREFETCH_X32(KX) do { } while (0)
#define DPAS_USE32(KX, B0, B1) DPAS_PAIR32((KX), (B0), (B1))
#define DPAS_PAIR32(KX, B0, B1) do { \
    ushort _ab0[16], _ab1[16]; \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base), _ab0); \
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)x_f16, xb, m_i, xb, (int2)((KX), m_base + 8), _ab1); \
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[0])), (B0), c0); \
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[0])), (B0), c1); \
    c0 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab0[8])), (B1), c0); \
    c1 = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, &_ab1[8])), (B1), c1); \
} while (0)

static inline void ggml_dpas_tile256(
    __global const uchar *tile_ptr,
    __global const ushort *x_f16,
    int xb, int m_i, int m_base, int kx_base,
    __global const uint *tables_u32,
#if QTYPE == QT_IQ4_XS
    __local const half *kv,
#elif defined(HAS_SLM_LUT2)
    __local const uint2 *lut,
#endif
    float8 *c0_io, float8 *c1_io
) {
    __global const uint *wp = (__global const uint *)tile_ptr;
    (void)tables_u32;
    float8 c0 = *c0_io, c1 = *c1_io;
#endif

#if QTYPE == QT_Q8_0
    uint4 dv = intel_sub_group_block_read4(wp);
    half2 dh0 = as_half2(dv.s0), dh1 = as_half2(dv.s1), dh2 = as_half2(dv.s2), dh3 = as_half2(dv.s3);
    half ds[8] = { dh0.s0, dh0.s1, dh1.s0, dh1.s1, dh2.s0, dh2.s1, dh3.s0, dh3.s1 };
    uint8 qw = intel_sub_group_block_read8(wp + 4u * 16u);
    const half2 c1152 = (half2)(1152.0h, 1152.0h);
    __attribute__((opencl_unroll_hint(1)))
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint8 qw_next;
        if (ib + 1u < 8u) {
            qw_next = intel_sub_group_block_read8(wp + (4u + (ib + 1u) * 8u) * 16u);
        }
        half dl = ds[ib];
        half2 dl2 = (half2)(dl, dl);
        uint w[8] = { qw.s0, qw.s1, qw.s2, qw.s3, qw.s4, qw.s5, qw.s6, qw.s7 };
        int b0a[8], b1a[8];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint q0 = w[j] ^ 0x80808080u;
            uint q1 = w[j + 4u] ^ 0x80808080u;
            b0a[j*2+0] = as_int((as_half2(0x64006400u | (q0 & 0xFFu) | ((q0 & 0xFF00u) << 8)) - c1152) * dl2);
            b0a[j*2+1] = as_int((as_half2(0x64006400u | ((q0 >> 16) & 0xFFu) | ((q0 >> 8) & 0x00FF0000u)) - c1152) * dl2);
            b1a[j*2+0] = as_int((as_half2(0x64006400u | (q1 & 0xFFu) | ((q1 & 0xFF00u) << 8)) - c1152) * dl2);
            b1a[j*2+1] = as_int((as_half2(0x64006400u | ((q1 >> 16) & 0xFFu) | ((q1 >> 8) & 0x00FF0000u)) - c1152) * dl2);
        }
        int8 b0 = (int8)(b0a[0], b0a[1], b0a[2], b0a[3], b0a[4], b0a[5], b0a[6], b0a[7]);
        int8 b1 = (int8)(b1a[0], b1a[1], b1a[2], b1a[3], b1a[4], b1a[5], b1a[6], b1a[7]);
        DPAS_USE32(kx_base + (int)(ib * 32u), b0, b1);
        qw = qw_next;
    }

#elif QTYPE == QT_Q4_K
    uint4 hdr = intel_sub_group_block_read4(wp);
    half2 dm = as_half2(hdr.s0);
    float d = (float)dm.s0, dmin = (float)dm.s1;
    uint scw0 = hdr.s1, scw1 = hdr.s2, scw2 = hdr.s3;
#ifdef GGML_M64
    uint8 qw = intel_sub_group_block_read8(wp + 4u * 16u);
#endif
    __attribute__((opencl_unroll_hint(1)))
    for (uint g = 0u; g < 4u; ++g) {
#ifdef GGML_M64
        uint8 qw_next;
        if (g + 1u < 4u) {
            qw_next = intel_sub_group_block_read8(wp + (4u + (g + 1u) * 8u) * 16u);
        }
#else
        uint8 qw = intel_sub_group_block_read8(wp + (4u + g * 8u) * 16u);
#endif
        uint j0 = g * 2u, j1 = g * 2u + 1u;
        uint sc0 = (j0 < 4u) ? (ggml_u32x3_byte(scw0, scw1, scw2, j0) & 63u)
                             : ((ggml_u32x3_byte(scw0, scw1, scw2, j0 + 4u) & 0xFu) | ((ggml_u32x3_byte(scw0, scw1, scw2, j0 - 4u) >> 6) << 4));
        uint m0  = (j0 < 4u) ? (ggml_u32x3_byte(scw0, scw1, scw2, j0 + 4u) & 63u)
                             : ((ggml_u32x3_byte(scw0, scw1, scw2, j0 + 4u) >> 4) | ((ggml_u32x3_byte(scw0, scw1, scw2, j0) >> 6) << 4));
        uint sc1 = (j1 < 4u) ? (ggml_u32x3_byte(scw0, scw1, scw2, j1) & 63u)
                             : ((ggml_u32x3_byte(scw0, scw1, scw2, j1 + 4u) & 0xFu) | ((ggml_u32x3_byte(scw0, scw1, scw2, j1 - 4u) >> 6) << 4));
        uint m1  = (j1 < 4u) ? (ggml_u32x3_byte(scw0, scw1, scw2, j1 + 4u) & 63u)
                             : ((ggml_u32x3_byte(scw0, scw1, scw2, j1 + 4u) >> 4) | ((ggml_u32x3_byte(scw0, scw1, scw2, j1) >> 6) << 4));
        half d1 = (half)(d * (float)sc0), mm1 = (half)(dmin * (float)m0);
        half d2 = (half)(d * (float)sc1), mm2 = (half)(dmin * (float)m1);
        uint w[8] = { qw.s0, qw.s1, qw.s2, qw.s3, qw.s4, qw.s5, qw.s6, qw.s7 };
        int lo0[8], lo1[8], hi0[8], hi1[8];
        half2 d1_2 = (half2)(d1, d1), mm1_2 = (half2)(mm1, mm1);
        half2 d2_2 = (half2)(d2, d2), mm2_2 = (half2)(mm2, mm2);
        const half2 c1024 = (half2)(1024.0h, 1024.0h);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint qa = w[k], qb = w[k + 4u];
            uint qal = qa & 0x0F0F0F0Fu, qbl = qb & 0x0F0F0F0Fu;
            uint qah = (qa >> 4) & 0x0F0F0F0Fu, qbh = (qb >> 4) & 0x0F0F0F0Fu;
            lo0[k*2+0] = as_int(fma(as_half2(0x64006400u | (qal & 0xFu) | ((qal & 0xF00u) << 8)) - c1024, d1_2, -mm1_2));
            lo0[k*2+1] = as_int(fma(as_half2(0x64006400u | ((qal >> 16) & 0xFu) | ((qal >> 8) & 0x000F0000u)) - c1024, d1_2, -mm1_2));
            lo1[k*2+0] = as_int(fma(as_half2(0x64006400u | (qbl & 0xFu) | ((qbl & 0xF00u) << 8)) - c1024, d1_2, -mm1_2));
            lo1[k*2+1] = as_int(fma(as_half2(0x64006400u | ((qbl >> 16) & 0xFu) | ((qbl >> 8) & 0x000F0000u)) - c1024, d1_2, -mm1_2));
            hi0[k*2+0] = as_int(fma(as_half2(0x64006400u | (qah & 0xFu) | ((qah & 0xF00u) << 8)) - c1024, d2_2, -mm2_2));
            hi0[k*2+1] = as_int(fma(as_half2(0x64006400u | ((qah >> 16) & 0xFu) | ((qah >> 8) & 0x000F0000u)) - c1024, d2_2, -mm2_2));
            hi1[k*2+0] = as_int(fma(as_half2(0x64006400u | (qbh & 0xFu) | ((qbh & 0xF00u) << 8)) - c1024, d2_2, -mm2_2));
            hi1[k*2+1] = as_int(fma(as_half2(0x64006400u | ((qbh >> 16) & 0xFu) | ((qbh >> 8) & 0x000F0000u)) - c1024, d2_2, -mm2_2));
        }
        DPAS_PAIR32(kx_base + (int)(g * 64u),
            (int8)(lo0[0], lo0[1], lo0[2], lo0[3], lo0[4], lo0[5], lo0[6], lo0[7]),
            (int8)(lo1[0], lo1[1], lo1[2], lo1[3], lo1[4], lo1[5], lo1[6], lo1[7]));
        DPAS_PAIR32(kx_base + (int)(g * 64u + 32u),
            (int8)(hi0[0], hi0[1], hi0[2], hi0[3], hi0[4], hi0[5], hi0[6], hi0[7]),
            (int8)(hi1[0], hi1[1], hi1[2], hi1[3], hi1[4], hi1[5], hi1[6], hi1[7]));
#ifdef GGML_M64
        qw = qw_next;
#endif
    }

#elif QTYPE == QT_IQ4_XS
    uint2 hdr = intel_sub_group_block_read2(wp);
    float d = (float)as_half((ushort)(hdr.s0 & 0xFFFFu));
    uint sh = hdr.s0 >> 16;
    uint sl = hdr.s1;
    __attribute__((opencl_unroll_hint(1)))
    for (uint ib = 0u; ib < 8u; ++ib) {
        PREFETCH_X32(kx_base + (int)(ib * 32u));
        int ls = (int)(((sl >> (4u * ib)) & 0xFu) | (((sh >> (2u * ib)) & 3u) << 4)) - 32;
        half dl = (half)(d * (float)ls);
        uint4 qw = intel_sub_group_block_read4(wp + (2u + ib * 4u) * 16u);
        uint w[4] = { qw.s0, qw.s1, qw.s2, qw.s3 };
        int b0a[8], b1a[8];
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            uint q = w[k];
            b0a[k*2+0] = as_int((half2)(kv[ q        & 0xFu] * dl, kv[(q >>  8) & 0xFu] * dl));
            b0a[k*2+1] = as_int((half2)(kv[(q >> 16) & 0xFu] * dl, kv[(q >> 24) & 0xFu] * dl));
            b1a[k*2+0] = as_int((half2)(kv[(q >>  4) & 0xFu] * dl, kv[(q >> 12) & 0xFu] * dl));
            b1a[k*2+1] = as_int((half2)(kv[(q >> 20) & 0xFu] * dl, kv[(q >> 28) & 0xFu] * dl));
        }
        DPAS_USE32(kx_base + (int)(ib * 32u),
            (int8)(b0a[0], b0a[1], b0a[2], b0a[3], b0a[4], b0a[5], b0a[6], b0a[7]),
            (int8)(b1a[0], b1a[1], b1a[2], b1a[3], b1a[4], b1a[5], b1a[6], b1a[7]));
    }

#elif QTYPE == QT_IQ3_S
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 27u * 16u)));
    uint2 qhw = intel_sub_group_block_read2(wp + 16u * 16u);
    uint  scw = intel_sub_group_block_read(wp + 26u * 16u);
    uint8 q8  = intel_sub_group_block_read8(wp);
    uint8 sg8 = intel_sub_group_block_read8(wp + 18u * 16u);
#ifdef GGML_M64
    // Compact L1-I loop (< 23 KB vs 47.9 KB unrolled -> -27 us on M=64 prefill!).
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint8 q8_next;
        if (hh == 0u) {
            q8_next = intel_sub_group_block_read8(wp + 8u * 16u);
        }
        uint qh_w = (hh == 0u) ? qhw.s0 : qhw.s1;
        uint4 sg4 = (hh == 0u) ? sg8.lo : sg8.hi;
        __attribute__((opencl_unroll_hint(1)))
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            PREFETCH_X32(kx_base + (int)(ib * 32u));
            uint q0 = (b4 < 2u) ? ((b4 == 0u) ? q8.s0 : q8.s2) : ((b4 == 2u) ? q8.s4 : q8.s6);
            uint q1 = (b4 < 2u) ? ((b4 == 0u) ? q8.s1 : q8.s3) : ((b4 == 2u) ? q8.s5 : q8.s7);
            uint sgw = (b4 < 2u) ? ((b4 == 0u) ? sg4.s0 : sg4.s1) : ((b4 == 2u) ? sg4.s2 : sg4.s3);
            uint qhb = (qh_w >> (b4 * 8u)) & 0xFFu;
            half db = (half)(d * (float)(1u + 2u * ((scw >> (4u * ib)) & 0xFu)));
            int4 p0 = pack_h8_signed_h2((uint4)(lut[( q0        & 0xFFu) | ((qhb << 8) & 256u)], lut[((q0 >>  8) & 0xFFu) | ((qhb << 7) & 256u)]),  sgw        & 0xFFu, db);
            int4 p1 = pack_h8_signed_h2((uint4)(lut[((q0 >> 16) & 0xFFu) | ((qhb << 6) & 256u)], lut[((q0 >> 24) & 0xFFu) | ((qhb << 5) & 256u)]), (sgw >>  8) & 0xFFu, db);
            int4 p2 = pack_h8_signed_h2((uint4)(lut[( q1        & 0xFFu) | ((qhb << 4) & 256u)], lut[((q1 >>  8) & 0xFFu) | ((qhb << 3) & 256u)]), (sgw >> 16) & 0xFFu, db);
            int4 p3 = pack_h8_signed_h2((uint4)(lut[((q1 >> 16) & 0xFFu) | ((qhb << 2) & 256u)], lut[((q1 >> 24) & 0xFFu) | ((qhb << 1) & 256u)]), (sgw >> 24) & 0xFFu, db);
            DPAS_USE32(kx_base + (int)(ib * 32u), (int8)(p0, p1), (int8)(p2, p3));
        }
        q8 = q8_next;
    }
#else
    #define IQ3S_DPAS_SUB(IB, Q0, Q1, QHB, SGW) do { \
        PREFETCH_X32(kx_base + (int)((IB) * 32u)); \
        half _db = (half)(d * (float)(1u + 2u * ((scw >> (4u * (IB))) & 0xFu))); \
        int4 _p0 = pack_h8_signed_h2((uint4)(lut[( (Q0)        & 0xFFu) | (((QHB) << 8) & 256u)], lut[(((Q0) >>  8) & 0xFFu) | (((QHB) << 7) & 256u)]),  (SGW)        & 0xFFu, _db); \
        int4 _p1 = pack_h8_signed_h2((uint4)(lut[(((Q0) >> 16) & 0xFFu) | (((QHB) << 6) & 256u)], lut[(((Q0) >> 24) & 0xFFu) | (((QHB) << 5) & 256u)]), ((SGW) >>  8) & 0xFFu, _db); \
        int4 _p2 = pack_h8_signed_h2((uint4)(lut[( (Q1)        & 0xFFu) | (((QHB) << 4) & 256u)], lut[(((Q1) >>  8) & 0xFFu) | (((QHB) << 3) & 256u)]), ((SGW) >> 16) & 0xFFu, _db); \
        int4 _p3 = pack_h8_signed_h2((uint4)(lut[(((Q1) >> 16) & 0xFFu) | (((QHB) << 2) & 256u)], lut[(((Q1) >> 24) & 0xFFu) | (((QHB) << 1) & 256u)]), ((SGW) >> 24) & 0xFFu, _db); \
        DPAS_USE32(kx_base + (int)((IB) * 32u), (int8)(_p0, _p1), (int8)(_p2, _p3)); \
    } while (0)
    IQ3S_DPAS_SUB(0u, q8.s0, q8.s1,  qhw.s0        & 0xFFu, sg8.s0);
    IQ3S_DPAS_SUB(1u, q8.s2, q8.s3, (qhw.s0 >>  8) & 0xFFu, sg8.s1);
    uint8 q8_1 = intel_sub_group_block_read8(wp + 8u * 16u);
    IQ3S_DPAS_SUB(2u, q8.s4, q8.s5, (qhw.s0 >> 16) & 0xFFu, sg8.s2);
    IQ3S_DPAS_SUB(3u, q8.s6, q8.s7, (qhw.s0 >> 24) & 0xFFu, sg8.s3);
    IQ3S_DPAS_SUB(4u, q8_1.s0, q8_1.s1,  qhw.s1        & 0xFFu, sg8.s4);
    IQ3S_DPAS_SUB(5u, q8_1.s2, q8_1.s3, (qhw.s1 >>  8) & 0xFFu, sg8.s5);
    IQ3S_DPAS_SUB(6u, q8_1.s4, q8_1.s5, (qhw.s1 >> 16) & 0xFFu, sg8.s6);
    IQ3S_DPAS_SUB(7u, q8_1.s6, q8_1.s7, (qhw.s1 >> 24) & 0xFFu, sg8.s7);
    #undef IQ3S_DPAS_SUB
#endif

#elif QTYPE == QT_Q3_K
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 27u * 16u)));
    uint2 sc01 = intel_sub_group_block_read2(wp + 24u * 16u);
    uint  sc2  = intel_sub_group_block_read(wp + 26u * 16u);
    uint aux0 = (sc01.s0 & 0x0f0f0f0fu) | (( sc2        & 0x03030303u) << 4);
    uint aux1 = (sc01.s1 & 0x0f0f0f0fu) | (((sc2 >>  2) & 0x03030303u) << 4);
    uint aux2 = ((sc01.s0 >> 4) & 0x0f0f0f0fu) | (((sc2 >>  4) & 0x03030303u) << 4);
    uint aux3 = ((sc01.s1 >> 4) & 0x0f0f0f0fu) | (((sc2 >>  6) & 0x03030303u) << 4);
    uint8 hm_all = intel_sub_group_block_read8(wp);
    uint hmw[8] = { hm_all.s0, hm_all.s1, hm_all.s2, hm_all.s3, hm_all.s4, hm_all.s5, hm_all.s6, hm_all.s7 };
#ifdef GGML_M64
    uint8 q_all = intel_sub_group_block_read8(wp + 8u * 16u);
#endif
    __attribute__((opencl_unroll_hint(1)))
    for (uint n = 0u; n < 2u; ++n) {
#ifdef GGML_M64
        uint8 q_next;
        if (n == 0u) {
            q_next = intel_sub_group_block_read8(wp + 16u * 16u);
        }
#else
        uint8 q_all = intel_sub_group_block_read8(wp + (8u + n * 8u) * 16u);
#endif
        uint qw[8] = { q_all.s0, q_all.s1, q_all.s2, q_all.s3, q_all.s4, q_all.s5, q_all.s6, q_all.s7 };
        for (uint j = 0u; j < 4u; ++j) {
            PREFETCH_X32(kx_base + (int)(n * 128u + j * 32u));
            uint shift = j * 2u;
            uint h_shift = n * 4u + j;
            uint is0 = n * 8u + j * 2u, is1 = is0 + 1u;
            half dl0 = (half)(d * (float)((int)ggml_u32x4_byte(aux0, aux1, aux2, aux3, is0) - 32));
            half dl1 = (half)(d * (float)((int)ggml_u32x4_byte(aux0, aux1, aux2, aux3, is1) - 32));
            half2 d0_2 = (half2)(dl0, dl0), d1_2 = (half2)(dl1, dl1);
            const half2 c1028 = (half2)(1028.0h, 1028.0h);
            int b0a[8], b1a[8];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q3_0 = ((qw[w] >> shift) & 0x03030303u)
                          | (((hmw[w] >> h_shift) & 0x01010101u) << 2);
                uint q3_1 = ((qw[w + 4u] >> shift) & 0x03030303u)
                          | (((hmw[w + 4u] >> h_shift) & 0x01010101u) << 2);
                b0a[w*2+0] = as_int((as_half2(0x64006400u | (q3_0 & 0x7u) | ((q3_0 & 0x700u) << 8)) - c1028) * d0_2);
                b0a[w*2+1] = as_int((as_half2(0x64006400u | ((q3_0 >> 16) & 0x7u) | ((q3_0 >> 8) & 0x00070000u)) - c1028) * d0_2);
                b1a[w*2+0] = as_int((as_half2(0x64006400u | (q3_1 & 0x7u) | ((q3_1 & 0x700u) << 8)) - c1028) * d1_2);
                b1a[w*2+1] = as_int((as_half2(0x64006400u | ((q3_1 >> 16) & 0x7u) | ((q3_1 >> 8) & 0x00070000u)) - c1028) * d1_2);
            }
            DPAS_USE32(kx_base + (int)(n * 128u + j * 32u),
                (int8)(b0a[0], b0a[1], b0a[2], b0a[3], b0a[4], b0a[5], b0a[6], b0a[7]),
                (int8)(b1a[0], b1a[1], b1a[2], b1a[3], b1a[4], b1a[5], b1a[6], b1a[7]));
        }
#ifdef GGML_M64
        q_all = q_next;
#endif
    }

#elif QTYPE == QT_IQ3_XXS
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 24u * 16u)));
    uint8 q8  = intel_sub_group_block_read8(wp);
    uint8 ss8 = intel_sub_group_block_read8(wp + 16u * 16u);
#ifdef GGML_M64
    // Compact L1-I loop (< 22 KB vs 47.0 KB unrolled -> faster M=64 prefill!).
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint8 q8_next;
        if (hh == 0u) {
            q8_next = intel_sub_group_block_read8(wp + 8u * 16u);
        }
        uint4 ss4 = (hh == 0u) ? ss8.lo : ss8.hi;
        __attribute__((opencl_unroll_hint(1)))
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib  = hh * 4u + b4;
            PREFETCH_X32(kx_base + (int)(ib * 32u));
            uint q0  = (b4 < 2u) ? ((b4 == 0u) ? q8.s0 : q8.s2) : ((b4 == 2u) ? q8.s4 : q8.s6);
            uint q1  = (b4 < 2u) ? ((b4 == 0u) ? q8.s1 : q8.s3) : ((b4 == 2u) ? q8.s5 : q8.s7);
            uint aux = (b4 < 2u) ? ((b4 == 0u) ? ss4.s0 : ss4.s1) : ((b4 == 2u) ? ss4.s2 : ss4.s3);
            half db = (half)(d * (0.5f + (float)(aux >> 28)) * 0.5f);
            int4 p0 = pack_h8_signed_h2((uint4)(lut[ q0        & 0xFFu], lut[(q0 >>  8) & 0xFFu]), ggml_ksign( aux        & 127u), db);
            int4 p1 = pack_h8_signed_h2((uint4)(lut[(q0 >> 16) & 0xFFu], lut[(q0 >> 24) & 0xFFu]), ggml_ksign((aux >>  7) & 127u), db);
            int4 p2 = pack_h8_signed_h2((uint4)(lut[ q1        & 0xFFu], lut[(q1 >>  8) & 0xFFu]), ggml_ksign((aux >> 14) & 127u), db);
            int4 p3 = pack_h8_signed_h2((uint4)(lut[(q1 >> 16) & 0xFFu], lut[(q1 >> 24) & 0xFFu]), ggml_ksign((aux >> 21) & 127u), db);
            DPAS_USE32(kx_base + (int)(ib * 32u), (int8)(p0, p1), (int8)(p2, p3));
        }
        q8 = q8_next;
    }
#else
    #define IQ3X_DPAS_SUB(IB, Q0, Q1, AUX) do { \
        PREFETCH_X32(kx_base + (int)((IB) * 32u)); \
        half _db = (half)(d * (0.5f + (float)((AUX) >> 28)) * 0.5f); \
        int4 _p0 = pack_h8_signed_h2((uint4)(lut[ (Q0)        & 0xFFu], lut[((Q0) >>  8) & 0xFFu]), ggml_ksign( (AUX)        & 127u), _db); \
        int4 _p1 = pack_h8_signed_h2((uint4)(lut[((Q0) >> 16) & 0xFFu], lut[((Q0) >> 24) & 0xFFu]), ggml_ksign(((AUX) >>  7) & 127u), _db); \
        int4 _p2 = pack_h8_signed_h2((uint4)(lut[ (Q1)        & 0xFFu], lut[((Q1) >>  8) & 0xFFu]), ggml_ksign(((AUX) >> 14) & 127u), _db); \
        int4 _p3 = pack_h8_signed_h2((uint4)(lut[((Q1) >> 16) & 0xFFu], lut[((Q1) >> 24) & 0xFFu]), ggml_ksign(((AUX) >> 21) & 127u), _db); \
        DPAS_USE32(kx_base + (int)((IB) * 32u), (int8)(_p0, _p1), (int8)(_p2, _p3)); \
    } while (0)
    IQ3X_DPAS_SUB(0u, q8.s0, q8.s1, ss8.s0);
    IQ3X_DPAS_SUB(1u, q8.s2, q8.s3, ss8.s1);
    uint8 q8_1 = intel_sub_group_block_read8(wp + 8u * 16u);
    IQ3X_DPAS_SUB(2u, q8.s4, q8.s5, ss8.s2);
    IQ3X_DPAS_SUB(3u, q8.s6, q8.s7, ss8.s3);
    IQ3X_DPAS_SUB(4u, q8_1.s0, q8_1.s1, ss8.s4);
    IQ3X_DPAS_SUB(5u, q8_1.s2, q8_1.s3, ss8.s5);
    IQ3X_DPAS_SUB(6u, q8_1.s4, q8_1.s5, ss8.s6);
    IQ3X_DPAS_SUB(7u, q8_1.s6, q8_1.s7, ss8.s7);
    #undef IQ3X_DPAS_SUB
#endif

#elif QTYPE == QT_Q2_K
    uint4 scv = intel_sub_group_block_read4(wp);
    uint  dmw = intel_sub_group_block_read(wp + 20u * 16u);
    half2 dm = as_half2(dmw);
    float d = (float)dm.s0, dmin = (float)dm.s1;
    uint scw[4] = { scv.s0, scv.s1, scv.s2, scv.s3 };
#ifdef GGML_M64
    uint8 q_all = intel_sub_group_block_read8(wp + 4u * 16u);
#endif
    __attribute__((opencl_unroll_hint(1)))
    for (uint n = 0u; n < 2u; ++n) {
#ifdef GGML_M64
        uint8 q_next;
        if (n == 0u) {
            q_next = intel_sub_group_block_read8(wp + 12u * 16u);
        }
#else
        uint8 q_all = intel_sub_group_block_read8(wp + (4u + n * 8u) * 16u);
#endif
        uint qw[8] = { q_all.s0, q_all.s1, q_all.s2, q_all.s3, q_all.s4, q_all.s5, q_all.s6, q_all.s7 };
        for (uint j = 0u; j < 4u; ++j) {
            PREFETCH_X32(kx_base + (int)(n * 128u + j * 32u));
            uint shift = j * 2u;
            uint is0 = n * 8u + j * 2u, is1 = is0 + 1u;
            uint sc0 = (scw[is0 >> 2] >> ((is0 & 3u) * 8u)) & 0xFFu;
            uint sc1 = (scw[is1 >> 2] >> ((is1 & 3u) * 8u)) & 0xFFu;
            half dl0 = (half)(d * (float)(sc0 & 0xFu)), ml0 = (half)(dmin * (float)(sc0 >> 4));
            half dl1 = (half)(d * (float)(sc1 & 0xFu)), ml1 = (half)(dmin * (float)(sc1 >> 4));
            half2 d0_2 = (half2)(dl0, dl0), m0_2 = (half2)(ml0, ml0);
            half2 d1_2 = (half2)(dl1, dl1), m1_2 = (half2)(ml1, ml1);
            const half2 c1024 = (half2)(1024.0h, 1024.0h);
            int b0a[8], b1a[8];
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint q0 = (qw[w] >> shift) & 0x03030303u;
                uint q1 = (qw[w + 4u] >> shift) & 0x03030303u;
                b0a[w*2+0] = as_int(fma(as_half2(0x64006400u | (q0 & 3u) | ((q0 & 0x300u) << 8)) - c1024, d0_2, -m0_2));
                b0a[w*2+1] = as_int(fma(as_half2(0x64006400u | ((q0 >> 16) & 3u) | ((q0 >> 8) & 0x00030000u)) - c1024, d0_2, -m0_2));
                b1a[w*2+0] = as_int(fma(as_half2(0x64006400u | (q1 & 3u) | ((q1 & 0x300u) << 8)) - c1024, d1_2, -m1_2));
                b1a[w*2+1] = as_int(fma(as_half2(0x64006400u | ((q1 >> 16) & 3u) | ((q1 >> 8) & 0x00030000u)) - c1024, d1_2, -m1_2));
            }
            DPAS_USE32(kx_base + (int)(n * 128u + j * 32u),
                (int8)(b0a[0], b0a[1], b0a[2], b0a[3], b0a[4], b0a[5], b0a[6], b0a[7]),
                (int8)(b1a[0], b1a[1], b1a[2], b1a[3], b1a[4], b1a[5], b1a[6], b1a[7]));
        }
#ifdef GGML_M64
        q_all = q_next;
#endif
    }

#elif QTYPE == QT_IQ2_S
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 20u * 16u)));
    uint4 qhs = intel_sub_group_block_read4(wp + 16u * 16u);
#ifdef GGML_M64
    uint8 q8  = intel_sub_group_block_read8(wp);
    uint8 sg8 = intel_sub_group_block_read8(wp + 8u * 16u);
#else
    uint4 q4  = intel_sub_group_block_read4(wp);
    uint4 sg4 = intel_sub_group_block_read4(wp + 8u * 16u);
#endif
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
#ifdef GGML_M64
        uint4 q4  = (hh == 0u) ? q8.lo  : q8.hi;
        uint4 sg4 = (hh == 0u) ? sg8.lo : sg8.hi;
#else
        uint4 q4_next, sg4_next;
        if (hh == 0u) {
            q4_next  = intel_sub_group_block_read4(wp + 4u * 16u);
            sg4_next = intel_sub_group_block_read4(wp + 12u * 16u);
        }
#endif
        uint qa[4] = { q4.s0, q4.s1, q4.s2, q4.s3 };
        uint sa[4] = { sg4.s0, sg4.s1, sg4.s2, sg4.s3 };
        uint qh_w = (hh == 0u) ? qhs.s0 : qhs.s1;
        uint sc_w = (hh == 0u) ? qhs.s2 : qhs.s3;
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            uint qsw = qa[b4];
            uint sgw = sa[b4];
            uint qhb = (qh_w >> (b4 * 8u)) & 0xFFu;
            uint scb = (sc_w >> (b4 * 8u)) & 0xFFu;
            half db0 = (half)(d * (0.5f + (float)(scb & 0xFu)) * 0.25f);
            half db1 = (half)(d * (0.5f + (float)(scb >> 4))   * 0.25f);
            uint i0 = ( qsw        & 0xFFu) | ((qhb << 8) & 0x300u);
            uint i1 = ((qsw >>  8) & 0xFFu) | ((qhb << 6) & 0x300u);
            uint i2 = ((qsw >> 16) & 0xFFu) | ((qhb << 4) & 0x300u);
            uint i3 = ((qsw >> 24) & 0xFFu) | ((qhb << 2) & 0x300u);
            int4 p0 = pack_h8_signed_h2(lut[i0],  sgw        & 0xFFu, db0);
            int4 p1 = pack_h8_signed_h2(lut[i1], (sgw >>  8) & 0xFFu, db0);
            int4 p2 = pack_h8_signed_h2(lut[i2], (sgw >> 16) & 0xFFu, db1);
            int4 p3 = pack_h8_signed_h2(lut[i3], (sgw >> 24) & 0xFFu, db1);
            DPAS_USE32(kx_base + (int)(ib * 32u), (int8)(p0, p1), (int8)(p2, p3));
        }
#ifndef GGML_M64
        q4  = q4_next;
        sg4 = sg4_next;
#endif
    }

#elif QTYPE == QT_IQ2_XS
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 18u * 16u)));
    uint2 scv = intel_sub_group_block_read2(wp + 16u * 16u);
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint8 q8 = intel_sub_group_block_read8(wp + (hh * 8u) * 16u);
        uint qa[8] = { q8.s0, q8.s1, q8.s2, q8.s3, q8.s4, q8.s5, q8.s6, q8.s7 };
        uint sc_w = (hh == 0u) ? scv.s0 : scv.s1;
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            PREFETCH_X32(kx_base + (int)(ib * 32u));
            uint scb = (sc_w >> (b4 * 8u)) & 0xFFu;
            half db0 = (half)(d * (0.5f + (float)(scb & 0xFu)) * 0.25f);
            half db1 = (half)(d * (0.5f + (float)(scb >> 4))   * 0.25f);
            uint w0 = qa[b4 * 2u + 0u], w1 = qa[b4 * 2u + 1u];
            uint e0 = w0 & 0xFFFFu, e1 = w0 >> 16, e2 = w1 & 0xFFFFu, e3 = w1 >> 16;
            int4 p0 = pack_h8_signed_h2(lut[e0 & 511u], ggml_ksign(e0 >> 9), db0);
            int4 p1 = pack_h8_signed_h2(lut[e1 & 511u], ggml_ksign(e1 >> 9), db0);
            int4 p2 = pack_h8_signed_h2(lut[e2 & 511u], ggml_ksign(e2 >> 9), db1);
            int4 p3 = pack_h8_signed_h2(lut[e3 & 511u], ggml_ksign(e3 >> 9), db1);
            DPAS_USE32(kx_base + (int)(ib * 32u), (int8)(p0, p1), (int8)(p2, p3));
        }
    }

#elif QTYPE == QT_Q2_0
    uint2 dv = intel_sub_group_block_read2(wp);
    half2 dh0 = as_half2(dv.s0), dh1 = as_half2(dv.s1);
    half ds[4] = { dh0.s0, dh0.s1, dh1.s0, dh1.s1 };
    __attribute__((opencl_unroll_hint(1)))
    for (uint ib = 0u; ib < 4u; ++ib) {
        half dl = ds[ib];
        uint4 qw = intel_sub_group_block_read4(wp + (2u + ib * 4u) * 16u);
        uint w[4] = { qw.s0, qw.s1, qw.s2, qw.s3 };
        half2 dl_2 = (half2)(dl, dl);
        const half2 c1025 = (half2)(1025.0h, 1025.0h);
        for (uint half32 = 0u; half32 < 2u; ++half32) {
            uint qa = w[half32 * 2u + 0u], qb = w[half32 * 2u + 1u];
            int b0a[8], b1a[8];
            #pragma unroll
            for (uint p = 0u; p < 8u; ++p) {
                uint qap = (qa >> (4u * p)) & 0xFu;
                uint qbp = (qb >> (4u * p)) & 0xFu;
                b0a[p] = as_int((as_half2(0x64006400u | (qap & 3u) | ((qap & 0xCu) << 14)) - c1025) * dl_2);
                b1a[p] = as_int((as_half2(0x64006400u | (qbp & 3u) | ((qbp & 0xCu) << 14)) - c1025) * dl_2);
            }
            DPAS_PAIR32(kx_base + (int)(ib * 64u + half32 * 32u),
                (int8)(b0a[0], b0a[1], b0a[2], b0a[3], b0a[4], b0a[5], b0a[6], b0a[7]),
                (int8)(b1a[0], b1a[1], b1a[2], b1a[3], b1a[4], b1a[5], b1a[6], b1a[7]));
        }
    }

#elif QTYPE == QT_IQ2_XXS
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 16u * 16u)));
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint8 q8 = intel_sub_group_block_read8(wp + (hh * 8u) * 16u);
        uint qa[8] = { q8.s0, q8.s1, q8.s2, q8.s3, q8.s4, q8.s5, q8.s6, q8.s7 };
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            PREFETCH_X32(kx_base + (int)(ib * 32u));
            uint a0 = qa[b4 * 2u + 0u], a1 = qa[b4 * 2u + 1u];
            half db = (half)(d * (0.5f + (float)(a1 >> 28)) * 0.25f);
            int4 p0 = pack_h8_signed_h2(lut[ a0        & 0xFFu], ggml_ksign( a1        & 127u), db);
            int4 p1 = pack_h8_signed_h2(lut[(a0 >>  8) & 0xFFu], ggml_ksign((a1 >>  7) & 127u), db);
            int4 p2 = pack_h8_signed_h2(lut[(a0 >> 16) & 0xFFu], ggml_ksign((a1 >> 14) & 127u), db);
            int4 p3 = pack_h8_signed_h2(lut[(a0 >> 24) & 0xFFu], ggml_ksign((a1 >> 21) & 127u), db);
            DPAS_USE32(kx_base + (int)(ib * 32u), (int8)(p0, p1), (int8)(p2, p3));
        }
    }

#elif QTYPE == QT_IQ1_M
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    uint2 scv = intel_sub_group_block_read2(wp + 12u * 16u);
    uint sc[4] = { scv.s0 & 0xFFFFu, scv.s0 >> 16, scv.s1 & 0xFFFFu, scv.s1 >> 16 };
    ushort d_u16 = (ushort)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    float d = (float)as_half(d_u16);
    uint4 qhv = intel_sub_group_block_read4(wp + 8u * 16u);
    uint qha[4] = { qhv.s0, qhv.s1, qhv.s2, qhv.s3 };
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint4 q4 = intel_sub_group_block_read4(wp + (hh * 4u) * 16u);
        uint qa[4] = { q4.s0, q4.s1, q4.s2, q4.s3 };
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            uint qsw = qa[b4];
            uint qhp = (qha[ib >> 1] >> ((ib & 1u) * 16u)) & 0xFFFFu;
            uint qh0 = qhp & 0xFFu, qh1 = qhp >> 8;
            uint scu = sc[ib >> 1];
            half dl0 = (half)(d * (float)(2u * ((scu >> (6u * (ib & 1u) + 0u)) & 7u) + 1u));
            half dl1 = (half)(d * (float)(2u * ((scu >> (6u * (ib & 1u) + 3u)) & 7u) + 1u));
            uint idxs[4] = {
                ( qsw        & 0xFFu) | ((qh0 << 8) & 0x700u),
                ((qsw >>  8) & 0xFFu) | ((qh0 << 4) & 0x700u),
                ((qsw >> 16) & 0xFFu) | ((qh1 << 8) & 0x700u),
                ((qsw >> 24) & 0xFFu) | ((qh1 << 4) & 0x700u),
            };
            half deltas[4] = {
                (qh0 & 0x08u) ? (half)(-1.125f) : (half)(-0.875f),
                (qh0 & 0x80u) ? (half)(-1.125f) : (half)(-0.875f),
                (qh1 & 0x08u) ? (half)(-1.125f) : (half)(-0.875f),
                (qh1 & 0x80u) ? (half)(-1.125f) : (half)(-0.875f),
            };
            int4 ps[4];
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                uint4 w = lut[idxs[l]];
                half2 dl2 = (half2)(deltas[l], deltas[l]);
                half sc_l = (l < 2u) ? dl0 : dl1;
                half2 sc2 = (half2)(sc_l, sc_l);
                ps[l] = (int4)(
                    as_int((as_half2(w.s0) + dl2) * sc2),
                    as_int((as_half2(w.s1) + dl2) * sc2),
                    as_int((as_half2(w.s2) + dl2) * sc2),
                    as_int((as_half2(w.s3) + dl2) * sc2)
                );
            }
            DPAS_PAIR32(kx_base + (int)(ib * 32u), (int8)(ps[0], ps[1]), (int8)(ps[2], ps[3]));
        }
    }

#elif QTYPE == QT_IQ1_S
    __global const uint4 *lut = (__global const uint4 *)(tables_u32 + TABLE_FP16_U32_OFF);
    float d = (float)as_half(intel_sub_group_block_read_us((__global const ushort *)(wp + 12u * 16u)));
    uint4 qhv = intel_sub_group_block_read4(wp + 8u * 16u);
    uint qha[4] = { qhv.s0, qhv.s1, qhv.s2, qhv.s3 };
    __attribute__((opencl_unroll_hint(1)))
    for (uint hh = 0u; hh < 2u; ++hh) {
        uint4 q4 = intel_sub_group_block_read4(wp + (hh * 4u) * 16u);
        uint qa[4] = { q4.s0, q4.s1, q4.s2, q4.s3 };
        #pragma unroll
        for (uint b4 = 0u; b4 < 4u; ++b4) {
            uint ib = hh * 4u + b4;
            uint qsw = qa[b4];
            uint qhu = (qha[ib >> 1] >> ((ib & 1u) * 16u)) & 0xFFFFu;
            half sc_l = (half)(d * (float)(2u * ((qhu >> 12) & 7u) + 1u));
            half dl = (qhu & 0x8000u) ? (half)(-1.125f) : (half)(-0.875f);
            half2 dl2 = (half2)(dl, dl);
            half2 sc2 = (half2)(sc_l, sc_l);
            int4 ps[4];
            #pragma unroll
            for (uint l = 0u; l < 4u; ++l) {
                uint idx = ((qsw >> (8u * l)) & 0xFFu) | (((qhu >> (3u * l)) & 7u) << 8);
                uint4 w = lut[idx];
                ps[l] = (int4)(
                    as_int((as_half2(w.s0) + dl2) * sc2),
                    as_int((as_half2(w.s1) + dl2) * sc2),
                    as_int((as_half2(w.s2) + dl2) * sc2),
                    as_int((as_half2(w.s3) + dl2) * sc2)
                );
            }
            DPAS_PAIR32(kx_base + (int)(ib * 32u), (int8)(ps[0], ps[1]), (int8)(ps[2], ps[3]));
        }
    }
#endif

    *c0_io = c0;
    *c1_io = c1;
#ifdef GGML_M64
    *c2_io = c2;
    *c3_io = c3;
    *c4_io = c4;
    *c5_io = c5;
    *c6_io = c6;
    *c7_io = c7;
#endif
}
#undef DPAS_PAIR32
#undef PREFETCH_X32
#undef DPAS_USE32

#endif
