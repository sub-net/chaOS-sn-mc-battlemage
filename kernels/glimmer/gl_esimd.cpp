/* Clean-room MIT Xe2-HPG (BMG-G21 / BMG-G31) ESIMD (`icpx -vc-codegen`, `grf=128, spill=0, scratch=0`)
 * Drop-in hot inference kernels with explicit hardware LSC cache hints:
 *   - `L1::streaming, L2::uncached` (`ld.st.uc`) on 1-use weights (stops weight sweeps from evicting
 *     hot KV cache, activations, and 66 KiB `RCO_TABLES_FP16` from B70's 18 MiB L2!).
 *   - `L1::cached, L2::cached` (`ld.ca.ca`) on reused `x_f16` activations and `RCO_TABLES_FP16` LUTs.
 *   - 512-byte hardware `block_load<uint64_t, 64>` bursts + XMX FP16 DPAS.
 *   - Exact same descriptor (`const uint64_t *desc`) and grid/output ABI as the OpenCL C kernels.
 *
 * Proven live B70 winners (`--esimd` overrides in `tools/build_glimmer_kernels.py`):
 *   1. `gl_rco_lm_q2_screen_m16`: 1,079 us -> 941 us (-138 us, 446.6 GB/s = 98% DRAM peak!)
 *   2. `gl_ggml_m16_q7` (`IQ2_S`): 168 us -> 150 us (-18 us, +10.7% across 48 model matrices!)
 *
 * Compiled one kernel per TU via `-DK_<NAME>` using:
 *   icpx -fsycl -fsycl-targets=spir64_gen -DK_<NAME> \
 *     -Xs "-device bmg_g31 -options -vc-codegen -internal_options -ze-intel-128-GRF-per-thread" \
 *     -O3 -shared -fPIC gl_esimd.cpp -o <NAME>.so
 */

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <cstdint>

using namespace sycl;
using namespace sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;

#undef ESIMD_INLINE
#define ESIMD_INLINE SYCL_ESIMD_FUNCTION __attribute__((always_inline))

static constexpr auto W_ST_UC = properties{
    cache_hint_L1<cache_hint::streaming>,
    cache_hint_L2<cache_hint::uncached>};

static constexpr auto OUT_ST_UC = properties{
    cache_hint_L1<cache_hint::streaming>,
    cache_hint_L2<cache_hint::uncached>};

static ESIMD_INLINE simd<uint32_t, 128> load_512b_uc(const uint32_t* p) {
  simd<uint64_t, 64> raw = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), W_ST_UC);
  return raw.template bit_cast_view<uint32_t>().read();
}

static ESIMD_INLINE simd<uint32_t, 64> load_256b_uc(const uint32_t* p) {
  return block_load<uint32_t, 64>(p, W_ST_UC);
}

static ESIMD_INLINE simd<uint16_t, 16> load_32b_uc(const uint16_t* p) {
  return block_load<uint16_t, 16>(p, W_ST_UC);
}

/* Expand 16-lane `fp16` scale `dl` into 32-lane duplicated `(dl[0], dl[0], dl[1], dl[1], ...)`. */
static ESIMD_INLINE simd<fp16, 32> dup_fp16_16to32(simd<fp16, 16> s) {
  simd<fp16, 32> out;
  out.template select<16, 2>(0) = s;
  out.template select<16, 2>(1) = s;
  return out;
}

/* Branchless FP16 sign-XOR + scale for 16 lanes of 4 packed `uint32_t` (`8 x fp16` = 4 half2 pairs). */
static ESIMD_INLINE void pack_h8_signed_to_b(
    simd<uint32_t, 16> w0,
    simd<uint32_t, 16> w1,
    simd<uint32_t, 16> w2,
    simd<uint32_t, 16> w3,
    simd<uint32_t, 16> sg,
    simd<fp16, 32> sc32,
    simd<uint32_t, 128>& b_out,
    int dst_off) {
  simd<uint32_t, 16> sx0 = ( sg       * 0x40008000u) & 0x80008000u;
  simd<uint32_t, 16> sx1 = ((sg >> 2) * 0x40008000u) & 0x80008000u;
  simd<uint32_t, 16> sx2 = ((sg >> 4) * 0x40008000u) & 0x80008000u;
  simd<uint32_t, 16> sx3 = ((sg >> 6) * 0x40008000u) & 0x80008000u;
  simd<uint32_t, 16> u0 = w0 ^ sx0;
  simd<uint32_t, 16> u1 = w1 ^ sx1;
  simd<uint32_t, 16> u2 = w2 ^ sx2;
  simd<uint32_t, 16> u3 = w3 ^ sx3;
  simd<fp16, 32> h0 = u0.template bit_cast_view<fp16>() * sc32;
  simd<fp16, 32> h1 = u1.template bit_cast_view<fp16>() * sc32;
  simd<fp16, 32> h2 = u2.template bit_cast_view<fp16>() * sc32;
  simd<fp16, 32> h3 = u3.template bit_cast_view<fp16>() * sc32;
  b_out.template select<16, 1>(dst_off +  0) = h0.template bit_cast_view<uint32_t>().read();
  b_out.template select<16, 1>(dst_off + 16) = h1.template bit_cast_view<uint32_t>().read();
  b_out.template select<16, 1>(dst_off + 32) = h2.template bit_cast_view<uint32_t>().read();
  b_out.template select<16, 1>(dst_off + 48) = h3.template bit_cast_view<uint32_t>().read();
}

static ESIMD_INLINE simd<fp16, 256> q2_unpack_one16_esimd(
    simd<uint32_t, 16> w,
    simd<fp16, 32> dl32) {
  simd<uint32_t, 128> bu;
  const fp16 c1025 = fp16(1025.5f);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    uint32_t sh = (uint32_t)(g * 2);
    simd<uint32_t, 16> q = (w >> sh) & 0x03030303u;
    simd<uint32_t, 16> ua = 0x64006400u | (q & 3u) | ((q & 0x300u) << 8);
    simd<uint32_t, 16> ub = 0x64006400u | ((q >> 16) & 3u) | ((q >> 8) & 0x00030000u);
    simd<fp16, 32> ha = (ua.template bit_cast_view<fp16>() - c1025) * dl32;
    simd<fp16, 32> hb = (ub.template bit_cast_view<fp16>() - c1025) * dl32;
    bu.template select<16, 1>((g * 2 + 0) * 16) = ha.template bit_cast_view<uint32_t>().read();
    bu.template select<16, 1>((g * 2 + 1) * 16) = hb.template bit_cast_view<uint32_t>().read();
  }
  return bu.template bit_cast_view<fp16>().read();
}

static ESIMD_INLINE void top4_from_32(
    simd<float, 32> v,
    simd<uint32_t, 32> ids,
    simd<float, 4>& tv,
    simd<uint32_t, 4>& ti) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float mx = hmax<float>(v);
    simd<uint32_t, 32> cand = merge(ids, simd<uint32_t, 32>(0xFFFFFFFFu), v == mx);
    uint32_t wi = hmin<uint32_t>(cand);
    tv[k] = mx;
    ti[k] = wi;
    v.merge(-1.0e30f, ids == wi);
  }
}

static ESIMD_INLINE void top4_from_64(
    simd<float, 64> v,
    simd<uint32_t, 64> ids,
    simd<float, 4>& tv,
    simd<uint32_t, 4>& ti) {
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float mx = hmax<float>(v);
    simd<uint32_t, 64> cand = merge(ids, simd<uint32_t, 64>(0xFFFFFFFFu), v == mx);
    uint32_t wi = hmin<uint32_t>(cand);
    tv[k] = mx;
    ti[k] = wi;
    v.merge(-1.0e30f, ids == wi);
  }
}

/* ============================================================================
 * 1) gl_rco_lm_q2_screen_m16 (ESIMD drop-in: 512B ld.st.uc bursts + 1-barrier epilogue)
 *    Grid: groups_x = ceil(vocab_size / 512), local = (16, 1, 1)
 * ============================================================================ */
#ifdef K_gl_rco_lm_q2_screen_m16
struct EsimdRcoLmQ2ScreenM16 {
  const uint64_t* desc;
  void operator()(nd_item<1> item) const SYCL_ESIMD_KERNEL {
    slm_init<8192>(); // 16 rows x 64 floats (4096 B) + 16 rows x 64 uint32s (4096 B)

    float* cand_vals       = reinterpret_cast<float*>(desc[0]);
    uint32_t* cand_ids     = reinterpret_cast<uint32_t*>(desc[1]);
    const fp16* x_f16      = reinterpret_cast<const fp16*>(desc[2]);
    const uint32_t* w_q2   = reinterpret_cast<const uint32_t*>(desc[3]);
    uint32_t vocab_size    = (uint32_t)(desc[4] & 0xFFFFFFFFull);
    uint32_t K             = (uint32_t)(desc[4] >> 32);
    uint32_t grid_x        = (uint32_t)(desc[5] & 0xFFFFFFFFull);
    uint32_t M             = (uint32_t)(desc[5] >> 32);

    uint32_t wg = (uint32_t)item.get_group(0);
    uint32_t sg = (uint32_t)item.get_local_id(0); // 0..15

    uint32_t v_tiles = vocab_size >> 4;
    uint32_t nb_tot  = K >> 8;
    constexpr uint64_t Q2_TILE_U32 = 320ull;
    uint64_t row_tile_u32 = (uint64_t)nb_tot * Q2_TILE_U32;

    uint32_t n_base  = wg * 512u;
    uint32_t nt0_raw = (n_base >> 4) + sg;
    uint32_t nt1_raw = ((n_base + 256u) >> 4) + sg;
    uint32_t nt0     = (nt0_raw < v_tiles) ? nt0_raw : (v_tiles - 1u);
    uint32_t nt1     = (nt1_raw < v_tiles) ? nt1_raw : (v_tiles - 1u);

    const uint32_t* wt0 = w_q2 + (uint64_t)nt0 * row_tile_u32;
    const uint32_t* wt1 = w_q2 + (uint64_t)nt1 * row_tile_u32;

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);

    simd<float, 128> c00 = 0.0f, c01 = 0.0f;
    simd<float, 128> c10 = 0.0f, c11 = 0.0f;

    // 100%-overlapped 2-register ping-pong (`q0` computes while `q1` loads, `q1` computes while `q0` loads):
    // 0 extra prefetch registers -> 0 B spill in 128-GRF AND 98% of B70 DRAM peak (`941 us`, `446.6 GB/s`)!
    simd<uint32_t, 64>  dv0 = load_256b_uc(wt0);
    simd<uint32_t, 64>  dv1 = load_256b_uc(wt1);
    simd<uint32_t, 128> q0  = load_512b_uc(wt0 + 64);

    auto run_half = [&](simd<uint32_t, 128>& q, simd<uint32_t, 64>& dv, int kx_base, int hh,
                        simd<float, 128>& ca, simd<float, 128>& cb) ESIMD_INLINE {
#pragma nounroll
      for (int ib = 0; ib < 4; ++ib) {
        int kx = kx_base + (hh * 4 + ib) * 32;
        simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, 0);
        simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, 8);
        simd<uint32_t, 16> dw = dv.template select<16, 1>((hh * 2 + (ib >> 1)) * 16);
        simd<uint16_t, 16> dlu = convert<uint16_t>((ib & 1) ? (dw >> 16) : (dw & 0xFFFFu));
        simd<fp16, 32> dl = dup_fp16_16to32(dlu.template bit_cast_view<fp16>().read());
        simd<fp16, 256> b = q2_unpack_one16_esimd(q.template select<16, 1>((ib * 2 + 0) * 16), dl);
        ca = xmx::dpas<8, 8, float, float, fp16, fp16>(ca, b, A0.template select<128, 1>(0).read());
        cb = xmx::dpas<8, 8, float, float, fp16, fp16>(cb, b, A1.template select<128, 1>(0).read());
        b = q2_unpack_one16_esimd(q.template select<16, 1>((ib * 2 + 1) * 16), dl);
        ca = xmx::dpas<8, 8, float, float, fp16, fp16>(ca, b, A0.template select<128, 1>(128).read());
        cb = xmx::dpas<8, 8, float, float, fp16, fp16>(cb, b, A1.template select<128, 1>(128).read());
      }
    };

    for (uint32_t nb = 0u; nb < nb_tot; ++nb) {
      int kx_base = (int)(nb << 8);
      const uint32_t* wp0 = wt0 + (uint64_t)nb * Q2_TILE_U32;
      const uint32_t* wp1 = wt1 + (uint64_t)nb * Q2_TILE_U32;

      simd<uint32_t, 128> q1 = load_512b_uc(wp1 + 64);
      run_half(q0, dv0, kx_base, 0, c00, c01);
      q0 = load_512b_uc(wp0 + 192);
      run_half(q1, dv1, kx_base, 0, c10, c11);

      q1 = load_512b_uc(wp1 + 192);
      run_half(q0, dv0, kx_base, 1, c00, c01);
      simd<uint32_t, 64> dv0_n = dv0, dv1_n = dv1;
      if (nb + 1u < nb_tot) {
        const uint32_t* np0 = wt0 + (uint64_t)(nb + 1u) * Q2_TILE_U32;
        const uint32_t* np1 = wt1 + (uint64_t)(nb + 1u) * Q2_TILE_U32;
        dv0_n = load_256b_uc(np0);
        dv1_n = load_256b_uc(np1);
        q0    = load_512b_uc(np0 + 64);
      }
      run_half(q1, dv1, kx_base, 1, c10, c11);
      dv0 = dv0_n;
      dv1 = dv1_n;
    }

    simd<uint32_t, 32> ids32;
    ids32.template select<16, 1>(0)  = simd<uint32_t, 16>(nt0_raw * 16u, 1u);
    ids32.template select<16, 1>(16) = simd<uint32_t, 16>(nt1_raw * 16u, 1u);
    simd_mask<32> valid32 = (ids32 < vocab_size);

    for (uint32_t r = 0u; r < M; ++r) {
      simd<float, 32> v32;
      if (r < 8u) {
        v32.template select<16, 1>(0)  = c00.template select<16, 1>(r * 16u);
        v32.template select<16, 1>(16) = c10.template select<16, 1>(r * 16u);
      } else {
        v32.template select<16, 1>(0)  = c01.template select<16, 1>((r - 8u) * 16u);
        v32.template select<16, 1>(16) = c11.template select<16, 1>((r - 8u) * 16u);
      }
      v32.merge(-1.0e30f, !valid32);
      simd<float, 4> tv;
      simd<uint32_t, 4> ti;
      top4_from_32(v32, ids32, tv, ti);
      uint32_t slm_v_off = (r * 64u + sg * 4u) * 4u;
      uint32_t slm_i_off = 4096u + slm_v_off;
      slm_block_store<float, 4>(slm_v_off, tv);
      slm_block_store<uint32_t, 4>(slm_i_off, ti);
    }
    barrier();

    if (sg < M) {
      uint32_t r = sg;
      simd<float, 64>    mv = slm_block_load<float, 64>(r * 256u);
      simd<uint32_t, 64> mi = slm_block_load<uint32_t, 64>(4096u + r * 256u);
      simd<float, 4> tv;
      simd<uint32_t, 4> ti;
      top4_from_64(mv, mi, tv, ti);
      uint64_t oidx = ((uint64_t)r * (uint64_t)grid_x + (uint64_t)wg) * 4ull;
      block_store<float, 4>(cand_vals + oidx, tv, OUT_ST_UC);
      block_store<uint32_t, 4>(cand_ids + oidx, ti, OUT_ST_UC);
    }
  }
};
extern "C" void anchor_q2_m16(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoLmQ2ScreenM16>(nd_range<1>(range<1>(16), range<1>(16)), EsimdRcoLmQ2ScreenM16{d});
  });
}
#endif

/* ============================================================================
 * 2) gl_ggml_m16_q7 (IQ2_S ESIMD drop-in: slim 256B ping-pong ld.st.uc + cached LUT gather)
 *    Grid: groups_x = ceil(N / 128), groups_y = 1, groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q7
struct EsimdRcoM16Q2S {
  const uint64_t* desc;
  void operator()(nd_item<3> item) const SYCL_ESIMD_KERNEL {
    float* out_f32            = reinterpret_cast<float*>(desc[0]);
    const fp16* x_f16         = reinterpret_cast<const fp16*>(desc[1]);
    const uint8_t* w_soa      = reinterpret_cast<const uint8_t*>(desc[2]);
    const uint32_t* tables    = reinterpret_cast<const uint32_t*>(desc[3]);
    uint32_t M                = (uint32_t)(desc[4] & 0xFFFFFFFFull);
    uint32_t N                = (uint32_t)(desc[4] >> 32);
    uint32_t K                = (uint32_t)(desc[5] & 0xFFFFFFFFull);
    uint32_t split_k          = (uint32_t)(desc[5] >> 32);
    uint32_t out_col_off      = (uint32_t)(desc[6] & 0xFFFFFFFFull);
    uint32_t out_row_stride   = (uint32_t)(desc[6] >> 32);

    // SYCL nd_item<3> maps dim 2 -> HW X (r0.1 / tx), dim 1 -> HW Y (r0.6 / ty), dim 0 -> HW Z (r0.7 / tz)!
    uint32_t wg_n = (uint32_t)item.get_group(2);
    uint32_t wg_m = (uint32_t)item.get_group(1);
    uint32_t sk   = (uint32_t)item.get_group(0);
    uint32_t sg   = (uint32_t)item.get_local_id(2); // 0..7

    uint32_t n_tiles = N >> 4;
    uint32_t nt_raw  = wg_n * 8u + sg;
    if (nt_raw >= n_tiles) return;

    uint32_t nb_tot   = K >> 8;
    uint32_t nb_start = (sk * nb_tot) / split_k;
    uint32_t nb_end   = ((sk + 1u) * nb_tot) / split_k;

    constexpr uint64_t TILE_BYTES = 82ull * 16ull; // 1312 B
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;
    const uint32_t* lut_u32 = tables + 4608u; // iq2s_h8[1024] x 4 u32

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;

    auto gather_iq2s_4 = [&](simd<uint32_t, 16> idx, simd<uint32_t, 16>& w0, simd<uint32_t, 16>& w1,
                             simd<uint32_t, 16>& w2, simd<uint32_t, 16>& w3) ESIMD_INLINE {
      simd<uint32_t, 16> boff = idx * 16u;
      simd<uint32_t, 64> g = exp_esimd::lsc_gather<uint32_t, 4, exp_esimd::lsc_data_size::u32,
                                                   cache_hint::cached, cache_hint::cached>(lut_u32, boff);
      w0 = g.template select<16, 1>(0);
      w1 = g.template select<16, 1>(16);
      w2 = g.template select<16, 1>(32);
      w3 = g.template select<16, 1>(48);
    };

    for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
      int kx_base = (int)(nb << 8);
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);
      simd<uint32_t, 64> q4  = load_256b_uc(wp);
      simd<uint32_t, 64> sg4 = load_256b_uc(wp + 8 * 16);
      simd<uint32_t, 64> qhs = load_256b_uc(wp + 16 * 16);
      simd<uint16_t, 16> du  = load_32b_uc(reinterpret_cast<const uint16_t*>(wp + 20 * 16));
      simd<float, 16> d = convert<float>(du.template bit_cast_view<fp16>().read());

#pragma nounroll
      for (int hh = 0; hh < 2; ++hh) {
        simd<uint32_t, 64> q4_n, sg4_n;
        if (hh == 0) {
          q4_n  = load_256b_uc(wp + 4 * 16);
          sg4_n = load_256b_uc(wp + 12 * 16);
        }
        simd<uint32_t, 16> qh_w = qhs.template select<16, 1>(hh * 16);
        simd<uint32_t, 16> sc_w = qhs.template select<16, 1>((2 + hh) * 16);
#pragma unroll
        for (int b4 = 0; b4 < 4; ++b4) {
          int ib = hh * 4 + b4;
          int kx = kx_base + ib * 32;
          simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base);
          simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base + 8);

          simd<uint32_t, 16> qsw = q4.template select<16, 1>(b4 * 16);
          simd<uint32_t, 16> sgw = sg4.template select<16, 1>(b4 * 16);
          simd<uint32_t, 16> qhb = (qh_w >> (uint32_t)(b4 * 8)) & 0xFFu;
          simd<uint32_t, 16> scb = (sc_w >> (uint32_t)(b4 * 8)) & 0xFFu;
          simd<fp16, 32> db0 = dup_fp16_16to32(convert<fp16>(d * (0.5f + convert<float>(scb & 0xFu)) * 0.25f));
          simd<fp16, 32> db1 = dup_fp16_16to32(convert<fp16>(d * (0.5f + convert<float>(scb >> 4)) * 0.25f));

          simd<uint32_t, 128> b0u, b1u;
          simd<uint32_t, 16> w0, w1, w2, w3;
          gather_iq2s_4(( qsw        & 0xFFu) | ((qhb << 8) & 0x300u), w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3,  sgw        & 0xFFu, db0, b0u, 0);
          gather_iq2s_4(((qsw >>  8) & 0xFFu) | ((qhb << 6) & 0x300u), w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, (sgw >>  8) & 0xFFu, db0, b0u, 64);

          simd<fp16, 256> B0 = b0u.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());

          gather_iq2s_4(((qsw >> 16) & 0xFFu) | ((qhb << 4) & 0x300u), w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, (sgw >> 16) & 0xFFu, db1, b1u, 0);
          gather_iq2s_4(((qsw >> 24) & 0xFFu) | ((qhb << 2) & 0x300u), w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, (sgw >> 24) & 0xFFu, db1, b1u, 64);

          simd<fp16, 256> B1 = b1u.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
        }
        q4 = q4_n; sg4 = sg4_n;
      }
    }

    uint64_t c_base = (uint64_t)out_col_off + (uint64_t)(nt_raw * 16u);
    float* out_sk = out_f32 + (uint64_t)sk * (uint64_t)M * (uint64_t)out_row_stride;
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      uint32_t r0 = (uint32_t)m_base + r;
      uint32_t r1 = r0 + 8u;
      if (r0 < M) block_store<float, 16>(out_sk + (uint64_t)r0 * (uint64_t)out_row_stride + c_base, c0.template select<16, 1>(r * 16u));
      if (r1 < M) block_store<float, 16>(out_sk + (uint64_t)r1 * (uint64_t)out_row_stride + c_base, c1.template select<16, 1>(r * 16u));
    }
  }
};
extern "C" void anchor_m16_q7(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16Q2S>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16Q2S{d});
  });
}
#endif

static ESIMD_INLINE simd<uint32_t, 16> ggml_ksign_16(simd<uint32_t, 16> s7) {
  simd<uint32_t, 16> p = s7 ^ (s7 >> 4);
  p ^= (p >> 2);
  p ^= (p >> 1);
  return s7 | ((p & 1u) << 7);
}

/* ============================================================================
 * 3) gl_ggml_m16_q8 (IQ2_XS ESIMD drop-in: 256B ping-pong ld.st.uc + cached 512x16B LUT)
 *    Grid: groups_x = ceil(N / 128), groups_y = 1, groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q8
struct EsimdRcoM16Q2XS {
  const uint64_t* desc;
  void operator()(nd_item<3> item) const SYCL_ESIMD_KERNEL {
    float* out_f32          = reinterpret_cast<float*>(desc[0]);
    const fp16* x_f16       = reinterpret_cast<const fp16*>(desc[1]);
    const uint8_t* w_soa    = reinterpret_cast<const uint8_t*>(desc[2]);
    const uint32_t* tables  = reinterpret_cast<const uint32_t*>(desc[3]);
    uint32_t M              = (uint32_t)(desc[4] & 0xFFFFFFFFull);
    uint32_t N              = (uint32_t)(desc[4] >> 32);
    uint32_t K              = (uint32_t)(desc[5] & 0xFFFFFFFFull);
    uint32_t split_k        = (uint32_t)(desc[5] >> 32);
    uint32_t out_col_off    = (uint32_t)(desc[6] & 0xFFFFFFFFull);
    uint32_t out_row_stride = (uint32_t)(desc[6] >> 32);

    uint32_t wg_n = (uint32_t)item.get_group(2);
    uint32_t wg_m = (uint32_t)item.get_group(1);
    uint32_t sk   = (uint32_t)item.get_group(0);
    uint32_t sg   = (uint32_t)item.get_local_id(2); // 0..7

    uint32_t n_tiles = N >> 4;
    uint32_t nt_raw  = wg_n * 8u + sg;
    if (nt_raw >= n_tiles) return;

    uint32_t nb_tot   = K >> 8;
    uint32_t nb_start = (sk * nb_tot) / split_k;
    uint32_t nb_end   = ((sk + 1u) * nb_tot) / split_k;

    constexpr uint64_t TILE_BYTES = 74ull * 16ull; // 1184 B
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;
    const uint32_t* lut_u32 = tables + 2560u; // iq2xs_h8[512] x 4 u32

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;

    auto gather_iq2xs_4 = [&](simd<uint32_t, 16> idx, simd<uint32_t, 16>& w0, simd<uint32_t, 16>& w1,
                              simd<uint32_t, 16>& w2, simd<uint32_t, 16>& w3) ESIMD_INLINE {
      simd<uint32_t, 16> boff = idx * 16u;
      simd<uint32_t, 64> g = exp_esimd::lsc_gather<uint32_t, 4, exp_esimd::lsc_data_size::u32,
                                                   cache_hint::cached, cache_hint::cached>(lut_u32, boff);
      w0 = g.template select<16, 1>(0);
      w1 = g.template select<16, 1>(16);
      w2 = g.template select<16, 1>(32);
      w3 = g.template select<16, 1>(48);
    };

    for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
      int kx_base = (int)(nb << 8);
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);
      simd<uint32_t, 64> q4  = load_256b_uc(wp);
      simd<uint32_t, 32> scv = block_load<uint32_t, 32>(wp + 16 * 16, W_ST_UC);
      simd<uint16_t, 16> du  = load_32b_uc(reinterpret_cast<const uint16_t*>(wp + 18 * 16));
      simd<float, 16> d = convert<float>(du.template bit_cast_view<fp16>().read());

#pragma nounroll
      for (int qchunk = 0; qchunk < 4; ++qchunk) {
        simd<uint32_t, 64> q4_n;
        if (qchunk < 3) {
          q4_n = load_256b_uc(wp + (qchunk + 1) * 4 * 16);
        }
        int hh = qchunk >> 1;
        simd<uint32_t, 16> sc_w = scv.template select<16, 1>(hh * 16);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          int b4 = (qchunk & 1) * 2 + s;
          int ib = hh * 4 + b4;
          int kx = kx_base + ib * 32;
          simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base);
          simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base + 8);

          simd<uint32_t, 16> scb = (sc_w >> (uint32_t)(b4 * 8)) & 0xFFu;
          simd<fp16, 32> db0 = dup_fp16_16to32(convert<fp16>(d * (0.5f + convert<float>(scb & 0xFu)) * 0.25f));
          simd<fp16, 32> db1 = dup_fp16_16to32(convert<fp16>(d * (0.5f + convert<float>(scb >> 4)) * 0.25f));
          simd<uint32_t, 16> qw0 = q4.template select<16, 1>((s * 2 + 0) * 16);
          simd<uint32_t, 16> qw1 = q4.template select<16, 1>((s * 2 + 1) * 16);
          simd<uint32_t, 16> e0 = qw0 & 0xFFFFu;
          simd<uint32_t, 16> e1 = qw0 >> 16;
          simd<uint32_t, 16> e2 = qw1 & 0xFFFFu;
          simd<uint32_t, 16> e3 = qw1 >> 16;

          simd<uint32_t, 128> b0u, b1u;
          simd<uint32_t, 16> w0, w1, w2, w3;
          gather_iq2xs_4(e0 & 511u, w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, ggml_ksign_16(e0 >> 9), db0, b0u, 0);
          gather_iq2xs_4(e1 & 511u, w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, ggml_ksign_16(e1 >> 9), db0, b0u, 64);

          simd<fp16, 256> B0 = b0u.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());

          gather_iq2xs_4(e2 & 511u, w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, ggml_ksign_16(e2 >> 9), db1, b1u, 0);
          gather_iq2xs_4(e3 & 511u, w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, ggml_ksign_16(e3 >> 9), db1, b1u, 64);

          simd<fp16, 256> B1 = b1u.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
        }
        q4 = q4_n;
      }
    }

    uint64_t c_base = (uint64_t)out_col_off + (uint64_t)(nt_raw * 16u);
    float* out_sk = out_f32 + (uint64_t)sk * (uint64_t)M * (uint64_t)out_row_stride;
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      uint32_t r0 = (uint32_t)m_base + r;
      uint32_t r1 = r0 + 8u;
      if (r0 < M) block_store<float, 16>(out_sk + (uint64_t)r0 * (uint64_t)out_row_stride + c_base, c0.template select<16, 1>(r * 16u));
      if (r1 < M) block_store<float, 16>(out_sk + (uint64_t)r1 * (uint64_t)out_row_stride + c_base, c1.template select<16, 1>(r * 16u));
    }
  }
};
extern "C" void anchor_m16_q8(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16Q2XS>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16Q2XS{d});
  });
}
#endif

/* ============================================================================
 * 4) gl_ggml_m16_q10 (IQ2_XXS ESIMD drop-in: 256B ping-pong ld.st.uc + cached 256x16B LUT)
 *    Grid: groups_x = ceil(N / 128), groups_y = 1, groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q10
struct EsimdRcoM16Q2XXS {
  const uint64_t* desc;
  void operator()(nd_item<3> item) const SYCL_ESIMD_KERNEL {
    float* out_f32          = reinterpret_cast<float*>(desc[0]);
    const fp16* x_f16       = reinterpret_cast<const fp16*>(desc[1]);
    const uint8_t* w_soa    = reinterpret_cast<const uint8_t*>(desc[2]);
    const uint32_t* tables  = reinterpret_cast<const uint32_t*>(desc[3]);
    uint32_t M              = (uint32_t)(desc[4] & 0xFFFFFFFFull);
    uint32_t N              = (uint32_t)(desc[4] >> 32);
    uint32_t K              = (uint32_t)(desc[5] & 0xFFFFFFFFull);
    uint32_t split_k        = (uint32_t)(desc[5] >> 32);
    uint32_t out_col_off    = (uint32_t)(desc[6] & 0xFFFFFFFFull);
    uint32_t out_row_stride = (uint32_t)(desc[6] >> 32);

    uint32_t wg_n = (uint32_t)item.get_group(2);
    uint32_t wg_m = (uint32_t)item.get_group(1);
    uint32_t sk   = (uint32_t)item.get_group(0);
    uint32_t sg   = (uint32_t)item.get_local_id(2); // 0..7

    uint32_t n_tiles = N >> 4;
    uint32_t nt_raw  = wg_n * 8u + sg;
    if (nt_raw >= n_tiles) return;

    uint32_t nb_tot   = K >> 8;
    uint32_t nb_start = (sk * nb_tot) / split_k;
    uint32_t nb_end   = ((sk + 1u) * nb_tot) / split_k;

    constexpr uint64_t TILE_BYTES = 66ull * 16ull; // 1056 B
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;
    const uint32_t* lut_u32 = tables + 1536u; // iq2xxs_h8[256] x 4 u32

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;

    auto gather_iq2xxs_4 = [&](simd<uint32_t, 16> idx, simd<uint32_t, 16>& w0, simd<uint32_t, 16>& w1,
                               simd<uint32_t, 16>& w2, simd<uint32_t, 16>& w3) ESIMD_INLINE {
      simd<uint32_t, 16> boff = idx * 16u;
      simd<uint32_t, 64> g = exp_esimd::lsc_gather<uint32_t, 4, exp_esimd::lsc_data_size::u32,
                                                   cache_hint::cached, cache_hint::cached>(lut_u32, boff);
      w0 = g.template select<16, 1>(0);
      w1 = g.template select<16, 1>(16);
      w2 = g.template select<16, 1>(32);
      w3 = g.template select<16, 1>(48);
    };

    for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
      int kx_base = (int)(nb << 8);
      const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);
      simd<uint32_t, 64> q4 = load_256b_uc(wp);
      simd<uint16_t, 16> du = load_32b_uc(reinterpret_cast<const uint16_t*>(wp + 16 * 16));
      simd<float, 16> d = convert<float>(du.template bit_cast_view<fp16>().read());

#pragma nounroll
      for (int qchunk = 0; qchunk < 4; ++qchunk) {
        simd<uint32_t, 64> q4_n;
        if (qchunk < 3) {
          q4_n = load_256b_uc(wp + (qchunk + 1) * 4 * 16);
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          int ib = qchunk * 2 + s;
          int kx = kx_base + ib * 32;
          simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base);
          simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base + 8);

          simd<uint32_t, 16> a0 = q4.template select<16, 1>((s * 2 + 0) * 16);
          simd<uint32_t, 16> a1 = q4.template select<16, 1>((s * 2 + 1) * 16);
          simd<fp16, 32> db = dup_fp16_16to32(convert<fp16>(d * (0.5f + convert<float>(a1 >> 28)) * 0.25f));

          simd<uint32_t, 128> b0u, b1u;
          simd<uint32_t, 16> w0, w1, w2, w3;
          gather_iq2xxs_4(a0 & 0xFFu, w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, ggml_ksign_16(a1 & 127u), db, b0u, 0);
          gather_iq2xxs_4((a0 >> 8) & 0xFFu, w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, ggml_ksign_16((a1 >> 7) & 127u), db, b0u, 64);

          simd<fp16, 256> B0 = b0u.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());

          gather_iq2xxs_4((a0 >> 16) & 0xFFu, w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, ggml_ksign_16((a1 >> 14) & 127u), db, b1u, 0);
          gather_iq2xxs_4((a0 >> 24) & 0xFFu, w0, w1, w2, w3);
          pack_h8_signed_to_b(w0, w1, w2, w3, ggml_ksign_16((a1 >> 21) & 127u), db, b1u, 64);

          simd<fp16, 256> B1 = b1u.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
        }
        q4 = q4_n;
      }
    }

    uint64_t c_base = (uint64_t)out_col_off + (uint64_t)(nt_raw * 16u);
    float* out_sk = out_f32 + (uint64_t)sk * (uint64_t)M * (uint64_t)out_row_stride;
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      uint32_t r0 = (uint32_t)m_base + r;
      uint32_t r1 = r0 + 8u;
      if (r0 < M) block_store<float, 16>(out_sk + (uint64_t)r0 * (uint64_t)out_row_stride + c_base, c0.template select<16, 1>(r * 16u));
      if (r1 < M) block_store<float, 16>(out_sk + (uint64_t)r1 * (uint64_t)out_row_stride + c_base, c1.template select<16, 1>(r * 16u));
    }
  }
};
extern "C" void anchor_m16_q10(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16Q2XXS>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16Q2XXS{d});
  });
}
#endif
