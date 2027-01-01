/* Clean-room MITNC-1.1 Xe2-HPG (BMG-G21 / BMG-G31) ESIMD (`icpx -vc-codegen`, `grf=128, spill=0, scratch=0`)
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

static constexpr auto X_CA_CA = properties{
    cache_hint_L1<cache_hint::cached>,
    cache_hint_L2<cache_hint::cached>};

static constexpr auto OUT_ST_UC = properties{
    cache_hint_L1<cache_hint::streaming>,
    cache_hint_L2<cache_hint::uncached>};

static ESIMD_INLINE simd<uint32_t, 128> load_512b_uc(const uint32_t* p) {
  simd<uint64_t, 64> raw = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), W_ST_UC);
  return raw.template bit_cast_view<uint32_t>().read();
}

static ESIMD_INLINE simd<fp16, 256> load_512b_fp16_ca(const fp16* p) {
  simd<uint64_t, 64> raw = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), X_CA_CA);
  return raw.template bit_cast_view<fp16>().read();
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

static ESIMD_INLINE simd<fp16, 256> q2_unpack_unscaled_esimd(simd<uint32_t, 16> w) {
  simd<uint32_t, 128> bu;
  const fp16 c1025 = fp16(1025.5f);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    uint32_t sh = (uint32_t)(g * 2);
    simd<uint32_t, 16> q = (w >> sh) & 0x03030303u;
    simd<uint32_t, 16> ua = 0x64006400u | (q & 3u) | ((q & 0x300u) << 8);
    simd<uint32_t, 16> ub = 0x64006400u | ((q >> 16) & 3u) | ((q >> 8) & 0x00030000u);
    simd<fp16, 32> ha = ua.template bit_cast_view<fp16>() - c1025;
    simd<fp16, 32> hb = ub.template bit_cast_view<fp16>() - c1025;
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

    auto gather_iq2s_4 = [&](simd<uint32_t, 16> idx) ESIMD_INLINE {
      simd<uint32_t, 16> boff = idx * 16u;
      return exp_esimd::lsc_gather<uint32_t, 4, exp_esimd::lsc_data_size::u32,
                                   cache_hint::cached, cache_hint::cached>(lut_u32, boff);
    };

    if (nb_start < nb_end) {
      const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb_start * TILE_BYTES);
      simd<uint32_t, 64> q4  = load_256b_uc(wp0);
      simd<uint32_t, 64> sg4 = load_256b_uc(wp0 + 8 * 16);
      simd<uint32_t, 64> qhs = load_256b_uc(wp0 + 16 * 16);
      simd<uint16_t, 16> du  = load_32b_uc(reinterpret_cast<const uint16_t*>(wp0 + 20 * 16));

      for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
        int kx_base = (int)(nb << 8);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);
        simd<float, 16> d   = convert<float>(du.template bit_cast_view<fp16>().read());
        simd<float, 16> d_q = d * 0.25f;
        simd<float, 16> d_h = d * 0.125f;

        simd<uint32_t, 64> qhs_n = qhs;
        simd<uint16_t, 16> du_n  = du;
#pragma nounroll
        for (int hh = 0; hh < 2; ++hh) {
          simd<uint32_t, 64> q4_n, sg4_n;
          if (hh == 0) {
            q4_n  = load_256b_uc(wp + 4 * 16);
            sg4_n = load_256b_uc(wp + 12 * 16);
          } else if (nb + 1u < nb_end) {
            const uint32_t* np = reinterpret_cast<const uint32_t*>(wt + (uint64_t)(nb + 1u) * TILE_BYTES);
            q4_n  = load_256b_uc(np);
            sg4_n = load_256b_uc(np + 8 * 16);
            qhs_n = load_256b_uc(np + 16 * 16);
            du_n  = load_32b_uc(reinterpret_cast<const uint16_t*>(np + 20 * 16));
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
            simd<fp16, 32> db0 = dup_fp16_16to32(convert<fp16>(d_q * convert<float>(scb & 0xFu) + d_h));
            simd<fp16, 32> db1 = dup_fp16_16to32(convert<fp16>(d_q * convert<float>(scb >> 4) + d_h));

            simd<uint32_t, 64> g0 = gather_iq2s_4(( qsw        & 0xFFu) | ((qhb << 8) & 0x300u));
            simd<uint32_t, 64> g1 = gather_iq2s_4(((qsw >>  8) & 0xFFu) | ((qhb << 6) & 0x300u));
            simd<uint32_t, 128> bu;
            pack_h8_signed_to_b(g0.template select<16, 1>(0), g0.template select<16, 1>(16),
                                g0.template select<16, 1>(32), g0.template select<16, 1>(48),
                                sgw & 0xFFu, db0, bu, 0);
            pack_h8_signed_to_b(g1.template select<16, 1>(0), g1.template select<16, 1>(16),
                                g1.template select<16, 1>(32), g1.template select<16, 1>(48),
                                (sgw >> 8) & 0xFFu, db0, bu, 64);

            simd<fp16, 256> B0 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());

            simd<uint32_t, 64> g2 = gather_iq2s_4(((qsw >> 16) & 0xFFu) | ((qhb << 4) & 0x300u));
            simd<uint32_t, 64> g3 = gather_iq2s_4(((qsw >> 24) & 0xFFu) | ((qhb << 2) & 0x300u));
            pack_h8_signed_to_b(g2.template select<16, 1>(0), g2.template select<16, 1>(16),
                                g2.template select<16, 1>(32), g2.template select<16, 1>(48),
                                (sgw >> 16) & 0xFFu, db1, bu, 0);
            pack_h8_signed_to_b(g3.template select<16, 1>(0), g3.template select<16, 1>(16),
                                g3.template select<16, 1>(32), g3.template select<16, 1>(48),
                                (sgw >> 24) & 0xFFu, db1, bu, 64);

            simd<fp16, 256> B1 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
          }
          q4 = q4_n; sg4 = sg4_n;
        }
        qhs = qhs_n; du = du_n;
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

/* (gl_ggml_m16_q0 Q8_0 dropped: regressed concurrent OpenCL Q/Gate in rco_m16_qkvg by +27 us) */

/* ============================================================================
 * 6) gl_ggml_m16_q9 (Q2_0 ESIMD drop-in: 64B-aligned 512B ld.st.uc + zero-LUT FP16-magic)
 *    Covers 28 matrices (0.40 GB = 4.4% of CHGL3RCO target weights).
 *    Grid: groups_x = ceil(N / 128), groups_y = 1, groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q9
struct EsimdRcoM16Q2_0 {
  const uint64_t* desc;
  void operator()(nd_item<3> item) const SYCL_ESIMD_KERNEL {
    float* out_f32          = reinterpret_cast<float*>(desc[0]);
    const fp16* x_f16       = reinterpret_cast<const fp16*>(desc[1]);
    const uint8_t* w_soa    = reinterpret_cast<const uint8_t*>(desc[2]);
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

    constexpr uint64_t TILE_BYTES = 72ull * 16ull; // 1152 B (64B aligned)
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;
    const fp16 c1025 = fp16(1025.0f);

    auto unpack_q20 = [&](simd<uint32_t, 16> w, simd<fp16, 32> dl2) ESIMD_INLINE {
      simd<uint32_t, 128> bu;
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        simd<uint32_t, 16> qp = (w >> (uint32_t)(4 * p)) & 0xFu;
        simd<uint32_t, 16> u  = 0x64006400u | (qp & 3u) | ((qp & 0xCu) << 14);
        simd<fp16, 32> h = (u.template bit_cast_view<fp16>() - c1025) * dl2;
        bu.template select<16, 1>(p * 16) = h.template bit_cast_view<uint32_t>().read();
      }
      return bu.template bit_cast_view<fp16>().read();
    };

    if (nb_start < nb_end) {
      const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb_start * TILE_BYTES);
      simd<uint32_t, 32>  dv    = block_load<uint32_t, 32>(wp0, W_ST_UC);
      simd<uint32_t, 128> q_all = load_512b_uc(wp0 + 2 * 16);

      for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
        int kx_base = (int)(nb << 8);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);
        simd<uint32_t, 32> dv_n = dv;

#pragma nounroll
        for (int hh = 0; hh < 2; ++hh) {
          simd<uint32_t, 128> q_next;
          if (hh == 0) {
            q_next = load_512b_uc(wp + 10 * 16);
          } else if (nb + 1u < nb_end) {
            const uint32_t* np = reinterpret_cast<const uint32_t*>(wt + (uint64_t)(nb + 1u) * TILE_BYTES);
            dv_n   = block_load<uint32_t, 32>(np, W_ST_UC);
            q_next = load_512b_uc(np + 2 * 16);
          }
          simd<uint32_t, 16> dw = (hh == 0) ? dv.template select<16, 1>(0) : dv.template select<16, 1>(16);
          simd<uint16_t, 16> dl0u = convert<uint16_t>(dw & 0xFFFFu);
          simd<uint16_t, 16> dl1u = convert<uint16_t>(dw >> 16);
          simd<fp16, 32> dl0 = dup_fp16_16to32(dl0u.template bit_cast_view<fp16>().read());
          simd<fp16, 32> dl1 = dup_fp16_16to32(dl1u.template bit_cast_view<fp16>().read());
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            simd<fp16, 32> dl = (s == 0) ? dl0 : dl1;
#pragma unroll
            for (int half32 = 0; half32 < 2; ++half32) {
              int kx = kx_base + (hh * 2 + s) * 64 + half32 * 32;
              simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base);
              simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base + 8);
              int wbase = s * 4 + half32 * 2;
              simd<fp16, 256> B0 = unpack_q20(q_all.template select<16, 1>((wbase + 0) * 16), dl);
              c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
              c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());
              simd<fp16, 256> B1 = unpack_q20(q_all.template select<16, 1>((wbase + 1) * 16), dl);
              c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
              c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
            }
          }
          q_all = q_next;
        }
        dv = dv_n;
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
extern "C" void anchor_m16_q9(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16Q2_0>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16Q2_0{d});
  });
}
#endif

/* ============================================================================
 * 7) gl_ggml_m16_q6 (Q2_K ESIMD drop-in: 64B-aligned 512B ld.st.uc + zero-LUT FP16-magic)
 *    Covers 23 matrices (0.69 GB = 7.5% of CHGL3RCO target weights; proven -18 us / +13.2%!).
 *    Grid: groups_x = ceil(N / 128), groups_y = 1, groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q6
struct EsimdRcoM16Q2K {
  const uint64_t* desc;
  void operator()(nd_item<3> item) const SYCL_ESIMD_KERNEL {
    float* out_f32          = reinterpret_cast<float*>(desc[0]);
    const fp16* x_f16       = reinterpret_cast<const fp16*>(desc[1]);
    const uint8_t* w_soa    = reinterpret_cast<const uint8_t*>(desc[2]);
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

    constexpr uint64_t TILE_BYTES = 84ull * 16ull; // 1344 B
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;
    const fp16 c1024 = fp16(1024.0f);

    if (nb_start < nb_end) {
      const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb_start * TILE_BYTES);
      simd<uint32_t, 64>  scv   = load_256b_uc(wp0);
      simd<uint32_t, 128> q_all = load_512b_uc(wp0 + 4 * 16);
      simd<uint32_t, 16>  dmw   = block_load<uint32_t, 16>(wp0 + 20 * 16, W_ST_UC);

      for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
        int kx_base = (int)(nb << 8);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);
        simd<uint16_t, 16>  du    = convert<uint16_t>(dmw & 0xFFFFu);
        simd<uint16_t, 16>  dmu   = convert<uint16_t>(dmw >> 16);
        simd<float, 16> d    = convert<float>(du.template bit_cast_view<fp16>().read());
        simd<float, 16> dmin = convert<float>(dmu.template bit_cast_view<fp16>().read());
        simd<uint32_t, 64> scv_n = scv;
        simd<uint32_t, 16> dmw_n = dmw;

#pragma nounroll
        for (int n = 0; n < 2; ++n) {
          simd<uint32_t, 128> q_next;
          if (n == 0) {
            q_next = load_512b_uc(wp + 12 * 16);
          } else if (nb + 1u < nb_end) {
            const uint32_t* np = reinterpret_cast<const uint32_t*>(wt + (uint64_t)(nb + 1u) * TILE_BYTES);
            scv_n  = load_256b_uc(np);
            q_next = load_512b_uc(np + 4 * 16);
            dmw_n  = block_load<uint32_t, 16>(np + 20 * 16, W_ST_UC);
          }
          simd<uint32_t, 16> sc_a = (n == 0) ? scv.template select<16, 1>(0)  : scv.template select<16, 1>(32);
          simd<uint32_t, 16> sc_b = (n == 0) ? scv.template select<16, 1>(16) : scv.template select<16, 1>(48);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int kx = kx_base + n * 128 + j * 32;
            simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base);
            simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base + 8);

            uint32_t shift = (uint32_t)(j * 2);
            simd<uint32_t, 16> sc_p = (j < 2) ? sc_a : sc_b;
            uint32_t bsh = (uint32_t)((j & 1) * 16);
            simd<uint32_t, 16> sc0 = (sc_p >> bsh) & 0xFFu;
            simd<uint32_t, 16> sc1 = (sc_p >> (bsh + 8u)) & 0xFFu;
            simd<fp16, 32> d0_2 = dup_fp16_16to32(convert<fp16>(d * convert<float>(sc0 & 0xFu)));
            simd<fp16, 32> m0_2 = dup_fp16_16to32(convert<fp16>(dmin * convert<float>(sc0 >> 4)));
            simd<fp16, 32> d1_2 = dup_fp16_16to32(convert<fp16>(d * convert<float>(sc1 & 0xFu)));
            simd<fp16, 32> m1_2 = dup_fp16_16to32(convert<fp16>(dmin * convert<float>(sc1 >> 4)));

            simd<uint32_t, 128> bu;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              simd<uint32_t, 16> q0 = (q_all.template select<16, 1>(w * 16) >> shift) & 0x03030303u;
              simd<uint32_t, 16> u0a = 0x64006400u | (q0 & 3u) | ((q0 & 0x300u) << 8);
              simd<uint32_t, 16> u0b = 0x64006400u | ((q0 >> 16) & 3u) | ((q0 >> 8) & 0x00030000u);
              simd<fp16, 32> h0a = (u0a.template bit_cast_view<fp16>() - c1024) * d0_2 - m0_2;
              simd<fp16, 32> h0b = (u0b.template bit_cast_view<fp16>() - c1024) * d0_2 - m0_2;
              bu.template select<16, 1>((w * 2 + 0) * 16) = h0a.template bit_cast_view<uint32_t>().read();
              bu.template select<16, 1>((w * 2 + 1) * 16) = h0b.template bit_cast_view<uint32_t>().read();
            }
            simd<fp16, 256> B0 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              simd<uint32_t, 16> q1 = (q_all.template select<16, 1>((w + 4) * 16) >> shift) & 0x03030303u;
              simd<uint32_t, 16> u1a = 0x64006400u | (q1 & 3u) | ((q1 & 0x300u) << 8);
              simd<uint32_t, 16> u1b = 0x64006400u | ((q1 >> 16) & 3u) | ((q1 >> 8) & 0x00030000u);
              simd<fp16, 32> h1a = (u1a.template bit_cast_view<fp16>() - c1024) * d1_2 - m1_2;
              simd<fp16, 32> h1b = (u1b.template bit_cast_view<fp16>() - c1024) * d1_2 - m1_2;
              bu.template select<16, 1>((w * 2 + 0) * 16) = h1a.template bit_cast_view<uint32_t>().read();
              bu.template select<16, 1>((w * 2 + 1) * 16) = h1b.template bit_cast_view<uint32_t>().read();
            }
            simd<fp16, 256> B1 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
          }
          q_all = q_next;
        }
        scv = scv_n;
        dmw = dmw_n;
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
extern "C" void anchor_m16_q6(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16Q2K>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16Q2K{d});
  });
}
#endif

/* ============================================================================
 * 8) gl_ggml_m16_q1 (Q4_K ESIMD drop-in: 64B-aligned 512B ld.st.uc + cross-nb ping-pong, zero-LUT)
 *    TILE_BYTES = 144 * 16 = 2304 B (64B aligned).
 *    Grid: groups_x = ceil(N / 128), groups_y = ceil(M / 16), groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q1
struct EsimdRcoM16Q4K {
  const uint64_t* desc;
  void operator()(nd_item<3> item) const SYCL_ESIMD_KERNEL {
    float* out_f32          = reinterpret_cast<float*>(desc[0]);
    const fp16* x_f16       = reinterpret_cast<const fp16*>(desc[1]);
    const uint8_t* w_soa    = reinterpret_cast<const uint8_t*>(desc[2]);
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

    constexpr uint64_t TILE_BYTES = 144ull * 16ull; // 2304 B (64B aligned)
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;
    const fp16 c1024 = fp16(1024.0f);

    if (nb_start < nb_end) {
      const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb_start * TILE_BYTES);
      simd<uint32_t, 64>  hdr = load_256b_uc(wp0);
      simd<uint32_t, 128> qw  = load_512b_uc(wp0 + 4 * 16);

      for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
        int kx_base = (int)(nb << 8);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);

        simd<uint32_t, 16> dmw  = hdr.template select<16, 1>(0);
        simd<uint32_t, 16> scw0 = hdr.template select<16, 1>(16);
        simd<uint32_t, 16> scw1 = hdr.template select<16, 1>(32);
        simd<uint32_t, 16> scw2 = hdr.template select<16, 1>(48);
        simd<uint16_t, 16> du   = convert<uint16_t>(dmw & 0xFFFFu);
        simd<uint16_t, 16> dmu  = convert<uint16_t>(dmw >> 16);
        simd<float, 16> d       = convert<float>(du.template bit_cast_view<fp16>().read());
        simd<float, 16> dmin    = convert<float>(dmu.template bit_cast_view<fp16>().read());

#pragma nounroll
        for (int g = 0; g < 4; ++g) {
          uint32_t sh = (uint32_t)((g & 1) * 16);
          simd<uint32_t, 16> sc0, m0, sc1, m1;
          if (g < 2) {
            sc0 = (scw0 >> sh) & 63u;
            m0  = (scw1 >> sh) & 63u;
            sc1 = (scw0 >> (sh + 8u)) & 63u;
            m1  = (scw1 >> (sh + 8u)) & 63u;
          } else {
            sc0 = ((scw2 >> sh) & 0xFu) | (((scw0 >> (sh + 6u)) & 3u) << 4);
            m0  = ((scw2 >> (sh + 4u)) & 0xFu) | (((scw1 >> (sh + 6u)) & 3u) << 4);
            sc1 = ((scw2 >> (sh + 8u)) & 0xFu) | (((scw0 >> (sh + 14u)) & 3u) << 4);
            m1  = ((scw2 >> (sh + 12u)) & 0xFu) | (((scw1 >> (sh + 14u)) & 3u) << 4);
          }
          simd<fp16, 32> d1_2  = dup_fp16_16to32(convert<fp16>(d    * convert<float>(sc0)));
          simd<fp16, 32> mm1_2 = dup_fp16_16to32(convert<fp16>(dmin * convert<float>(m0)));
          simd<fp16, 32> d2_2  = dup_fp16_16to32(convert<fp16>(d    * convert<float>(sc1)));
          simd<fp16, 32> mm2_2 = dup_fp16_16to32(convert<fp16>(dmin * convert<float>(m1)));

          simd<uint32_t, 128> qw_next;
          if (g < 3) {
            qw_next = load_512b_uc(wp + (4 + (g + 1) * 8) * 16);
          } else if (nb + 1u < nb_end) {
            const uint32_t* np = reinterpret_cast<const uint32_t*>(wt + (uint64_t)(nb + 1u) * TILE_BYTES);
            hdr     = load_256b_uc(np);
            qw_next = load_512b_uc(np + 4 * 16);
          }

          int kx0 = kx_base + g * 64;
          simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx0, m_base);
          simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx0, m_base + 8);
          simd<uint32_t, 128> bu;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            simd<uint32_t, 16> ql = qw.template select<16, 1>(k * 16) & 0x0F0F0F0Fu;
            simd<uint32_t, 16> ua = 0x64006400u | (ql & 0xFu) | ((ql & 0xF00u) << 8);
            simd<uint32_t, 16> ub = 0x64006400u | ((ql >> 16) & 0xFu) | ((ql >> 8) & 0x000F0000u);
            simd<fp16, 32> ha = (ua.template bit_cast_view<fp16>() - c1024) * d1_2 - mm1_2;
            simd<fp16, 32> hb = (ub.template bit_cast_view<fp16>() - c1024) * d1_2 - mm1_2;
            bu.template select<16, 1>((k * 2 + 0) * 16) = ha.template bit_cast_view<uint32_t>().read();
            bu.template select<16, 1>((k * 2 + 1) * 16) = hb.template bit_cast_view<uint32_t>().read();
          }
          simd<fp16, 256> B0 = bu.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            simd<uint32_t, 16> ql = qw.template select<16, 1>((k + 4) * 16) & 0x0F0F0F0Fu;
            simd<uint32_t, 16> ua = 0x64006400u | (ql & 0xFu) | ((ql & 0xF00u) << 8);
            simd<uint32_t, 16> ub = 0x64006400u | ((ql >> 16) & 0xFu) | ((ql >> 8) & 0x000F0000u);
            simd<fp16, 32> ha = (ua.template bit_cast_view<fp16>() - c1024) * d1_2 - mm1_2;
            simd<fp16, 32> hb = (ub.template bit_cast_view<fp16>() - c1024) * d1_2 - mm1_2;
            bu.template select<16, 1>((k * 2 + 0) * 16) = ha.template bit_cast_view<uint32_t>().read();
            bu.template select<16, 1>((k * 2 + 1) * 16) = hb.template bit_cast_view<uint32_t>().read();
          }
          simd<fp16, 256> B1 = bu.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());

          int kx1 = kx0 + 32;
          A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx1, m_base);
          A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx1, m_base + 8);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            simd<uint32_t, 16> qh = (qw.template select<16, 1>(k * 16) >> 4) & 0x0F0F0F0Fu;
            simd<uint32_t, 16> ua = 0x64006400u | (qh & 0xFu) | ((qh & 0xF00u) << 8);
            simd<uint32_t, 16> ub = 0x64006400u | ((qh >> 16) & 0xFu) | ((qh >> 8) & 0x000F0000u);
            simd<fp16, 32> ha = (ua.template bit_cast_view<fp16>() - c1024) * d2_2 - mm2_2;
            simd<fp16, 32> hb = (ub.template bit_cast_view<fp16>() - c1024) * d2_2 - mm2_2;
            bu.template select<16, 1>((k * 2 + 0) * 16) = ha.template bit_cast_view<uint32_t>().read();
            bu.template select<16, 1>((k * 2 + 1) * 16) = hb.template bit_cast_view<uint32_t>().read();
          }
          B0 = bu.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            simd<uint32_t, 16> qh = (qw.template select<16, 1>((k + 4) * 16) >> 4) & 0x0F0F0F0Fu;
            simd<uint32_t, 16> ua = 0x64006400u | (qh & 0xFu) | ((qh & 0xF00u) << 8);
            simd<uint32_t, 16> ub = 0x64006400u | ((qh >> 16) & 0xFu) | ((qh >> 8) & 0x000F0000u);
            simd<fp16, 32> ha = (ua.template bit_cast_view<fp16>() - c1024) * d2_2 - mm2_2;
            simd<fp16, 32> hb = (ub.template bit_cast_view<fp16>() - c1024) * d2_2 - mm2_2;
            bu.template select<16, 1>((k * 2 + 0) * 16) = ha.template bit_cast_view<uint32_t>().read();
            bu.template select<16, 1>((k * 2 + 1) * 16) = hb.template bit_cast_view<uint32_t>().read();
          }
          B1 = bu.template bit_cast_view<fp16>().read();
          c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
          c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());

          qw = qw_next;
        }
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
extern "C" void anchor_m16_q1(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16Q4K>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16Q4K{d});
  });
}
#endif

/* ============================================================================
 * 9) gl_ggml_m16_q2 (IQ4_XS ESIMD drop-in: 64B-aligned 512B ld.st.uc + 256-entry half2 SLM LUT)
 *    TILE_BYTES = 136 * 16 = 2176 B (64B aligned).
 *    Grid: groups_x = ceil(N / 128), groups_y = ceil(M / 16), groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q2
struct EsimdRcoM16IQ4XS {
  const uint64_t* desc;
  void operator()(nd_item<3> item) const SYCL_ESIMD_KERNEL {
    slm_init<1024>(); // 256 x uint32_t packing (fp16(kv[i & 15]), fp16(kv[i >> 4]))

    float* out_f32          = reinterpret_cast<float*>(desc[0]);
    const fp16* x_f16       = reinterpret_cast<const fp16*>(desc[1]);
    const uint8_t* w_soa    = reinterpret_cast<const uint8_t*>(desc[2]);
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

    static constexpr int16_t KVALS[16] = {
      -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    simd<fp16, 16> kv_f16;
#pragma unroll
    for (int i = 0; i < 16; ++i) kv_f16[i] = fp16((float)KVALS[i]);
    simd<uint16_t, 16> kv_u16 = kv_f16.template bit_cast_view<uint16_t>().read();
    simd<uint32_t, 16> kv_lo  = convert<uint32_t>(kv_u16);
    uint32_t hi0 = (uint32_t)kv_u16[sg * 2u + 0u] << 16;
    uint32_t hi1 = (uint32_t)kv_u16[sg * 2u + 1u] << 16;
    simd<uint32_t, 32> lut_row;
    lut_row.template select<16, 1>(0)  = kv_lo | hi0;
    lut_row.template select<16, 1>(16) = kv_lo | hi1;
    slm_block_store<uint32_t, 32>(sg * 128u, lut_row);
    barrier();

    uint32_t n_tiles = N >> 4;
    uint32_t nt_raw  = wg_n * 8u + sg;
    if (nt_raw >= n_tiles) return;

    uint32_t nb_tot   = K >> 8;
    uint32_t nb_start = (sk * nb_tot) / split_k;
    uint32_t nb_end   = ((sk + 1u) * nb_tot) / split_k;

    constexpr uint64_t TILE_BYTES = 136ull * 16ull; // 2176 B (64B aligned)
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;

    if (nb_start < nb_end) {
      const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb_start * TILE_BYTES);
      simd<uint32_t, 32>  hdr = block_load<uint32_t, 32>(wp0, W_ST_UC);
      simd<uint32_t, 128> qw  = load_512b_uc(wp0 + 2 * 16);

      for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
        int kx_base = (int)(nb << 8);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);

        simd<uint32_t, 16> h0 = hdr.template select<16, 1>(0);
        simd<uint16_t, 16> du = convert<uint16_t>(h0 & 0xFFFFu);
        simd<float, 16> d     = convert<float>(du.template bit_cast_view<fp16>().read());
        simd<uint32_t, 16> sh = h0 >> 16;
        simd<uint32_t, 16> sl = hdr.template select<16, 1>(16);

#pragma nounroll
        for (int pair = 0; pair < 4; ++pair) {
          uint32_t ib0 = (uint32_t)(pair * 2);
          uint32_t ib1 = ib0 + 1u;
          simd<int32_t, 16> ls0 = convert<int32_t>(((sl >> (4u * ib0)) & 0xFu) | (((sh >> (2u * ib0)) & 3u) << 4)) - 32;
          simd<int32_t, 16> ls1 = convert<int32_t>(((sl >> (4u * ib1)) & 0xFu) | (((sh >> (2u * ib1)) & 3u) << 4)) - 32;
          simd<fp16, 32> dl0 = dup_fp16_16to32(convert<fp16>(d * convert<float>(ls0)));
          simd<fp16, 32> dl1 = dup_fp16_16to32(convert<fp16>(d * convert<float>(ls1)));

          simd<uint32_t, 128> qw_next;
          if (pair < 3) {
            qw_next = load_512b_uc(wp + (2 + (pair + 1) * 8) * 16);
          } else if (nb + 1u < nb_end) {
            const uint32_t* np = reinterpret_cast<const uint32_t*>(wt + (uint64_t)(nb + 1u) * TILE_BYTES);
            hdr     = block_load<uint32_t, 32>(np, W_ST_UC);
            qw_next = load_512b_uc(np + 2 * 16);
          }

#pragma unroll
          for (int s = 0; s < 2; ++s) {
            simd<fp16, 32> dl = (s == 0) ? dl0 : dl1;
            int kx = kx_base + (pair * 2 + s) * 32;
            simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base);
            simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base + 8);
            simd<uint32_t, 128> bu;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              simd<uint32_t, 16> q = qw.template select<16, 1>((s * 4 + k) * 16);
              simd<uint32_t, 16> off0 = ((q & 0x0Fu) | ((q >> 4) & 0xF0u)) * 4u;
              simd<uint32_t, 16> off1 = (((q >> 16) & 0x0Fu) | ((q >> 20) & 0xF0u)) * 4u;
              simd<uint32_t, 16> v0 = slm_gather<uint32_t>(off0);
              simd<uint32_t, 16> v1 = slm_gather<uint32_t>(off1);
              simd<fp16, 32> h0 = v0.template bit_cast_view<fp16>() * dl;
              simd<fp16, 32> h1 = v1.template bit_cast_view<fp16>() * dl;
              bu.template select<16, 1>((k * 2 + 0) * 16) = h0.template bit_cast_view<uint32_t>().read();
              bu.template select<16, 1>((k * 2 + 1) * 16) = h1.template bit_cast_view<uint32_t>().read();
            }
            simd<fp16, 256> B0 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              simd<uint32_t, 16> q = qw.template select<16, 1>((s * 4 + k) * 16);
              simd<uint32_t, 16> off0 = (((q >> 4) & 0x0Fu) | ((q >> 8) & 0xF0u)) * 4u;
              simd<uint32_t, 16> off1 = (((q >> 20) & 0x0Fu) | ((q >> 24) & 0xF0u)) * 4u;
              simd<uint32_t, 16> v0 = slm_gather<uint32_t>(off0);
              simd<uint32_t, 16> v1 = slm_gather<uint32_t>(off1);
              simd<fp16, 32> h0 = v0.template bit_cast_view<fp16>() * dl;
              simd<fp16, 32> h1 = v1.template bit_cast_view<fp16>() * dl;
              bu.template select<16, 1>((k * 2 + 0) * 16) = h0.template bit_cast_view<uint32_t>().read();
              bu.template select<16, 1>((k * 2 + 1) * 16) = h1.template bit_cast_view<uint32_t>().read();
            }
            simd<fp16, 256> B1 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
          }
          qw = qw_next;
        }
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
extern "C" void anchor_m16_q2(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16IQ4XS>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16IQ4XS{d});
  });
}
#endif

static ESIMD_INLINE void pack_iq1_h8_to_b(
    simd<uint32_t, 64> g,
    simd<fp16, 32> dl32,
    simd<fp16, 32> sc32,
    simd<uint32_t, 128>& b_out,
    int dst_off) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    simd<uint32_t, 16> gw = g.template select<16, 1>(w * 16);
    simd<fp16, 32> h = (gw.template bit_cast_view<fp16>() + dl32) * sc32;
    b_out.template select<16, 1>(dst_off + w * 16) = h.template bit_cast_view<uint32_t>().read();
  }
}

/* ============================================================================
 * 10) gl_ggml_m16_q11 (IQ1_M ESIMD drop-in: 64B-aligned 896B tile ld.st.uc + cached 2048x16B LUT)
 *     TILE_BYTES = 56 * 16 = 896 B (64B aligned).
 *     Grid: groups_x = ceil(N / 128), groups_y = ceil(M / 16), groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q11
struct EsimdRcoM16IQ1M {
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

    constexpr uint64_t TILE_BYTES = 56ull * 16ull; // 896 B (64B aligned)
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;
    const uint32_t* lut_u32 = tables + 8704u; // iq1s_h8[2048] x 4 u32

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;
    const simd<fp16, 16> d_lo = fp16(-1.125f);
    const simd<fp16, 16> d_hi = fp16(-0.875f);

    auto gather_iq1_4 = [&](simd<uint32_t, 16> idx) ESIMD_INLINE {
      simd<uint32_t, 16> boff = idx * 16u;
      return exp_esimd::lsc_gather<uint32_t, 4, exp_esimd::lsc_data_size::u32,
                                   cache_hint::cached, cache_hint::cached>(lut_u32, boff);
    };

    if (nb_start < nb_end) {
      const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb_start * TILE_BYTES);
      simd<uint32_t, 64> q4  = load_256b_uc(wp0);
      simd<uint32_t, 64> qhv = load_256b_uc(wp0 + 8 * 16);
      simd<uint32_t, 32> scv = block_load<uint32_t, 32>(wp0 + 12 * 16, W_ST_UC);

      for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
        int kx_base = (int)(nb << 8);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);

        simd<uint32_t, 16> sc0 = scv.template select<16, 1>(0)  & 0xFFFFu;
        simd<uint32_t, 16> sc1 = scv.template select<16, 1>(0)  >> 16;
        simd<uint32_t, 16> sc2 = scv.template select<16, 1>(16) & 0xFFFFu;
        simd<uint32_t, 16> sc3 = scv.template select<16, 1>(16) >> 16;
        simd<uint16_t, 16> d_u16 = convert<uint16_t>((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        simd<float, 16> d = convert<float>(d_u16.template bit_cast_view<fp16>().read());

        simd<uint32_t, 64> qhv_n = qhv;
        simd<uint32_t, 32> scv_n = scv;
#pragma nounroll
        for (int hh = 0; hh < 2; ++hh) {
          simd<uint32_t, 64> q4_n;
          if (hh == 0) {
            q4_n = load_256b_uc(wp + 4 * 16);
          } else if (nb + 1u < nb_end) {
            const uint32_t* np = reinterpret_cast<const uint32_t*>(wt + (uint64_t)(nb + 1u) * TILE_BYTES);
            q4_n  = load_256b_uc(np);
            qhv_n = load_256b_uc(np + 8 * 16);
            scv_n = block_load<uint32_t, 32>(np + 12 * 16, W_ST_UC);
          }
#pragma unroll
          for (int b4 = 0; b4 < 4; ++b4) {
            int ib = hh * 4 + b4;
            int kx = kx_base + ib * 32;
            simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base);
            simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base + 8);

            simd<uint32_t, 16> qsw = q4.template select<16, 1>(b4 * 16);
            simd<uint32_t, 16> qhp = (qhv.template select<16, 1>((ib >> 1) * 16) >> (uint32_t)((ib & 1) * 16)) & 0xFFFFu;
            simd<uint32_t, 16> qh0 = qhp & 0xFFu;
            simd<uint32_t, 16> qh1 = qhp >> 8;
            simd<uint32_t, 16> scu = (ib < 4) ? ((ib < 2) ? sc0 : sc1) : ((ib < 6) ? sc2 : sc3);
            uint32_t sc_sh = (uint32_t)(6 * (ib & 1));
            simd<fp16, 32> dl0 = dup_fp16_16to32(convert<fp16>(d * convert<float>(2u * ((scu >> sc_sh) & 7u) + 1u)));
            simd<fp16, 32> dl1 = dup_fp16_16to32(convert<fp16>(d * convert<float>(2u * ((scu >> (sc_sh + 3u)) & 7u) + 1u)));

            simd<uint32_t, 64> g0 = gather_iq1_4(( qsw        & 0xFFu) | ((qh0 << 8) & 0x700u));
            simd<uint32_t, 64> g1 = gather_iq1_4(((qsw >>  8) & 0xFFu) | ((qh0 << 4) & 0x700u));
            simd<fp16, 32> del0 = dup_fp16_16to32(merge(d_lo, d_hi, (qh0 & 0x08u) != 0u));
            simd<fp16, 32> del1 = dup_fp16_16to32(merge(d_lo, d_hi, (qh0 & 0x80u) != 0u));
            simd<uint32_t, 128> bu;
            pack_iq1_h8_to_b(g0, del0, dl0, bu, 0);
            pack_iq1_h8_to_b(g1, del1, dl0, bu, 64);

            simd<fp16, 256> B0 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());

            simd<uint32_t, 64> g2 = gather_iq1_4(((qsw >> 16) & 0xFFu) | ((qh1 << 8) & 0x700u));
            simd<uint32_t, 64> g3 = gather_iq1_4(((qsw >> 24) & 0xFFu) | ((qh1 << 4) & 0x700u));
            simd<fp16, 32> del2 = dup_fp16_16to32(merge(d_lo, d_hi, (qh1 & 0x08u) != 0u));
            simd<fp16, 32> del3 = dup_fp16_16to32(merge(d_lo, d_hi, (qh1 & 0x80u) != 0u));
            pack_iq1_h8_to_b(g2, del2, dl1, bu, 0);
            pack_iq1_h8_to_b(g3, del3, dl1, bu, 64);

            simd<fp16, 256> B1 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
          }
          q4 = q4_n;
        }
        qhv = qhv_n; scv = scv_n;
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
extern "C" void anchor_m16_q11(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16IQ1M>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16IQ1M{d});
  });
}
#endif

/* ============================================================================
 * 11) gl_ggml_m16_q12 (IQ1_S ESIMD drop-in: 256B ping-pong ld.st.uc + cached 2048x16B LUT)
 *     TILE_BYTES = 50 * 16 = 800 B.
 *     Grid: groups_x = ceil(N / 128), groups_y = ceil(M / 16), groups_z = split_k, local = (8, 1, 1)
 * ============================================================================ */
#ifdef K_gl_ggml_m16_q12
struct EsimdRcoM16IQ1S {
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

    constexpr uint64_t TILE_BYTES = 50ull * 16ull; // 800 B
    const uint8_t* wt = w_soa + (uint64_t)nt_raw * (uint64_t)nb_tot * TILE_BYTES;
    const uint32_t* lut_u32 = tables + 8704u; // iq1s_h8[2048] x 4 u32

    unsigned x_w_m1 = (unsigned)(K * 2u - 1u);
    unsigned x_h_m1 = (unsigned)(M - 1u);
    int m_base = (int)(wg_m * 16u);

    simd<float, 128> c0 = 0.0f, c1 = 0.0f;
    const simd<fp16, 16> d_lo = fp16(-1.125f);
    const simd<fp16, 16> d_hi = fp16(-0.875f);

    auto gather_iq1_4 = [&](simd<uint32_t, 16> idx) ESIMD_INLINE {
      simd<uint32_t, 16> boff = idx * 16u;
      return exp_esimd::lsc_gather<uint32_t, 4, exp_esimd::lsc_data_size::u32,
                                   cache_hint::cached, cache_hint::cached>(lut_u32, boff);
    };

    if (nb_start < nb_end) {
      const uint32_t* wp0 = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb_start * TILE_BYTES);
      simd<uint32_t, 64> q4  = load_256b_uc(wp0);
      simd<uint32_t, 64> qhv = load_256b_uc(wp0 + 8 * 16);
      simd<uint16_t, 16> du  = load_32b_uc(reinterpret_cast<const uint16_t*>(wp0 + 12 * 16));

      for (uint32_t nb = nb_start; nb < nb_end; ++nb) {
        int kx_base = (int)(nb << 8);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(wt + (uint64_t)nb * TILE_BYTES);
        simd<float, 16> d = convert<float>(du.template bit_cast_view<fp16>().read());

        simd<uint32_t, 64> qhv_n = qhv;
        simd<uint16_t, 16> du_n  = du;
#pragma nounroll
        for (int hh = 0; hh < 2; ++hh) {
          simd<uint32_t, 64> q4_n;
          if (hh == 0) {
            q4_n = load_256b_uc(wp + 4 * 16);
          } else if (nb + 1u < nb_end) {
            const uint32_t* np = reinterpret_cast<const uint32_t*>(wt + (uint64_t)(nb + 1u) * TILE_BYTES);
            q4_n  = load_256b_uc(np);
            qhv_n = load_256b_uc(np + 8 * 16);
            du_n  = load_32b_uc(reinterpret_cast<const uint16_t*>(np + 12 * 16));
          }
#pragma unroll
          for (int b4 = 0; b4 < 4; ++b4) {
            int ib = hh * 4 + b4;
            int kx = kx_base + ib * 32;
            simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base);
            simd<fp16, 256> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(x_f16, x_w_m1, x_h_m1, x_w_m1, kx, m_base + 8);

            simd<uint32_t, 16> qsw = q4.template select<16, 1>(b4 * 16);
            simd<uint32_t, 16> qhu = (qhv.template select<16, 1>((ib >> 1) * 16) >> (uint32_t)((ib & 1) * 16)) & 0xFFFFu;
            simd<fp16, 32> sc2 = dup_fp16_16to32(convert<fp16>(d * convert<float>(2u * ((qhu >> 12) & 7u) + 1u)));
            simd<fp16, 32> dl2 = dup_fp16_16to32(merge(d_lo, d_hi, (qhu & 0x8000u) != 0u));

            simd<uint32_t, 64> g0 = gather_iq1_4(( qsw        & 0xFFu) | (( qhu        & 7u) << 8));
            simd<uint32_t, 64> g1 = gather_iq1_4(((qsw >>  8) & 0xFFu) | (((qhu >>  3) & 7u) << 8));
            simd<uint32_t, 128> bu;
            pack_iq1_h8_to_b(g0, dl2, sc2, bu, 0);
            pack_iq1_h8_to_b(g1, dl2, sc2, bu, 64);

            simd<fp16, 256> B0 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B0, A0.template select<128, 1>(0).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B0, A1.template select<128, 1>(0).read());

            simd<uint32_t, 64> g2 = gather_iq1_4(((qsw >> 16) & 0xFFu) | (((qhu >>  6) & 7u) << 8));
            simd<uint32_t, 64> g3 = gather_iq1_4(((qsw >> 24) & 0xFFu) | (((qhu >>  9) & 7u) << 8));
            pack_iq1_h8_to_b(g2, dl2, sc2, bu, 0);
            pack_iq1_h8_to_b(g3, dl2, sc2, bu, 64);

            simd<fp16, 256> B1 = bu.template bit_cast_view<fp16>().read();
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(c0, B1, A0.template select<128, 1>(128).read());
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(c1, B1, A1.template select<128, 1>(128).read());
          }
          q4 = q4_n;
        }
        qhv = qhv_n; du = du_n;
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
extern "C" void anchor_m16_q12(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoM16IQ1S>(nd_range<3>(range<3>(1, 1, 8), range<3>(1, 1, 8)), EsimdRcoM16IQ1S{d});
  });
}
#endif

/* ============================================================================
 * 12) gl_rco_lm_q2_screen_b1 (ESIMD drop-in: 512B ld.st.uc ping-pong + cached x_nb + XMX dpas<8,1>)
 *     Scans 384.6 MiB Q2 LM-head proxy for serial B=1 decode without evicting 18 MiB L2!
 *     Grid: groups_x = ceil(vocab_size / 512), local = (16, 1, 1)
 * ============================================================================ */
#ifdef K_gl_rco_lm_q2_screen_b1
struct EsimdRcoLmQ2ScreenB1 {
  const uint64_t* desc;
  void operator()(nd_item<1> item) const SYCL_ESIMD_KERNEL {
    slm_init<512>(); // 64 floats (256 B) + 64 uint32s (256 B)

    float* cand_vals     = reinterpret_cast<float*>(desc[0]);
    uint32_t* cand_ids   = reinterpret_cast<uint32_t*>(desc[1]);
    const fp16* x_f16    = reinterpret_cast<const fp16*>(desc[2]);
    const uint32_t* w_q2 = reinterpret_cast<const uint32_t*>(desc[3]);
    uint32_t vocab_size  = (uint32_t)(desc[4] & 0xFFFFFFFFull);
    uint32_t K           = (uint32_t)(desc[4] >> 32);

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

    simd<float, 16> acc0 = 0.0f;
    simd<float, 16> acc1 = 0.0f;

    simd<uint32_t, 64>  dv0 = load_256b_uc(wt0);
    simd<uint32_t, 64>  dv1 = load_256b_uc(wt1);
    simd<uint32_t, 128> q0  = load_512b_uc(wt0 + 64);

    auto run_half_b1 = [&](simd<uint32_t, 128>& q, simd<uint32_t, 64>& dv, simd<fp16, 256>& x_nb,
                           int hh, simd<float, 16>& acc) ESIMD_INLINE {
#pragma nounroll
      for (int ib = 0; ib < 4; ++ib) {
        int xoff = (hh * 4 + ib) * 32;
        simd<fp16, 16> a0 = x_nb.template select<16, 1>(xoff + 0);
        simd<fp16, 16> a1 = x_nb.template select<16, 1>(xoff + 16);
        simd<uint32_t, 16> dw = dv.template select<16, 1>((hh * 2 + (ib >> 1)) * 16);
        simd<uint16_t, 16> dlu = convert<uint16_t>((ib & 1) ? (dw >> 16) : (dw & 0xFFFFu));
        simd<float, 16> dl_f = convert<float>(dlu.template bit_cast_view<fp16>().read());
        simd<fp16, 256> b0 = q2_unpack_unscaled_esimd(q.template select<16, 1>((ib * 2 + 0) * 16));
        simd<float, 16> sub = xmx::dpas<8, 1, float, float, fp16, fp16>(simd<float, 16>(0.0f), b0, a0);
        simd<fp16, 256> b1 = q2_unpack_unscaled_esimd(q.template select<16, 1>((ib * 2 + 1) * 16));
        sub = xmx::dpas<8, 1, float, float, fp16, fp16>(sub, b1, a1);
        acc += sub * dl_f;
      }
    };

    for (uint32_t nb = 0u; nb < nb_tot; ++nb) {
      const uint32_t* wp0 = wt0 + (uint64_t)nb * Q2_TILE_U32;
      const uint32_t* wp1 = wt1 + (uint64_t)nb * Q2_TILE_U32;
      simd<fp16, 256> x_nb = load_512b_fp16_ca(x_f16 + ((uint64_t)nb << 8));

      simd<uint32_t, 128> q1 = load_512b_uc(wp1 + 64);
      run_half_b1(q0, dv0, x_nb, 0, acc0);
      q0 = load_512b_uc(wp0 + 192);
      run_half_b1(q1, dv1, x_nb, 0, acc1);

      q1 = load_512b_uc(wp1 + 192);
      run_half_b1(q0, dv0, x_nb, 1, acc0);
      simd<uint32_t, 64> dv1_n = dv1;
      if (nb + 1u < nb_tot) {
        const uint32_t* np0 = wt0 + (uint64_t)(nb + 1u) * Q2_TILE_U32;
        const uint32_t* np1 = wt1 + (uint64_t)(nb + 1u) * Q2_TILE_U32;
        dv0   = load_256b_uc(np0);
        dv1_n = load_256b_uc(np1);
        q0    = load_512b_uc(np0 + 64);
      }
      run_half_b1(q1, dv1, x_nb, 1, acc1);
      dv1 = dv1_n;
    }

    simd<uint32_t, 32> ids32;
    ids32.template select<16, 1>(0)  = simd<uint32_t, 16>(nt0_raw * 16u, 1u);
    ids32.template select<16, 1>(16) = simd<uint32_t, 16>(nt1_raw * 16u, 1u);
    simd<float, 32> v32;
    v32.template select<16, 1>(0)  = acc0;
    v32.template select<16, 1>(16) = acc1;
    v32.merge(-1.0e30f, ids32 >= vocab_size);

    simd<float, 4> tv;
    simd<uint32_t, 4> ti;
    top4_from_32(v32, ids32, tv, ti);
    slm_block_store<float, 4>(sg * 16u, tv);
    slm_block_store<uint32_t, 4>(256u + sg * 16u, ti);
    barrier();

    if (sg == 0u) {
      simd<float, 64>    mv = slm_block_load<float, 64>(0u);
      simd<uint32_t, 64> mi = slm_block_load<uint32_t, 64>(256u);
      top4_from_64(mv, mi, tv, ti);
      uint64_t oidx = (uint64_t)wg * 4ull;
      block_store<float, 4>(cand_vals + oidx, tv, OUT_ST_UC);
      block_store<uint32_t, 4>(cand_ids + oidx, ti, OUT_ST_UC);
    }
  }
};
extern "C" void anchor_q2_b1(queue& q, const uint64_t* d) {
  q.submit([&](handler& h) {
    h.parallel_for<EsimdRcoLmQ2ScreenB1>(nd_range<1>(range<1>(16), range<1>(16)), EsimdRcoLmQ2ScreenB1{d});
  });
}
#endif
