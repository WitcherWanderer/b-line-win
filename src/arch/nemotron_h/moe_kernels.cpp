#include "moe_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::nemotron_h {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

void pack_nvfp4_vnni2(const uint8_t *src_w, const uint8_t *src_s,
                      uint8_t *dst_w, uint8_t *dst_s,
                      int n_exp, int N, int K) {
  if (!src_w || !src_s || !dst_w || !dst_s || (N % 16) != 0 || (K % 16) != 0) return;
  const int n_tiles = N / 16;
  const int ng = K / 16;
  const size_t src_row_w = static_cast<size_t>(K / 2);
  const size_t src_exp_w = static_cast<size_t>(N) * src_row_w;
  const size_t src_exp_s = static_cast<size_t>(N) * ng;
  const size_t dst_tile_w = static_cast<size_t>(ng) * 128;
  const size_t dst_tile_s = static_cast<size_t>(ng) * 16;
  const size_t dst_exp_w = static_cast<size_t>(n_tiles) * dst_tile_w;
  const size_t dst_exp_s = static_cast<size_t>(n_tiles) * dst_tile_s;

#pragma omp parallel for schedule(static)
  for (int e = 0; e < n_exp; ++e) {
    const uint8_t *sw_e = src_w + static_cast<size_t>(e) * src_exp_w;
    const uint8_t *ss_e = src_s + static_cast<size_t>(e) * src_exp_s;
    uint8_t *dw_e = dst_w + static_cast<size_t>(e) * dst_exp_w;
    uint8_t *ds_e = dst_s + static_cast<size_t>(e) * dst_exp_s;
    for (int nt = 0; nt < n_tiles; ++nt) {
      uint8_t *dw_t = dw_e + static_cast<size_t>(nt) * dst_tile_w;
      uint8_t *ds_t = ds_e + static_cast<size_t>(nt) * dst_tile_s;
      for (int g = 0; g < ng; ++g) {
        uint8_t *dw_g = dw_t + static_cast<size_t>(g) * 128;
        uint8_t *ds_g = ds_t + static_cast<size_t>(g) * 16;
        for (int lane = 0; lane < 16; ++lane) {
          const int row = nt * 16 + lane;
          ds_g[lane] = ss_e[static_cast<size_t>(row) * ng + g];
          const uint8_t *sr = sw_e + static_cast<size_t>(row) * src_row_w + g * 8;
          for (int kp = 0; kp < 8; ++kp) {
            dw_g[kp * 16 + lane] = sr[kp];
          }
        }
      }
    }
  }
}

void repack_iq_soa16(const uint8_t *src, uint8_t *dst,
                     int n_exp, int out_dim, int nb, int blk_bytes) {
  if (!src || !dst || n_exp <= 0 || out_dim <= 0 || nb <= 0 || blk_bytes <= 0 ||
      (out_dim % 16) != 0 || (blk_bytes % 2) != 0) return;
  const int n_tiles = out_dim / 16;
  const int n_u16 = blk_bytes / 2;
  const size_t src_row_u16 = static_cast<size_t>(nb) * n_u16;
  const size_t src_exp_u16 = static_cast<size_t>(out_dim) * src_row_u16;
  const size_t dst_sb_u16 = static_cast<size_t>(n_u16) * 16;
  const size_t dst_tile_u16 = static_cast<size_t>(nb) * dst_sb_u16;
  const size_t dst_exp_u16 = static_cast<size_t>(n_tiles) * dst_tile_u16;
  const auto *s16 = reinterpret_cast<const uint16_t *>(src);
  auto *d16 = reinterpret_cast<uint16_t *>(dst);

#pragma omp parallel for schedule(static)
  for (int e = 0; e < n_exp; ++e) {
    const uint16_t *se = s16 + static_cast<size_t>(e) * src_exp_u16;
    uint16_t *de = d16 + static_cast<size_t>(e) * dst_exp_u16;
    for (int nt = 0; nt < n_tiles; ++nt) {
      const uint16_t *st = se + static_cast<size_t>(nt * 16) * src_row_u16;
      uint16_t *dt = de + static_cast<size_t>(nt) * dst_tile_u16;
      for (int b = 0; b < nb; ++b) {
        uint16_t *dsb = dt + static_cast<size_t>(b) * dst_sb_u16;
        for (int lane = 0; lane < 16; ++lane) {
          const uint16_t *sb = st + static_cast<size_t>(lane) * src_row_u16 + static_cast<size_t>(b) * n_u16;
          for (int u = 0; u < n_u16; ++u) dsb[u * 16 + lane] = sb[u];
        }
      }
    }
  }
}

namespace {

constexpr int kBinM = 16;
constexpr float kNvfp4InvDenom = 1.0f / 2688.0f;

template <typename T, int N, bool StreamL2>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> wload(const T *ptr) {
  if constexpr (StreamL2) {
    return esimd::block_load<T, N>(ptr, esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                                          esimd::cache_hint_L2<esimd::cache_hint::uncached>});
  } else {
    return esimd::block_load<T, N>(ptr);
  }
}

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void pf_line(const void *ptr) {
  const auto *p32 = reinterpret_cast<const uint32_t *>(ptr);
  if constexpr (StreamL2) {
    constexpr auto kPF = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::streaming>,
                                           esimd::cache_hint_L2<esimd::cache_hint::uncached>};
    esimd::prefetch<uint32_t, 64>(p32, kPF);
  } else {
    constexpr auto kPFC = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>,
                                            esimd::cache_hint_L2<esimd::cache_hint::cached>};
    esimd::prefetch<uint32_t, 64>(p32, kPFC);
  }
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> esimd_fp8_e4m3_16(esimd::simd<uint8_t, 16> b) {
  esimd::simd<uint32_t, 16> u = b;
  esimd::simd<uint32_t, 16> sign = (u & 0x80u) << 24;
  esimd::simd<uint32_t, 16> exp = (u >> 3) & 0xFu;
  esimd::simd<uint32_t, 16> mant = u & 0x7u;
  esimd::simd<uint32_t, 16> fbits = sign | ((exp + 120u) << 23) | (mant << 20);
  esimd::simd<float, 16> norm = fbits.bit_cast_view<float>();
  esimd::simd<float, 16> sub = esimd::convert<float>(mant) * (1.0f / 512.0f);
  sub.merge(-sub, (u & 0x80u) != 0u);
  norm.merge(sub, exp == 0u);
  norm.merge(0.0f, (exp == 15u) & (mant == 7u));
  return norm;
}

SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> widen_e2m1_256(esimd::simd<uint8_t, 128> bytes) {
  esimd::simd<uint16_t, 256> n;
  n.select<128, 2>(0) = esimd::simd<uint16_t, 128>(bytes & uint8_t(15));
  n.select<128, 2>(1) = esimd::simd<uint16_t, 128>(bytes >> 4);
  const esimd::simd<uint16_t, 256> m = n & uint16_t(7);
  esimd::simd<uint16_t, 256> bits = (m << 6) + uint16_t(0x3F00);
  bits.merge(esimd::simd<uint16_t, 256>(uint16_t(0)), m == uint16_t(0));
  bits.merge(esimd::simd<uint16_t, 256>(uint16_t(0x3F00)), m == uint16_t(1));
  bits |= (n & uint16_t(8)) << 12;
  return bits.bit_cast_view<bf16>().read();
}

SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 16> esimd_relu2_16(esimd::simd<float, 16> v) {
  v.merge(esimd::simd<float, 16>(0.0f), v <= 0.0f);
  return esimd::convert<bf16>(v * v);
}

void build_expert_bins(sycl::queue &q, const int32_t *topk_ids, int total_rk, const MoeScratch &sc,
                       int e_beg, int e_end) {
  int32_t *cnt = sc.exp_cnt;
  int32_t *off = sc.exp_off;
  int32_t *cur = sc.exp_cur;
  int32_t *bin_rk = sc.bin_rk;
  int32_t *t_e = sc.task_e;
  int32_t *t_beg = sc.task_beg;
  int32_t *t_cnt = sc.task_cnt;
  int32_t *n_tasks = sc.n_tasks;
  const int n_local = e_end - e_beg;

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) {
      const int e = static_cast<int>(it.get_local_id(0));
      cnt[e] = 0;
      cur[e] = 0;
    });
  });

  const size_t gsize = ((static_cast<size_t>(total_rk) + 255) / 256) * 256;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, 256), [=](sycl::nd_item<1> it) {
      const int rk = static_cast<int>(it.get_global_linear_id());
      if (rk >= total_rk) return;
      const int e = topk_ids[rk];
      if (e >= e_beg && e < e_end) {
        const int el = e - e_beg;
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> a(cnt[el]);
        a.fetch_add(1);
      }
    });
  });

  q.submit([&](sycl::handler &h) {
    h.single_task([=]() {
      int sum = 0;
      int nt = 0;
      for (int el = 0; el < n_local; ++el) {
        off[el] = sum;
        const int c = cnt[el];
        for (int s = 0; s < c; s += kBinM) {
          t_e[nt] = el;
          t_beg[nt] = sum + s;
          t_cnt[nt] = (c - s < kBinM) ? (c - s) : kBinM;
          ++nt;
        }
        sum += c;
      }
      n_tasks[0] = nt;
    });
  });

  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, 256), [=](sycl::nd_item<1> it) {
      const int rk = static_cast<int>(it.get_global_linear_id());
      if (rk >= total_rk) return;
      const int e = topk_ids[rk];
      if (e >= e_beg && e < e_end) {
        const int el = e - e_beg;
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> a(cur[el]);
        const int pos = off[el] + a.fetch_add(1);
        bin_rk[pos] = rk;
      }
    });
  });
}

sycl::event k_moe_reduce_sum(sycl::queue &q, const bf16 *w2_part, const int32_t *topk_ids, bf16 *out,
                             int rows, int hidden, int topk, int e_beg, int e_end) {
  constexpr size_t kWG = 256;
  const size_t total = static_cast<size_t>(rows) * hidden;
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const size_t gid = it.get_global_linear_id();
      if (gid >= total) return;
      const int r = static_cast<int>(gid / hidden);
      const int c = static_cast<int>(gid % hidden);
      float acc = 0.0f;
      for (int k = 0; k < topk; ++k) {
        const int rk = r * topk + k;
        const int e = topk_ids[rk];
        if (e >= e_beg && e < e_end) {
          acc += static_cast<float>(w2_part[static_cast<size_t>(rk) * hidden + c]);
        }
      }
      out[gid] = bf16(acc);
    });
  });
}

// ---- NVFP4 2-MATRIX ReLU^2 DECODE KERNELS (rows == 1, topk=6, strict power-of-2 WGs!) ----

template <bool StreamL2>
sycl::event launch_nvfp4_up_dec(sycl::queue &q, const bf16 *x, const int32_t *topk_ids,
                                const uint8_t *up_w, const uint8_t *up_s, const float *up_amax,
                                bf16 *act_buf, int rows, int hidden, int inter, int topk, int e_beg, int e_end) {
  constexpr int kSplit = 4;  // hidden=2688 -> ng=168 -> exact 42 even groups/split, strict power-of-2 WG=4!
  const int ng = hidden / 16;
  const int g_per = (ng + kSplit - 1) / kSplit;
  const int n_tiles = inter / 16;  // 116
  const size_t tile_w = static_cast<size_t>(ng) * 128;
  const size_t tile_s = static_cast<size_t>(ng) * 16;
  const size_t exp_w = static_cast<size_t>(n_tiles) * tile_w;
  const size_t exp_s = static_cast<size_t>(n_tiles) * tile_s;
  const size_t n_wgs = static_cast<size_t>(rows) * topk * n_tiles;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(n_wgs * kSplit, kSplit),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kSplit * 64>();
          const size_t wg = it.get_group(0);
          const int part = static_cast<int>(it.get_local_id(0));
          const int nt = static_cast<int>(wg % n_tiles);
          const int rk = static_cast<int>(wg / n_tiles);
          const int r = rk / topk;
          const int e = topk_ids[rk];

          esimd::simd<float, 16> acc = 0.0f;
          const int el = e - e_beg;
          if (e >= e_beg && e < e_end) {
            const bf16 *xr = x + static_cast<size_t>(r) * hidden;
            const uint8_t *wp = up_w + static_cast<size_t>(el) * exp_w + static_cast<size_t>(nt) * tile_w;
            const uint8_t *sp = up_s + static_cast<size_t>(el) * exp_s + static_cast<size_t>(nt) * tile_s;
            const int g0 = part * g_per;
            const int g1 = (g0 + g_per < ng) ? (g0 + g_per) : ng;
            for (int grp = g0; grp < g1; grp += 2) {
              if (grp + 2 < g1) pf_line<StreamL2>(wp + (grp + 2) * 128);
              if (grp + 1 < g1) {
                esimd::simd<bf16, 32> A2 = esimd::block_load<bf16, 32>(xr + grp * 16);
                esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
                esimd::simd<uint8_t, 32> sc2 = wload<uint8_t, 32, StreamL2>(sp + grp * 16);
                acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                           esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(0)), A2.select<16, 1>(0).read()) *
                       esimd_fp8_e4m3_16(sc2.select<16, 1>(0));
                acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                           esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(128)), A2.select<16, 1>(16).read()) *
                       esimd_fp8_e4m3_16(sc2.select<16, 1>(16));
              } else {
                esimd::simd<bf16, 16> A1 = esimd::block_load<bf16, 16>(xr + grp * 16);
                esimd::simd<uint8_t, 128> raw1 = wload<uint8_t, 128, StreamL2>(wp + grp * 128);
                esimd::simd<uint8_t, 16> sc1 = wload<uint8_t, 16, StreamL2>(sp + grp * 16);
                acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                           esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw1), A1) *
                       esimd_fp8_e4m3_16(sc1);
              }
            }
          }
          esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 64), acc);
          esimd::barrier();
          if (part == 0 && e >= e_beg && e < e_end) {
            esimd::simd<float, 16> tot = acc;
#pragma unroll
            for (int p = 1; p < kSplit; ++p) tot += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 64));
            tot *= (up_amax[el] * kNvfp4InvDenom);
            esimd::block_store<bf16, 16>(act_buf + static_cast<size_t>(rk) * inter + nt * 16, esimd_relu2_16(tot));
          }
        });
  });
}

// Fused topk=6 x kSplit=2 down_proj decode (strict power-of-2 WG=16, 12 active lanes, FP32 sum -> bf16!).
template <bool StreamL2>
sycl::event launch_nvfp4_dn_dec(sycl::queue &q, const bf16 *act_buf, const int32_t *topk_ids, const float *topk_w,
                                const uint8_t *dn_w, const uint8_t *dn_s, const float *dn_amax,
                                bf16 *out, int rows, int hidden, int inter, int topk, int e_beg, int e_end) {
  constexpr int kWG = 16;  // Strict power-of-2 WG=16 (6 experts x 2 K-splits = 12 active lanes)
  const int ng = inter / 16;  // 116
  const int g_mid = ng / 2;   // 58 (even!)
  const int n_tiles = hidden / 16;  // 168
  const size_t tile_w = static_cast<size_t>(ng) * 128;
  const size_t tile_s = static_cast<size_t>(ng) * 16;
  const size_t exp_w = static_cast<size_t>(n_tiles) * tile_w;
  const size_t exp_s = static_cast<size_t>(n_tiles) * tile_s;
  const size_t n_wgs = static_cast<size_t>(rows) * n_tiles;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(n_wgs * kWG, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          esimd::slm_init<kWG * 64>();
          const size_t wg = it.get_group(0);
          const int lid = static_cast<int>(it.get_local_id(0));
          const int r = static_cast<int>(wg / n_tiles);
          const int nt = static_cast<int>(wg % n_tiles);
          const int ek = lid >> 1;
          const int part = lid & 1;

          esimd::simd<float, 16> acc = 0.0f;
          if (ek < topk) {
            const int rk = r * topk + ek;
            const int e = topk_ids[rk];
            if (e >= e_beg && e < e_end) {
              const int el = e - e_beg;
              const bf16 *ar = act_buf + static_cast<size_t>(rk) * inter;
              const uint8_t *wp = dn_w + static_cast<size_t>(el) * exp_w + static_cast<size_t>(nt) * tile_w;
              const uint8_t *sp = dn_s + static_cast<size_t>(el) * exp_s + static_cast<size_t>(nt) * tile_s;
              const int g0 = (part == 0) ? 0 : g_mid;
              const int g1 = (part == 0) ? g_mid : ng;
              for (int grp = g0; grp < g1; grp += 2) {
                if (grp + 2 < g1) pf_line<StreamL2>(wp + (grp + 2) * 128);
                if (grp + 1 < g1) {
                  esimd::simd<bf16, 32> A2 = esimd::block_load<bf16, 32>(ar + grp * 16);
                  esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
                  esimd::simd<uint8_t, 32> sc2 = wload<uint8_t, 32, StreamL2>(sp + grp * 16);
                  acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                             esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(0)), A2.select<16, 1>(0).read()) *
                         esimd_fp8_e4m3_16(sc2.select<16, 1>(0));
                  acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                             esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw2.select<128, 1>(128)), A2.select<16, 1>(16).read()) *
                         esimd_fp8_e4m3_16(sc2.select<16, 1>(16));
                } else {
                  esimd::simd<bf16, 16> A1 = esimd::block_load<bf16, 16>(ar + grp * 16);
                  esimd::simd<uint8_t, 128> raw1 = wload<uint8_t, 128, StreamL2>(wp + grp * 128);
                  esimd::simd<uint8_t, 16> sc1 = wload<uint8_t, 16, StreamL2>(sp + grp * 16);
                  acc += xmx::dpas<8, 1, float, float, bf16, bf16>(
                             esimd::simd<float, 16>(0.0f), widen_e2m1_256(raw1), A1) *
                         esimd_fp8_e4m3_16(sc1);
                }
              }
              acc *= (topk_w[rk] * dn_amax[el] * kNvfp4InvDenom);
            }
          }
          esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid * 64), acc);
          esimd::barrier();
          if (lid == 0) {
            esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 6; ++k) {
              sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((k * 2) * 64)) +
                     esimd::slm_block_load<float, 16>(static_cast<uint32_t>((k * 2 + 1) * 64));
            }
            esimd::block_store<bf16, 16>(out + static_cast<size_t>(r) * hidden + nt * 16, esimd::convert<bf16>(sum));
          }
        });
  });
}

// ---- SLIM 128-GRF BINNED NVFP4 VERIFY / BATCH KERNELS (rows = 2..32) ----
// Separate M4 (rows <= 4, cnt <= 4) and M8 (rows = 5..32) kernels keep IGC in
// 128-GRF full-occupancy mode (2,048 threads on B70) with hoisted r_in[] indices
// and FP32 w2_part_f32 output for fused k_moe_reduce_add_resid_f32!

struct Nvfp4VerifyArgs {
  const bf16 *in_buf;
  const float *topk_w;
  const uint8_t *w_ptr;
  const uint8_t *s_ptr;
  const float *amax_ptr;
  void *out_buf;  // bf16* when IsUp, float* (w2_part_f32) when !IsUp
  const int32_t *t_e;
  const int32_t *t_beg;
  const int32_t *t_cnt;
  const int32_t *bin_rk;
  const int32_t *n_tasks_ptr;
  int out_dim;
  int k_dim;
  int topk;
  int ng;
  int n_tiles;
  int n_local;
};

static_assert(kBinM <= 16, "Nvfp4BinnedM8K handles up to 16 rows per bin task");
template <bool IsUp, bool StreamL2> class Nvfp4BinnedM4K;
template <bool IsUp, bool StreamL2> class Nvfp4BinnedM8K;

template <bool IsUp, bool StreamL2>
sycl::event launch_nvfp4_binned_m4(sycl::queue &q, const Nvfp4VerifyArgs &a, int max_tasks) {
  const size_t tile_w = static_cast<size_t>(a.ng) * 128;
  const size_t tile_s = static_cast<size_t>(a.ng) * 16;
  const size_t exp_w = static_cast<size_t>(a.n_tiles) * tile_w;
  const size_t exp_s = static_cast<size_t>(a.n_tiles) * tile_s;
  constexpr size_t kWG = 16;
  const size_t total = static_cast<size_t>(max_tasks) * static_cast<size_t>(a.n_tiles);
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Nvfp4BinnedM4K<IsUp, StreamL2>>(
        sycl::nd_range<1>(gsize, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t gid = it.get_global_linear_id();
          if (gid >= total) return;
          const int tid = static_cast<int>(gid / a.n_tiles);
          const int nt = static_cast<int>(gid % a.n_tiles);
          if (tid >= a.n_tasks_ptr[0]) return;
          const int e = a.t_e[tid];
          const int cnt = a.t_cnt[tid];
          if (e < 0 || e >= a.n_local || cnt <= 0) return;
          const int beg = a.t_beg[tid];
          const float gscale = a.amax_ptr[e] * kNvfp4InvDenom;

          const int rk0 = a.bin_rk[beg];
          const int rk1 = (1 < cnt) ? a.bin_rk[beg + 1] : rk0;
          const int rk2 = (2 < cnt) ? a.bin_rk[beg + 2] : rk0;
          const int rk3 = (3 < cnt) ? a.bin_rk[beg + 3] : rk0;
          const bf16 *xr0 = a.in_buf + static_cast<size_t>(IsUp ? (rk0 / a.topk) : rk0) * a.k_dim;
          const bf16 *xr1 = a.in_buf + static_cast<size_t>(IsUp ? (rk1 / a.topk) : rk1) * a.k_dim;
          const bf16 *xr2 = a.in_buf + static_cast<size_t>(IsUp ? (rk2 / a.topk) : rk2) * a.k_dim;
          const bf16 *xr3 = a.in_buf + static_cast<size_t>(IsUp ? (rk3 / a.topk) : rk3) * a.k_dim;

          const uint8_t *wp = a.w_ptr + static_cast<size_t>(e) * exp_w + static_cast<size_t>(nt) * tile_w;
          const uint8_t *sp = a.s_ptr + static_cast<size_t>(e) * exp_s + static_cast<size_t>(nt) * tile_s;

          esimd::simd<float, 64> C(0.0f);
          for (int grp = 0; grp < a.ng; grp += 2) {
            const int koff = grp * 16;
            esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
            esimd::simd<uint8_t, 32> sc2 = wload<uint8_t, 32, StreamL2>(sp + grp * 16);
            esimd::simd<bf16, 32> a0 = esimd::block_load<bf16, 32>(xr0 + koff);
            esimd::simd<bf16, 32> a1 = esimd::block_load<bf16, 32>(xr1 + koff);
            esimd::simd<bf16, 32> a2 = esimd::block_load<bf16, 32>(xr2 + koff);
            esimd::simd<bf16, 32> a3 = esimd::block_load<bf16, 32>(xr3 + koff);
            esimd::simd<bf16, 64> A0, A1;
            A0.select<16, 1>(0) = a0.select<16, 1>(0); A0.select<16, 1>(16) = a1.select<16, 1>(0);
            A0.select<16, 1>(32) = a2.select<16, 1>(0); A0.select<16, 1>(48) = a3.select<16, 1>(0);
            A1.select<16, 1>(0) = a0.select<16, 1>(16); A1.select<16, 1>(16) = a1.select<16, 1>(16);
            A1.select<16, 1>(32) = a2.select<16, 1>(16); A1.select<16, 1>(48) = a3.select<16, 1>(16);
            C += xmx::dpas<8, 4, float, float, bf16, bf16>(
                     esimd::simd<float, 64>(0.0f), widen_e2m1_256(raw2.select<128, 1>(0)), A0) *
                 esimd_fp8_e4m3_16(sc2.select<16, 1>(0)).replicate_w<4, 16>(0);
            C += xmx::dpas<8, 4, float, float, bf16, bf16>(
                     esimd::simd<float, 64>(0.0f), widen_e2m1_256(raw2.select<128, 1>(128)), A1) *
                 esimd_fp8_e4m3_16(sc2.select<16, 1>(16)).replicate_w<4, 16>(0);
          }

          auto emit = [&](int rk, esimd::simd<float, 16> row) SYCL_ESIMD_FUNCTION {
            if constexpr (IsUp) {
              bf16 *ob = static_cast<bf16 *>(a.out_buf);
              esimd::block_store<bf16, 16>(ob + static_cast<size_t>(rk) * a.out_dim + nt * 16,
                                           esimd_relu2_16(row * gscale));
            } else {
              float *of = static_cast<float *>(a.out_buf);
              esimd::block_store<float, 16>(of + static_cast<size_t>(rk) * a.out_dim + nt * 16,
                                            row * (a.topk_w[rk] * gscale));
            }
          };
          emit(rk0, C.select<16, 1>(0).read());
          if (cnt > 1) emit(rk1, C.select<16, 1>(16).read());
          if (cnt > 2) emit(rk2, C.select<16, 1>(32).read());
          if (cnt > 3) emit(rk3, C.select<16, 1>(48).read());
        });
  });
}

template <bool IsUp, bool StreamL2>
sycl::event launch_nvfp4_binned_m8(sycl::queue &q, const Nvfp4VerifyArgs &a, int max_tasks) {
  const size_t tile_w = static_cast<size_t>(a.ng) * 128;
  const size_t tile_s = static_cast<size_t>(a.ng) * 16;
  const size_t exp_w = static_cast<size_t>(a.n_tiles) * tile_w;
  const size_t exp_s = static_cast<size_t>(a.n_tiles) * tile_s;
  constexpr size_t kWG = 16;
  const size_t total = static_cast<size_t>(max_tasks) * static_cast<size_t>(a.n_tiles);
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for<Nvfp4BinnedM8K<IsUp, StreamL2>>(
        sycl::nd_range<1>(gsize, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t gid = it.get_global_linear_id();
          if (gid >= total) return;
          const int tid = static_cast<int>(gid / a.n_tiles);
          const int nt = static_cast<int>(gid % a.n_tiles);
          if (tid >= a.n_tasks_ptr[0]) return;
          const int e = a.t_e[tid];
          const int cnt = a.t_cnt[tid];
          if (e < 0 || e >= a.n_local || cnt <= 0) return;
          const int beg = a.t_beg[tid];
          const float gscale = a.amax_ptr[e] * kNvfp4InvDenom;

          int rks[16], r_in[16];
          const int rk0 = a.bin_rk[beg];
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            const int rk = (m < cnt) ? a.bin_rk[beg + m] : rk0;
            rks[m] = rk;
            r_in[m] = IsUp ? (rk / a.topk) : rk;
          }

          const uint8_t *wp = a.w_ptr + static_cast<size_t>(e) * exp_w + static_cast<size_t>(nt) * tile_w;
          const uint8_t *sp = a.s_ptr + static_cast<size_t>(e) * exp_s + static_cast<size_t>(nt) * tile_s;
          const bool two_chunks = (cnt > 8);
          esimd::simd<float, 128> C0(0.0f), C1(0.0f);

          for (int grp = 0; grp < a.ng; grp += 2) {
            const int koff = grp * 16;
            esimd::simd<uint8_t, 256> raw2 = wload<uint8_t, 256, StreamL2>(wp + grp * 128);
            esimd::simd<uint8_t, 32> sc2 = wload<uint8_t, 32, StreamL2>(sp + grp * 16);
            esimd::simd<bf16, 256> B0 = widen_e2m1_256(raw2.select<128, 1>(0));
            esimd::simd<bf16, 256> B1 = widen_e2m1_256(raw2.select<128, 1>(128));
            esimd::simd<float, 128> sc0 = esimd_fp8_e4m3_16(sc2.select<16, 1>(0)).replicate_w<8, 16>(0);
            esimd::simd<float, 128> sc1 = esimd_fp8_e4m3_16(sc2.select<16, 1>(16)).replicate_w<8, 16>(0);
            esimd::simd<bf16, 128> A00, A01;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              esimd::simd<bf16, 32> av = esimd::block_load<bf16, 32>(a.in_buf + static_cast<size_t>(r_in[m]) * a.k_dim + koff);
              A00.select<16, 1>(m * 16) = av.select<16, 1>(0);
              A01.select<16, 1>(m * 16) = av.select<16, 1>(16);
            }
            C0 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B0, A00) * sc0;
            C0 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B1, A01) * sc1;
            if (two_chunks) {
              esimd::simd<bf16, 128> A10, A11;
#pragma unroll
              for (int m = 0; m < 8; ++m) {
                esimd::simd<bf16, 32> av = esimd::block_load<bf16, 32>(a.in_buf + static_cast<size_t>(r_in[8 + m]) * a.k_dim + koff);
                A10.select<16, 1>(m * 16) = av.select<16, 1>(0);
                A11.select<16, 1>(m * 16) = av.select<16, 1>(16);
              }
              C1 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B0, A10) * sc0;
              C1 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B1, A11) * sc1;
            }
          }

          const int lim0 = (cnt < 8) ? cnt : 8;
          if constexpr (IsUp) {
            bf16 *ob = static_cast<bf16 *>(a.out_buf);
            for (int m = 0; m < lim0; ++m) {
              esimd::simd<float, 16> row = C0.select<16, 1>(m * 16).read() * gscale;
              esimd::block_store<bf16, 16>(ob + static_cast<size_t>(rks[m]) * a.out_dim + nt * 16, esimd_relu2_16(row));
            }
            if (two_chunks) {
              for (int m = 8; m < cnt; ++m) {
                esimd::simd<float, 16> row = C1.select<16, 1>((m - 8) * 16).read() * gscale;
                esimd::block_store<bf16, 16>(ob + static_cast<size_t>(rks[m]) * a.out_dim + nt * 16, esimd_relu2_16(row));
              }
            }
          } else {
            float *of = static_cast<float *>(a.out_buf);
            for (int m = 0; m < lim0; ++m) {
              const int rk = rks[m];
              const float s = a.topk_w[rk] * gscale;
              esimd::block_store<float, 16>(of + static_cast<size_t>(rk) * a.out_dim + nt * 16,
                                            C0.select<16, 1>(m * 16).read() * s);
            }
            if (two_chunks) {
              for (int m = 8; m < cnt; ++m) {
                const int rk = rks[m];
                const float s = a.topk_w[rk] * gscale;
                esimd::block_store<float, 16>(of + static_cast<size_t>(rk) * a.out_dim + nt * 16,
                                              C1.select<16, 1>((m - 8) * 16).read() * s);
              }
            }
          }
        });
  });
}

// ---- NVFP4 BATCHED XMX PREFILL KERNEL (rows > 8, pure dpas<8,8>) ----

template <bool IsUp>
sycl::event launch_nvfp4_xmx(sycl::queue &q, const bf16 *in_buf, const float *topk_w,
                             const uint8_t *w_ptr, const uint8_t *s_ptr, const float *amax_ptr,
                             bf16 *out_buf, const MoeScratch &sc,
                             int max_tasks, int out_dim, int k_dim, int topk) {
  const int ng = k_dim / 16;
  const int n_tiles = out_dim / 16;
  const size_t tile_w = static_cast<size_t>(ng) * 128;
  const size_t tile_s = static_cast<size_t>(ng) * 16;
  const size_t exp_w = static_cast<size_t>(n_tiles) * tile_w;
  const size_t exp_s = static_cast<size_t>(n_tiles) * tile_s;

  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;

  constexpr int kWG = 16;
  const size_t total = static_cast<size_t>(max_tasks) * n_tiles;
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t gid = it.get_global_linear_id();
      const int tid = static_cast<int>(gid / n_tiles);
      const int nt = static_cast<int>(gid % n_tiles);
      if (tid >= n_tasks_ptr[0]) return;
      const int e = t_e[tid];
      if (e < 0 || e >= 128) return;
      const int beg = t_beg[tid];
      const int cnt = t_cnt[tid];
      const float gscale = amax_ptr[e] * kNvfp4InvDenom;

      int rks[16], r_in[16];
      const int rk0 = bin_rk[beg];
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const int rk = (m < cnt) ? bin_rk[beg + m] : rk0;
        rks[m] = rk;
        r_in[m] = IsUp ? (rk / topk) : rk;
      }

      const uint8_t *wp = w_ptr + static_cast<size_t>(e) * exp_w + static_cast<size_t>(nt) * tile_w;
      const uint8_t *sp = s_ptr + static_cast<size_t>(e) * exp_s + static_cast<size_t>(nt) * tile_s;
      const bool two_chunks = (cnt > 8);
      esimd::simd<float, 128> C0(0.0f), C1(0.0f);

      for (int grp = 0; grp < ng; grp += 2) {
        const int koff = grp * 16;
        esimd::simd<uint8_t, 256> raw2 = esimd::block_load<uint8_t, 256>(wp + grp * 128);
        esimd::simd<uint8_t, 32> sc2 = esimd::block_load<uint8_t, 32>(sp + grp * 16);
        esimd::simd<bf16, 256> B0 = widen_e2m1_256(raw2.select<128, 1>(0));
        esimd::simd<bf16, 256> B1 = widen_e2m1_256(raw2.select<128, 1>(128));
        esimd::simd<float, 128> sc0 = esimd_fp8_e4m3_16(sc2.select<16, 1>(0)).replicate_w<8, 16>(0);
        esimd::simd<float, 128> sc1 = esimd_fp8_e4m3_16(sc2.select<16, 1>(16)).replicate_w<8, 16>(0);
        esimd::simd<bf16, 128> A00, A01;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
          esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(in_buf + static_cast<size_t>(r_in[m]) * k_dim + koff);
          A00.select<16, 1>(m * 16) = a.select<16, 1>(0);
          A01.select<16, 1>(m * 16) = a.select<16, 1>(16);
        }
        C0 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B0, A00) * sc0;
        C0 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B1, A01) * sc1;
        if (two_chunks) {
          esimd::simd<bf16, 128> A10, A11;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(in_buf + static_cast<size_t>(r_in[8 + m]) * k_dim + koff);
            A10.select<16, 1>(m * 16) = a.select<16, 1>(0);
            A11.select<16, 1>(m * 16) = a.select<16, 1>(16);
          }
          C1 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B0, A10) * sc0;
          C1 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B1, A11) * sc1;
        }
      }

      const int lim0 = (cnt < 8) ? cnt : 8;
      if constexpr (IsUp) {
        for (int m = 0; m < lim0; ++m) {
          esimd::simd<float, 16> row = C0.select<16, 1>(m * 16).read() * gscale;
          esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd_relu2_16(row));
        }
        if (two_chunks) {
          for (int m = 8; m < cnt; ++m) {
            esimd::simd<float, 16> row = C1.select<16, 1>((m - 8) * 16).read() * gscale;
            esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd_relu2_16(row));
          }
        }
      } else {
        for (int m = 0; m < lim0; ++m) {
          const float s = topk_w[rks[m]] * gscale;
          esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16,
                                       esimd::convert<bf16>(C0.select<16, 1>(m * 16).read() * s));
        }
        if (two_chunks) {
          for (int m = 8; m < cnt; ++m) {
            const float s = topk_w[rks[m]] * gscale;
            esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16,
                                         esimd::convert<bf16>(C1.select<16, 1>((m - 8) * 16).read() * s));
          }
        }
      }
    });
  });
}

// ---- SOA-16 BF16-XOR IQ3_S / IQ2_S 2-MATRIX ReLU^2 KERNELS (Tier 2 B50 & Tier 3 B580!) ----

SYCL_ESIMD_FUNCTION inline void pack4_iq_bf16_xor(esimd::simd<uint32_t, 128> &Bu32, int kpair0,
                                                  esimd::simd<uint64_t, 16> g64,
                                                  esimd::simd<uint32_t, 16> sg, int sbit) {
  auto gv = g64.bit_cast_view<uint32_t>();
  const esimd::simd<uint32_t, 16> lo = gv.select<16, 2>(0).read();
  const esimd::simd<uint32_t, 16> hi = gv.select<16, 2>(1).read();
  const esimd::simd<uint32_t, 16> s = (sbit == 0) ? sg : (sg >> 4);
  const esimd::simd<uint32_t, 16> m0 = ((s & 1u) << 15) | ((s & 2u) << 30);
  const esimd::simd<uint32_t, 16> m1 = ((s & 4u) << 13) | ((s & 8u) << 28);
  Bu32.select<16, 1>((kpair0 + 0) * 16) = lo ^ m0;
  Bu32.select<16, 1>((kpair0 + 1) * 16) = hi ^ m1;
}

template <int IqFmt>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 256> decode_iq_half_b(
    int hh, const esimd::simd<uint32_t, 16> &qhb, esimd::simd<uint16_t, 32> &sg_ib,
    const uint64_t *grid3_bf16, const uint64_t *grid2_bf16,
    esimd::simd<uint16_t, (IqFmt == 4 ? 64 : 32)> &qs_ib) {
  esimd::simd<uint32_t, 128> Bu32;
  const int l0 = 2 * hh;
  const int l1 = 2 * hh + 1;
  const esimd::simd<uint32_t, 16> sgw(sg_ib.select<16, 1>(hh * 16).read());
  const esimd::simd<uint32_t, 16> sg0 = sgw & 0xffu;
  const esimd::simd<uint32_t, 16> sg1 = sgw >> 8;
  if constexpr (IqFmt == 4) {
    const esimd::simd<uint32_t, 16> qw0(qs_ib.template select<16, 1>((hh * 2 + 0) * 16).read());
    const esimd::simd<uint32_t, 16> qw1(qs_ib.template select<16, 1>((hh * 2 + 1) * 16).read());
    const esimd::simd<uint32_t, 16> i0a = (qw0 & 0xffu) | ((qhb << (8 - 2 * l0)) & 256u);
    const esimd::simd<uint32_t, 16> i0b = (qw0 >> 8) | ((qhb << (7 - 2 * l0)) & 256u);
    const esimd::simd<uint32_t, 16> i1a = (qw1 & 0xffu) | ((qhb << (8 - 2 * l1)) & 256u);
    const esimd::simd<uint32_t, 16> i1b = (qw1 >> 8) | ((qhb << (7 - 2 * l1)) & 256u);
    pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid3_bf16, i0a * 8u), sg0, 0);
    pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid3_bf16, i0b * 8u), sg0, 4);
    pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid3_bf16, i1a * 8u), sg1, 0);
    pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid3_bf16, i1b * 8u), sg1, 4);
  } else {
    const esimd::simd<uint32_t, 16> qw(qs_ib.template select<16, 1>(hh * 16).read());
    const esimd::simd<uint32_t, 16> i0 = (qw & 0xffu) | ((qhb << (8 - 2 * l0)) & 0x300u);
    const esimd::simd<uint32_t, 16> i1 = (qw >> 8) | ((qhb << (8 - 2 * l1)) & 0x300u);
    const esimd::simd<uint32_t, 16> o0 = i0 * 16u;
    const esimd::simd<uint32_t, 16> o1 = i1 * 16u;
    pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid2_bf16, o0), sg0, 0);
    pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid2_bf16, o0 + 8u), sg0, 4);
    pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid2_bf16, o1), sg1, 0);
    pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid2_bf16, o1 + 8u), sg1, 4);
  }
  return Bu32.bit_cast_view<bf16>().read();
}

template <int IqFmt, bool StreamL2>
SYCL_ESIMD_FUNCTION inline void accum_sb_m1(
    esimd::simd<float, 16> &C, const uint16_t *sb_ptr, int b, int ib_lim,
    const bf16 *a_row, const uint64_t *grid3_bf16, const uint64_t *grid2_bf16) {
  const esimd::simd<float, 16> d_vec =
      esimd::convert<float>(wload<sycl::half, 16, StreamL2>(reinterpret_cast<const sycl::half *>(sb_ptr)));
  esimd::simd<uint16_t, 64> qh_all = wload<uint16_t, 64, StreamL2>(sb_ptr + 33 * 16);
  esimd::simd<uint16_t, (IqFmt == 4 ? 32 : 64)> sc_all =
      wload<uint16_t, (IqFmt == 4 ? 32 : 64), StreamL2>(sb_ptr + (IqFmt == 4 ? 53 : 37) * 16);
  for (int ib = 0; ib < ib_lim; ++ib) {
    const esimd::simd<uint32_t, 16> qh16(qh_all.select<16, 1>((ib >> 1) * 16).read());
    const esimd::simd<uint32_t, 16> qhb = (ib & 1) ? (qh16 >> 8) : (qh16 & 0xffu);
    esimd::simd<float, 16> db0, db1;
    if constexpr (IqFmt == 4) {
      const esimd::simd<uint32_t, 16> sc_w(
          (ib < 4) ? sc_all.template select<16, 1>(0).read() : sc_all.template select<16, 1>(16).read());
      db0 = d_vec * (esimd::convert<float>((sc_w >> (4 * (ib & 3))) & 0xfu) * 2.0f + 1.0f);
      db1 = db0;
    } else {
      const esimd::simd<uint32_t, 16> sc16(sc_all.template select<16, 1>((ib >> 1) * 16).read());
      const esimd::simd<uint32_t, 16> sc = (ib & 1) ? (sc16 >> 8) : (sc16 & 0xffu);
      db0 = d_vec * (esimd::convert<float>(sc & 0xfu) + 0.5f) * 0.25f;
      db1 = d_vec * (esimd::convert<float>(sc >> 4) + 0.5f) * 0.25f;
    }
    esimd::simd<uint16_t, (IqFmt == 4 ? 64 : 32)> qs_ib =
        wload<uint16_t, (IqFmt == 4 ? 64 : 32), StreamL2>(sb_ptr + (1 + ib * (IqFmt == 4 ? 4 : 2)) * 16);
    esimd::simd<uint16_t, 32> sg_ib =
        wload<uint16_t, 32, StreamL2>(sb_ptr + ((IqFmt == 4 ? 37 : 17) + ib * 2) * 16);
    esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(a_row + b * 256 + ib * 32);
    esimd::simd<bf16, 256> B0 = decode_iq_half_b<IqFmt>(0, qhb, sg_ib, grid3_bf16, grid2_bf16, qs_ib);
    C += xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), B0, a32.select<16, 1>(0).read()) * db0;
    esimd::simd<bf16, 256> B1 = decode_iq_half_b<IqFmt>(1, qhb, sg_ib, grid3_bf16, grid2_bf16, qs_ib);
    C += xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), B1, a32.select<16, 1>(16).read()) * db1;
  }
}


template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void accum_sb_iq2xxs_m1(
    esimd::simd<float, 16> &C, const uint16_t *sb_ptr, int b, int ib_lim,
    const bf16 *a_row, const uint64_t *grid2xxs_bf16, const uint8_t *signs_u8) {
  const esimd::simd<float, 16> d_vec =
      esimd::convert<float>(wload<sycl::half, 16, StreamL2>(reinterpret_cast<const sycl::half *>(sb_ptr)));
  for (int ib = 0; ib < ib_lim; ++ib) {
    // 8 bytes per subblock = 4 uint16 rows: rows 0..1 = q[0..3], rows 2..3 = a1 (u32)
    const uint16_t *qp = sb_ptr + (1 + ib * 4) * 16;
    const esimd::simd<uint32_t, 16> q01(wload<uint16_t, 16, StreamL2>(qp + 0));
    const esimd::simd<uint32_t, 16> q23(wload<uint16_t, 16, StreamL2>(qp + 16));
    const esimd::simd<uint32_t, 16> s01(wload<uint16_t, 16, StreamL2>(qp + 32));
    const esimd::simd<uint32_t, 16> s23(wload<uint16_t, 16, StreamL2>(qp + 48));
    const esimd::simd<uint32_t, 16> a1 = s01 | (s23 << 16);
    const esimd::simd<float, 16> db = d_vec * (esimd::convert<float>(a1 >> 28) + 0.5f) * 0.25f;
    esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(a_row + b * 256 + ib * 32);

    // Half 0 (l=0,1 -> dims 0..15)
    {
      esimd::simd<uint32_t, 128> Bu32;
      const esimd::simd<uint32_t, 16> i0 = q01 & 0xffu;
      const esimd::simd<uint32_t, 16> i1 = q01 >> 8;
      const esimd::simd<uint32_t, 16> sg0 = esimd::gather<uint8_t, 16>(signs_u8, a1 & 127u);
      const esimd::simd<uint32_t, 16> sg1 = esimd::gather<uint8_t, 16>(signs_u8, (a1 >> 7) & 127u);
      pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid2xxs_bf16, i0 * 16u), sg0, 0);
      pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid2xxs_bf16, i0 * 16u + 8u), sg0, 4);
      pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid2xxs_bf16, i1 * 16u), sg1, 0);
      pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid2xxs_bf16, i1 * 16u + 8u), sg1, 4);
      C += xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), Bu32.bit_cast_view<bf16>().read(), a32.select<16, 1>(0).read()) * db;
    }
    // Half 1 (l=2,3 -> dims 16..31)
    {
      esimd::simd<uint32_t, 128> Bu32;
      const esimd::simd<uint32_t, 16> i2 = q23 & 0xffu;
      const esimd::simd<uint32_t, 16> i3 = q23 >> 8;
      const esimd::simd<uint32_t, 16> sg2 = esimd::gather<uint8_t, 16>(signs_u8, (a1 >> 14) & 127u);
      const esimd::simd<uint32_t, 16> sg3 = esimd::gather<uint8_t, 16>(signs_u8, (a1 >> 21) & 127u);
      pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid2xxs_bf16, i2 * 16u), sg2, 0);
      pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid2xxs_bf16, i2 * 16u + 8u), sg2, 4);
      pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid2xxs_bf16, i3 * 16u), sg3, 0);
      pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid2xxs_bf16, i3 * 16u + 8u), sg3, 4);
      C += xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), Bu32.bit_cast_view<bf16>().read(), a32.select<16, 1>(16).read()) * db;
    }
  }
}

template <bool StreamL2>
SYCL_ESIMD_FUNCTION inline void accum_sb_iq2xs_m1(
    esimd::simd<float, 16> &C, const uint16_t *sb_ptr, int b, int ib_lim,
    const bf16 *a_row, const uint64_t *grid2xs_bf16, const uint8_t *signs_u8) {
  const esimd::simd<float, 16> d_vec =
      esimd::convert<float>(wload<sycl::half, 16, StreamL2>(reinterpret_cast<const sycl::half *>(sb_ptr)));
  for (int ib = 0; ib < ib_lim; ++ib) {
    const esimd::simd<uint32_t, 16> sc_u16(wload<uint16_t, 16, StreamL2>(sb_ptr + (33 + (ib >> 1)) * 16));
    const esimd::simd<uint32_t, 16> sc_b = (ib & 1) ? (sc_u16 >> 8) : (sc_u16 & 0xffu);
    const esimd::simd<float, 16> db0 = d_vec * (esimd::convert<float>(sc_b & 0xfu) + 0.5f) * 0.25f;
    const esimd::simd<float, 16> db1 = d_vec * (esimd::convert<float>(sc_b >> 4) + 0.5f) * 0.25f;
    const uint16_t *qp = sb_ptr + (1 + ib * 4) * 16;
    const esimd::simd<uint32_t, 16> q0(wload<uint16_t, 16, StreamL2>(qp + 0));
    const esimd::simd<uint32_t, 16> q1(wload<uint16_t, 16, StreamL2>(qp + 16));
    const esimd::simd<uint32_t, 16> q2(wload<uint16_t, 16, StreamL2>(qp + 32));
    const esimd::simd<uint32_t, 16> q3(wload<uint16_t, 16, StreamL2>(qp + 48));
    esimd::simd<bf16, 32> a32 = esimd::block_load<bf16, 32>(a_row + b * 256 + ib * 32);

    {
      esimd::simd<uint32_t, 128> Bu32;
      const esimd::simd<uint32_t, 16> i0 = q0 & 511u, i1 = q1 & 511u;
      const esimd::simd<uint32_t, 16> sg0 = esimd::gather<uint8_t, 16>(signs_u8, q0 >> 9);
      const esimd::simd<uint32_t, 16> sg1 = esimd::gather<uint8_t, 16>(signs_u8, q1 >> 9);
      pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid2xs_bf16, i0 * 16u), sg0, 0);
      pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid2xs_bf16, i0 * 16u + 8u), sg0, 4);
      pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid2xs_bf16, i1 * 16u), sg1, 0);
      pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid2xs_bf16, i1 * 16u + 8u), sg1, 4);
      C += xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), Bu32.bit_cast_view<bf16>().read(), a32.select<16, 1>(0).read()) * db0;
    }
    {
      esimd::simd<uint32_t, 128> Bu32;
      const esimd::simd<uint32_t, 16> i2 = q2 & 511u, i3 = q3 & 511u;
      const esimd::simd<uint32_t, 16> sg2 = esimd::gather<uint8_t, 16>(signs_u8, q2 >> 9);
      const esimd::simd<uint32_t, 16> sg3 = esimd::gather<uint8_t, 16>(signs_u8, q3 >> 9);
      pack4_iq_bf16_xor(Bu32, 0, esimd::gather<uint64_t, 16>(grid2xs_bf16, i2 * 16u), sg2, 0);
      pack4_iq_bf16_xor(Bu32, 2, esimd::gather<uint64_t, 16>(grid2xs_bf16, i2 * 16u + 8u), sg2, 4);
      pack4_iq_bf16_xor(Bu32, 4, esimd::gather<uint64_t, 16>(grid2xs_bf16, i3 * 16u), sg3, 0);
      pack4_iq_bf16_xor(Bu32, 6, esimd::gather<uint64_t, 16>(grid2xs_bf16, i3 * 16u + 8u), sg3, 4);
      C += xmx::dpas<8, 1, float, float, bf16, bf16>(esimd::simd<float, 16>(0.0f), Bu32.bit_cast_view<bf16>().read(), a32.select<16, 1>(16).read()) * db1;
    }
  }
}

template <int IqFmt, bool StreamL2>
sycl::event launch_iq_up_dec(sycl::queue &q, const bf16 *x, const int32_t *topk_ids,
                             const uint8_t *up_iq, const uint64_t *grid_d, const uint8_t *signs_u8,
                             bf16 *act_buf, int rows, int hidden, int inter, int topk, int e_beg, int e_end) {
  constexpr int kU16 = (IqFmt == 4) ? 55 : ((IqFmt == 3) ? 41 : ((IqFmt == 1) ? 37 : 33));
  constexpr size_t kSbStrideU16 = static_cast<size_t>(kU16) * 16;
  constexpr int kSplit = 3;
  const int nb = (hidden + 255) / 256;    // 11
  const int n_sb_valid = hidden / 32;     // 84
  const int b_per = (nb + kSplit - 1) / kSplit;
  const int n_tiles = inter / 16;         // 116
  const size_t tile_stride = static_cast<size_t>(nb) * kSbStrideU16;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * tile_stride;
  const size_t n_wgs = static_cast<size_t>(rows) * topk * n_tiles;
  const auto *w16 = reinterpret_cast<const uint16_t *>(up_iq);

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kSplit, kSplit), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init(kSplit * 64);
      const size_t wg = it.get_group(0);
      const int part = static_cast<int>(it.get_local_id(0));
      const int nt = static_cast<int>(wg % n_tiles);
      const int rk = static_cast<int>(wg / n_tiles);
      const int r = rk / topk;
      const int e = topk_ids[rk];

      esimd::simd<float, 16> acc = 0.0f;
      if (e >= e_beg && e < e_end) {
        const int el = e - e_beg;
        const uint16_t *tile_ptr = w16 + static_cast<size_t>(el) * exp_stride + static_cast<size_t>(nt) * tile_stride;
        const bf16 *xr = x + static_cast<size_t>(r) * hidden;
        const int b0 = part * b_per;
        const int b1 = (b0 + b_per < nb) ? (b0 + b_per) : nb;
        for (int b = b0; b < b1; ++b) {
          const int sb0 = b * 8;
          if (sb0 >= n_sb_valid) break;
          const int ib_lim = (sb0 + 8 <= n_sb_valid) ? 8 : (n_sb_valid - sb0);
          if constexpr (IqFmt == 2) {
            accum_sb_iq2xxs_m1<StreamL2>(acc, tile_ptr + static_cast<size_t>(b) * kSbStrideU16, b, ib_lim, xr, grid_d, signs_u8);
          } else if constexpr (IqFmt == 1) {
            accum_sb_iq2xs_m1<StreamL2>(acc, tile_ptr + static_cast<size_t>(b) * kSbStrideU16, b, ib_lim, xr, grid_d, signs_u8);
          } else {
            accum_sb_m1<IqFmt, StreamL2>(acc, tile_ptr + static_cast<size_t>(b) * kSbStrideU16, b, ib_lim, xr, grid_d, grid_d);
          }
        }
      }
      esimd::slm_block_store<float, 16>(static_cast<uint32_t>(part * 64), acc);
      esimd::barrier();
      if (part == 0 && e >= e_beg && e < e_end) {
        esimd::simd<float, 16> tot = acc;
#pragma unroll
        for (int p = 1; p < kSplit; ++p) tot += esimd::slm_block_load<float, 16>(static_cast<uint32_t>(p * 64));
        esimd::block_store<bf16, 16>(act_buf + static_cast<size_t>(rk) * inter + nt * 16, esimd_relu2_16(tot));
      }
    });
  });
}

template <int IqFmt, bool StreamL2>
sycl::event launch_iq_dn_dec(sycl::queue &q, const bf16 *act_buf, const int32_t *topk_ids, const float *topk_w,
                             const uint8_t *dn_iq, const uint64_t *grid_d, const uint8_t *signs_u8,
                             bf16 *out, int rows, int hidden, int inter, int topk, int e_beg, int e_end) {
  constexpr int kU16 = (IqFmt == 4) ? 55 : ((IqFmt == 3) ? 41 : ((IqFmt == 1) ? 37 : 33));
  constexpr size_t kSbStrideU16 = static_cast<size_t>(kU16) * 16;
  constexpr int kWG = 12;  // 6 experts x 2 K-splits
  const int nb = (inter + 255) / 256;   // 8
  const int n_sb_valid = inter / 32;    // 58
  const int b_mid = nb / 2;             // 4
  const int n_tiles = hidden / 16;      // 168
  const size_t tile_stride = static_cast<size_t>(nb) * kSbStrideU16;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * tile_stride;
  const size_t n_wgs = static_cast<size_t>(rows) * n_tiles;
  const auto *w16 = reinterpret_cast<const uint16_t *>(dn_iq);

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWG, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init(kWG * 64);
      const size_t wg = it.get_group(0);
      const int lid = static_cast<int>(it.get_local_id(0));
      const int r = static_cast<int>(wg / n_tiles);
      const int nt = static_cast<int>(wg % n_tiles);
      const int ek = lid >> 1;
      const int part = lid & 1;

      esimd::simd<float, 16> acc = 0.0f;
      if (ek < topk) {
        const int rk = r * topk + ek;
        const int e = topk_ids[rk];
        if (e >= e_beg && e < e_end) {
          const int el = e - e_beg;
          const uint16_t *tile_ptr = w16 + static_cast<size_t>(el) * exp_stride + static_cast<size_t>(nt) * tile_stride;
          const bf16 *ar = act_buf + static_cast<size_t>(rk) * inter;
          const int b0 = (part == 0) ? 0 : b_mid;
          const int b1 = (part == 0) ? b_mid : nb;
          for (int b = b0; b < b1; ++b) {
            const int sb0 = b * 8;
            if (sb0 >= n_sb_valid) break;
            const int ib_lim = (sb0 + 8 <= n_sb_valid) ? 8 : (n_sb_valid - sb0);
            if constexpr (IqFmt == 2) {
              accum_sb_iq2xxs_m1<StreamL2>(acc, tile_ptr + static_cast<size_t>(b) * kSbStrideU16, b, ib_lim, ar, grid_d, signs_u8);
            } else if constexpr (IqFmt == 1) {
              accum_sb_iq2xs_m1<StreamL2>(acc, tile_ptr + static_cast<size_t>(b) * kSbStrideU16, b, ib_lim, ar, grid_d, signs_u8);
            } else {
              accum_sb_m1<IqFmt, StreamL2>(acc, tile_ptr + static_cast<size_t>(b) * kSbStrideU16, b, ib_lim, ar, grid_d, grid_d);
            }
          }
          acc *= topk_w[rk];
        }
      }
      esimd::slm_block_store<float, 16>(static_cast<uint32_t>(lid * 64), acc);
      esimd::barrier();
      if (lid == 0) {
        esimd::simd<float, 16> sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          sum += esimd::slm_block_load<float, 16>(static_cast<uint32_t>((k * 2) * 64)) +
                 esimd::slm_block_load<float, 16>(static_cast<uint32_t>((k * 2 + 1) * 64));
        }
        esimd::block_store<bf16, 16>(out + static_cast<size_t>(r) * hidden + nt * 16, esimd::convert<bf16>(sum));
      }
    });
  });
}

template <int IqFmt, bool IsUp>
sycl::event launch_iq_xmx_m8(sycl::queue &q, const bf16 *in_buf, const float *topk_w,
                             const uint8_t *w_iq, const uint64_t *grid3, const uint64_t *grid2,
                             bf16 *out_buf, const MoeScratch &sc,
                             int max_tasks, int out_dim, int k_valid, int topk) {
  static_assert(IqFmt == 4 || IqFmt == 3, "launch_iq_xmx_m8 supports only IQ3_S(4) and IQ2_S(3)");
  constexpr int kU16 = (IqFmt == 4) ? 55 : 41;
  constexpr size_t kSbStrideU16 = static_cast<size_t>(kU16) * 16;
  const int nb = (k_valid + 255) / 256;
  const int n_sb_valid = k_valid / 32;
  const int n_tiles = out_dim / 16;
  const size_t tile_stride = static_cast<size_t>(nb) * kSbStrideU16;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * tile_stride;
  const auto *w16 = reinterpret_cast<const uint16_t *>(w_iq);

  const int32_t *t_e = sc.task_e;
  const int32_t *t_beg = sc.task_beg;
  const int32_t *t_cnt = sc.task_cnt;
  const int32_t *bin_rk = sc.bin_rk;
  const int32_t *n_tasks_ptr = sc.n_tasks;

  constexpr int kWG = 16;
  const size_t total = static_cast<size_t>(max_tasks) * n_tiles;
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t gid = it.get_global_linear_id();
      const int tid = static_cast<int>(gid / n_tiles);
      const int nt = static_cast<int>(gid % n_tiles);
      if (tid >= n_tasks_ptr[0]) return;
      const int e = t_e[tid];
      if (e < 0 || e >= 128) return;
      const int beg = t_beg[tid];
      const int cnt = t_cnt[tid];
      const uint16_t *tile_ptr = w16 + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(nt) * tile_stride;

      int rks[16], r_in[16];
      const int rk0 = bin_rk[beg];
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const int rk = (m < cnt) ? bin_rk[beg + m] : rk0;
        rks[m] = rk;
        r_in[m] = IsUp ? (rk / topk) : rk;
      }

      const bool two_chunks = (cnt > 8);
      esimd::simd<float, 128> C0(0.0f), C1(0.0f);
      for (int b = 0; b < nb; ++b) {
        const int sb0 = b * 8;
        if (sb0 >= n_sb_valid) break;
        const int ib_lim = (sb0 + 8 <= n_sb_valid) ? 8 : (n_sb_valid - sb0);
        const uint16_t *sb_ptr = tile_ptr + static_cast<size_t>(b) * kSbStrideU16;
        const esimd::simd<float, 16> d_vec =
            esimd::convert<float>(esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(sb_ptr)));
        esimd::simd<uint16_t, 64> qh_all = esimd::block_load<uint16_t, 64>(sb_ptr + 33 * 16);
        esimd::simd<uint16_t, (IqFmt == 4 ? 32 : 64)> sc_all =
            esimd::block_load<uint16_t, (IqFmt == 4 ? 32 : 64)>(sb_ptr + (IqFmt == 4 ? 53 : 37) * 16);
        for (int ib = 0; ib < ib_lim; ++ib) {
          const esimd::simd<uint32_t, 16> qh16(qh_all.select<16, 1>((ib >> 1) * 16).read());
          const esimd::simd<uint32_t, 16> qhb = (ib & 1) ? (qh16 >> 8) : (qh16 & 0xffu);
          esimd::simd<float, 16> db0, db1;
          if constexpr (IqFmt == 4) {
            const esimd::simd<uint32_t, 16> sc_w(
                (ib < 4) ? sc_all.template select<16, 1>(0).read() : sc_all.template select<16, 1>(16).read());
            db0 = d_vec * (esimd::convert<float>((sc_w >> (4 * (ib & 3))) & 0xfu) * 2.0f + 1.0f);
            db1 = db0;
          } else {
            const esimd::simd<uint32_t, 16> sc16(sc_all.template select<16, 1>((ib >> 1) * 16).read());
            const esimd::simd<uint32_t, 16> sc = (ib & 1) ? (sc16 >> 8) : (sc16 & 0xffu);
            db0 = d_vec * (esimd::convert<float>(sc & 0xfu) + 0.5f) * 0.25f;
            db1 = d_vec * (esimd::convert<float>(sc >> 4) + 0.5f) * 0.25f;
          }
          esimd::simd<uint16_t, (IqFmt == 4 ? 64 : 32)> qs_ib =
              esimd::block_load<uint16_t, (IqFmt == 4 ? 64 : 32)>(sb_ptr + (1 + ib * (IqFmt == 4 ? 4 : 2)) * 16);
          esimd::simd<uint16_t, 32> sg_ib =
              esimd::block_load<uint16_t, 32>(sb_ptr + ((IqFmt == 4 ? 37 : 17) + ib * 2) * 16);
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            esimd::simd<bf16, 256> B = decode_iq_half_b<IqFmt>(hh, qhb, sg_ib, grid3, grid2, qs_ib);
            const int k_off = b * 256 + ib * 32 + hh * 16;
            const esimd::simd<float, 128> db_rep = ((hh == 0) ? db0 : db1).replicate_w<8, 16>(0);
            esimd::simd<bf16, 128> A0;
#pragma unroll
            for (int m = 0; m < 8; ++m) A0.select<16, 1>(m * 16) = esimd::block_load<bf16, 16>(in_buf + static_cast<size_t>(r_in[m]) * k_valid + k_off);
            C0 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A0) * db_rep;
            if (two_chunks) {
              esimd::simd<bf16, 128> A1;
#pragma unroll
              for (int m = 0; m < 8; ++m) A1.select<16, 1>(m * 16) = esimd::block_load<bf16, 16>(in_buf + static_cast<size_t>(r_in[8 + m]) * k_valid + k_off);
              C1 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B, A1) * db_rep;
            }
          }
        }
      }

      const int lim0 = (cnt < 8) ? cnt : 8;
      if constexpr (IsUp) {
        for (int m = 0; m < lim0; ++m)
          esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16,
                                       esimd_relu2_16(C0.select<16, 1>(m * 16).read()));
        if (two_chunks)
          for (int m = 8; m < cnt; ++m)
            esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16,
                                         esimd_relu2_16(C1.select<16, 1>((m - 8) * 16).read()));
      } else {
        for (int m = 0; m < lim0; ++m)
          esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16,
                                       esimd::convert<bf16>(C0.select<16, 1>(m * 16).read() * topk_w[rks[m]]));
        if (two_chunks)
          for (int m = 8; m < cnt; ++m)
            esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16,
                                         esimd::convert<bf16>(C1.select<16, 1>((m - 8) * 16).read() * topk_w[rks[m]]));
      }
    });
  });
}


template <bool IsUp>
sycl::event launch_iq2xs_xmx_m8(sycl::queue &q, const bf16 *in_buf, const float *topk_w,
                                const uint8_t *w_iq, const uint64_t *grid2xs, const uint8_t *signs_u8,
                                bf16 *out_buf, const MoeScratch &sc, int max_tasks,
                                int out_dim, int k_valid, int topk) {
  constexpr int kU16 = 37;
  constexpr size_t kSbStrideU16 = static_cast<size_t>(kU16) * 16;
  const int nb = (k_valid + 255) / 256;
  const int n_sb_valid = k_valid / 32;
  const int n_tiles = out_dim / 16;
  const size_t tile_stride = static_cast<size_t>(nb) * kSbStrideU16;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * tile_stride;
  const auto *w16 = reinterpret_cast<const uint16_t *>(w_iq);
  const int32_t *task_e = sc.task_e, *task_beg = sc.task_beg, *task_cnt = sc.task_cnt, *n_tasks_p = sc.n_tasks, *bin_rk = sc.bin_rk;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(max_tasks), static_cast<size_t>(n_tiles)}, {1, 1}),
                   [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
      const int tid = static_cast<int>(it.get_group(0));
      const int nt = static_cast<int>(it.get_group(1));
      if (tid >= n_tasks_p[0]) return;
      const int e = task_e[tid], beg = task_beg[tid], cnt = task_cnt[tid];
      const uint16_t *tile_ptr = w16 + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(nt) * tile_stride;
      int rks[16], r_in[16];
      const int rk0 = bin_rk[beg];
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const int rk = (m < cnt) ? bin_rk[beg + m] : rk0;
        rks[m] = rk;
        r_in[m] = IsUp ? (rk / topk) : rk;
      }
      const bool two_chunks = (cnt > 8);
      esimd::simd<float, 128> C0(0.0f), C1(0.0f);
      for (int b = 0; b < nb; ++b) {
        const int sb0 = b * 8;
        if (sb0 >= n_sb_valid) break;
        const int ib_lim = (sb0 + 8 <= n_sb_valid) ? 8 : (n_sb_valid - sb0);
        const uint16_t *sb_ptr = tile_ptr + static_cast<size_t>(b) * kSbStrideU16;
        const esimd::simd<float, 16> d_vec = esimd::convert<float>(esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(sb_ptr)));
        for (int ib = 0; ib < ib_lim; ++ib) {
          const esimd::simd<uint32_t, 16> sc_u16(esimd::block_load<uint16_t, 16>(sb_ptr + (33 + (ib >> 1)) * 16));
          const esimd::simd<uint32_t, 16> sc_b = (ib & 1) ? (sc_u16 >> 8) : (sc_u16 & 0xffu);
          const esimd::simd<float, 128> db0_rep = (d_vec * (esimd::convert<float>(sc_b & 0xfu) + 0.5f) * 0.25f).replicate_w<8, 16>(0);
          const esimd::simd<float, 128> db1_rep = (d_vec * (esimd::convert<float>(sc_b >> 4) + 0.5f) * 0.25f).replicate_w<8, 16>(0);
          const uint16_t *qp = sb_ptr + (1 + ib * 4) * 16;
          const esimd::simd<uint32_t, 16> q0(esimd::block_load<uint16_t, 16>(qp + 0));
          const esimd::simd<uint32_t, 16> q1(esimd::block_load<uint16_t, 16>(qp + 16));
          const esimd::simd<uint32_t, 16> q2(esimd::block_load<uint16_t, 16>(qp + 32));
          const esimd::simd<uint32_t, 16> q3(esimd::block_load<uint16_t, 16>(qp + 48));
          esimd::simd<uint32_t, 128> Bu0, Bu1;
          {
            const esimd::simd<uint32_t, 16> i0 = q0 & 511u, i1 = q1 & 511u;
            const esimd::simd<uint32_t, 16> sg0 = esimd::gather<uint8_t, 16>(signs_u8, q0 >> 9);
            const esimd::simd<uint32_t, 16> sg1 = esimd::gather<uint8_t, 16>(signs_u8, q1 >> 9);
            pack4_iq_bf16_xor(Bu0, 0, esimd::gather<uint64_t, 16>(grid2xs, i0 * 16u), sg0, 0);
            pack4_iq_bf16_xor(Bu0, 2, esimd::gather<uint64_t, 16>(grid2xs, i0 * 16u + 8u), sg0, 4);
            pack4_iq_bf16_xor(Bu0, 4, esimd::gather<uint64_t, 16>(grid2xs, i1 * 16u), sg1, 0);
            pack4_iq_bf16_xor(Bu0, 6, esimd::gather<uint64_t, 16>(grid2xs, i1 * 16u + 8u), sg1, 4);
          }
          {
            const esimd::simd<uint32_t, 16> i2 = q2 & 511u, i3 = q3 & 511u;
            const esimd::simd<uint32_t, 16> sg2 = esimd::gather<uint8_t, 16>(signs_u8, q2 >> 9);
            const esimd::simd<uint32_t, 16> sg3 = esimd::gather<uint8_t, 16>(signs_u8, q3 >> 9);
            pack4_iq_bf16_xor(Bu1, 0, esimd::gather<uint64_t, 16>(grid2xs, i2 * 16u), sg2, 0);
            pack4_iq_bf16_xor(Bu1, 2, esimd::gather<uint64_t, 16>(grid2xs, i2 * 16u + 8u), sg2, 4);
            pack4_iq_bf16_xor(Bu1, 4, esimd::gather<uint64_t, 16>(grid2xs, i3 * 16u), sg3, 0);
            pack4_iq_bf16_xor(Bu1, 6, esimd::gather<uint64_t, 16>(grid2xs, i3 * 16u + 8u), sg3, 4);
          }
          esimd::simd<bf16, 256> B0 = Bu0.bit_cast_view<bf16>().read();
          esimd::simd<bf16, 256> B1 = Bu1.bit_cast_view<bf16>().read();
          const int koff = b * 256 + ib * 32;
          esimd::simd<bf16, 128> A00, A01;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(in_buf + static_cast<size_t>(r_in[m]) * k_valid + koff);
            A00.select<16, 1>(m * 16) = a.select<16, 1>(0);
            A01.select<16, 1>(m * 16) = a.select<16, 1>(16);
          }
          C0 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B0, A00) * db0_rep +
                xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B1, A01) * db1_rep;
          if (two_chunks) {
            esimd::simd<bf16, 128> A10, A11;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(in_buf + static_cast<size_t>(r_in[8 + m]) * k_valid + koff);
              A10.select<16, 1>(m * 16) = a.select<16, 1>(0);
              A11.select<16, 1>(m * 16) = a.select<16, 1>(16);
            }
            C1 += xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B0, A10) * db0_rep +
                  xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B1, A11) * db1_rep;
          }
        }
      }
      const int lim0 = (cnt < 8) ? cnt : 8;
      if constexpr (IsUp) {
        for (int m = 0; m < lim0; ++m)
          esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd_relu2_16(C0.select<16, 1>(m * 16).read()));
        if (two_chunks)
          for (int m = 8; m < cnt; ++m)
            esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd_relu2_16(C1.select<16, 1>((m - 8) * 16).read()));
      } else {
        for (int m = 0; m < lim0; ++m) {
          const float w = topk_w[rks[m]];
          esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd::convert<bf16>(C0.select<16, 1>(m * 16).read() * w));
        }
        if (two_chunks) {
          for (int m = 8; m < cnt; ++m) {
            const float w = topk_w[rks[m]];
            esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd::convert<bf16>(C1.select<16, 1>((m - 8) * 16).read() * w));
          }
        }
      }
    });
  });
}

template <bool IsUp>
sycl::event launch_iq2xxs_xmx_m8(sycl::queue &q, const bf16 *in_buf, const float *topk_w,
                                 const uint8_t *w_iq, const uint64_t *grid2xxs, const uint8_t *signs_u8,
                                 bf16 *out_buf, const MoeScratch &sc,
                                 int max_tasks, int out_dim, int k_valid, int topk) {
  constexpr size_t kSbStrideU16 = 33u * 16u;
  const int nb = (k_valid + 255) / 256;
  const int n_sb_valid = k_valid / 32;
  const int n_tiles = out_dim / 16;
  const size_t tile_stride = static_cast<size_t>(nb) * kSbStrideU16;
  const size_t exp_stride = static_cast<size_t>(n_tiles) * tile_stride;
  const auto *w16 = reinterpret_cast<const uint16_t *>(w_iq);
  const int32_t *t_e = sc.task_e, *t_beg = sc.task_beg, *t_cnt = sc.task_cnt, *bin_rk = sc.bin_rk, *n_tasks_ptr = sc.n_tasks;
  constexpr int kWG = 16;
  const size_t gsize = ((static_cast<size_t>(max_tasks) * n_tiles + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      const size_t gid = it.get_global_linear_id();
      const int tid = static_cast<int>(gid / n_tiles);
      const int nt = static_cast<int>(gid % n_tiles);
      if (tid >= n_tasks_ptr[0]) return;
      const int e = t_e[tid];
      if (e < 0 || e >= 128) return;
      const int beg = t_beg[tid], cnt = t_cnt[tid];
      const uint16_t *tile_ptr = w16 + static_cast<size_t>(e) * exp_stride + static_cast<size_t>(nt) * tile_stride;
      int rks[16], r_in[16];
      const int rk0 = bin_rk[beg];
#pragma unroll
      for (int m = 0; m < 16; ++m) {
        const int rk = (m < cnt) ? bin_rk[beg + m] : rk0;
        rks[m] = rk;
        r_in[m] = IsUp ? (rk / topk) : rk;
      }
      const bool two_chunks = (cnt > 8);
      esimd::simd<float, 128> C0(0.0f), C1(0.0f);
      for (int b = 0; b < nb; ++b) {
        const int sb0 = b * 8;
        if (sb0 >= n_sb_valid) break;
        const int ib_lim = (sb0 + 8 <= n_sb_valid) ? 8 : (n_sb_valid - sb0);
        const uint16_t *sb_ptr = tile_ptr + static_cast<size_t>(b) * kSbStrideU16;
        const esimd::simd<float, 16> d_vec = esimd::convert<float>(esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(sb_ptr)));
        for (int ib = 0; ib < ib_lim; ++ib) {
          const uint16_t *qp = sb_ptr + (1 + ib * 4) * 16;
          const esimd::simd<uint32_t, 16> q01(esimd::block_load<uint16_t, 16>(qp + 0));
          const esimd::simd<uint32_t, 16> q23(esimd::block_load<uint16_t, 16>(qp + 16));
          const esimd::simd<uint32_t, 16> s01(esimd::block_load<uint16_t, 16>(qp + 32));
          const esimd::simd<uint32_t, 16> s23(esimd::block_load<uint16_t, 16>(qp + 48));
          const esimd::simd<uint32_t, 16> a1 = s01 | (s23 << 16);
          const esimd::simd<float, 128> db_rep = (d_vec * (esimd::convert<float>(a1 >> 28) + 0.5f) * 0.25f).replicate_w<8, 16>(0);
          esimd::simd<uint32_t, 128> Bu0, Bu1;
          {
            const esimd::simd<uint32_t, 16> i0 = q01 & 0xffu, i1 = q01 >> 8;
            const esimd::simd<uint32_t, 16> sg0 = esimd::gather<uint8_t, 16>(signs_u8, a1 & 127u);
            const esimd::simd<uint32_t, 16> sg1 = esimd::gather<uint8_t, 16>(signs_u8, (a1 >> 7) & 127u);
            pack4_iq_bf16_xor(Bu0, 0, esimd::gather<uint64_t, 16>(grid2xxs, i0 * 16u), sg0, 0);
            pack4_iq_bf16_xor(Bu0, 2, esimd::gather<uint64_t, 16>(grid2xxs, i0 * 16u + 8u), sg0, 4);
            pack4_iq_bf16_xor(Bu0, 4, esimd::gather<uint64_t, 16>(grid2xxs, i1 * 16u), sg1, 0);
            pack4_iq_bf16_xor(Bu0, 6, esimd::gather<uint64_t, 16>(grid2xxs, i1 * 16u + 8u), sg1, 4);
          }
          {
            const esimd::simd<uint32_t, 16> i2 = q23 & 0xffu, i3 = q23 >> 8;
            const esimd::simd<uint32_t, 16> sg2 = esimd::gather<uint8_t, 16>(signs_u8, (a1 >> 14) & 127u);
            const esimd::simd<uint32_t, 16> sg3 = esimd::gather<uint8_t, 16>(signs_u8, (a1 >> 21) & 127u);
            pack4_iq_bf16_xor(Bu1, 0, esimd::gather<uint64_t, 16>(grid2xxs, i2 * 16u), sg2, 0);
            pack4_iq_bf16_xor(Bu1, 2, esimd::gather<uint64_t, 16>(grid2xxs, i2 * 16u + 8u), sg2, 4);
            pack4_iq_bf16_xor(Bu1, 4, esimd::gather<uint64_t, 16>(grid2xxs, i3 * 16u), sg3, 0);
            pack4_iq_bf16_xor(Bu1, 6, esimd::gather<uint64_t, 16>(grid2xxs, i3 * 16u + 8u), sg3, 4);
          }
          esimd::simd<bf16, 256> B0 = Bu0.bit_cast_view<bf16>().read();
          esimd::simd<bf16, 256> B1 = Bu1.bit_cast_view<bf16>().read();
          const int koff = b * 256 + ib * 32;
          esimd::simd<bf16, 128> A00, A01;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(in_buf + static_cast<size_t>(r_in[m]) * k_valid + koff);
            A00.select<16, 1>(m * 16) = a.select<16, 1>(0);
            A01.select<16, 1>(m * 16) = a.select<16, 1>(16);
          }
          C0 += (xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B0, A00) +
                 xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B1, A01)) * db_rep;
          if (two_chunks) {
            esimd::simd<bf16, 128> A10, A11;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
              esimd::simd<bf16, 32> a = esimd::block_load<bf16, 32>(in_buf + static_cast<size_t>(r_in[8 + m]) * k_valid + koff);
              A10.select<16, 1>(m * 16) = a.select<16, 1>(0);
              A11.select<16, 1>(m * 16) = a.select<16, 1>(16);
            }
            C1 += (xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B0, A10) +
                   xmx::dpas<8, 8, float, float, bf16, bf16>(esimd::simd<float, 128>(0.0f), B1, A11)) * db_rep;
          }
        }
      }
      const int lim0 = (cnt < 8) ? cnt : 8;
      if constexpr (IsUp) {
        for (int m = 0; m < lim0; ++m)
          esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd_relu2_16(C0.select<16, 1>(m * 16).read()));
        if (two_chunks)
          for (int m = 8; m < cnt; ++m)
            esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd_relu2_16(C1.select<16, 1>((m - 8) * 16).read()));
      } else {
        for (int m = 0; m < lim0; ++m)
          esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd::convert<bf16>(C0.select<16, 1>(m * 16).read() * topk_w[rks[m]]));
        if (two_chunks)
          for (int m = 8; m < cnt; ++m)
            esimd::block_store<bf16, 16>(out_buf + static_cast<size_t>(rks[m]) * out_dim + nt * 16, esimd::convert<bf16>(C1.select<16, 1>((m - 8) * 16).read() * topk_w[rks[m]]));
      }
    });
  });
}

}  // namespace

class NemotronRouterTopk128EsimdK;
class NemotronRouteBin128EsimdK;

sycl::event k_nemotron_router_topk(sycl::queue &q, const float *logits, const float *bias,
                                   int32_t *topk_ids, float *topk_w,
                                   int rows, int n_experts, int topk,
                                   bool norm_topk_prob, float routed_scale) {
  // 128-wide ESIMD fast path: all 128 sigmoids + bias + 6 hardware hmax/hmin in ~35 cycles!
  if (n_experts == 128 && topk > 0 && topk <= 8 && rows > 0) {
    constexpr size_t kWG = 16;
    const size_t g = ((static_cast<size_t>(rows) + kWG - 1) / kWG) * kWG;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<NemotronRouterTopk128EsimdK>(
          sycl::nd_range<1>(g, kWG),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const int r = static_cast<int>(it.get_global_linear_id());
            if (r >= rows) return;
            esimd::simd<float, 128> lr = esimd::block_load<float, 128>(logits + static_cast<size_t>(r) * 128);
            esimd::simd<float, 128> sv = 1.0f / (1.0f + esimd::exp(-lr));
            esimd::simd<float, 128> ch = sv;
            if (bias != nullptr) ch += esimd::block_load<float, 128>(bias);
            const esimd::simd<uint32_t, 128> e_idx(0u, 1u);
            float wsum = 0.0f;
            for (int k = 0; k < topk; ++k) {
              const float best_c = esimd::hmax<float>(ch);
              esimd::simd<uint32_t, 128> cand(128u);
              cand.merge(e_idx, ch == best_c);
              int best_e = static_cast<int>(esimd::hmin<uint32_t>(cand));
              if (best_e >= 128) best_e = 0;
              const float wv = sv[best_e];
              topk_ids[r * topk + k] = best_e;
              topk_w[r * topk + k] = wv;
              wsum += wv;
              ch.merge(-1e30f, e_idx == static_cast<uint32_t>(best_e));
            }
            const float inv = norm_topk_prob ? (routed_scale / (wsum + 1e-20f)) : routed_scale;
            for (int k = 0; k < topk; ++k) {
              topk_w[r * topk + k] *= inv;
            }
          });
    });
  }
  constexpr size_t kWG = 64;
  const size_t g = ((static_cast<size_t>(rows) + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(g, kWG), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_global_linear_id());
      if (r >= rows) return;
      const float *lr = logits + static_cast<size_t>(r) * n_experts;
      float sv[256];
      float ch[256];
      for (int e = 0; e < n_experts; ++e) {
        const float s = 1.0f / (1.0f + sycl::exp(-lr[e]));
        sv[e] = s;
        ch[e] = s + (bias ? bias[e] : 0.0f);
      }
      int idx[16];
      float wt[16];
      float wsum = 0.0f;
      for (int k = 0; k < topk; ++k) {
        int best_e = 0;
        float best_c = -1e30f;
        for (int e = 0; e < n_experts; ++e) {
          if (ch[e] > best_c) {
            best_c = ch[e];
            best_e = e;
          }
        }
        idx[k] = best_e;
        wt[k] = sv[best_e];
        wsum += sv[best_e];
        ch[best_e] = -1e30f;
      }
      const float inv = norm_topk_prob ? (routed_scale / (wsum + 1e-20f)) : routed_scale;
      for (int k = 0; k < topk; ++k) {
        topk_ids[r * topk + k] = idx[k];
        topk_w[r * topk + k] = wt[k] * inv;
      }
    });
  });
}

sycl::event k_nemotron_route_and_bin_small(sycl::queue &q, const float *logits, const float *bias,
                                           int32_t *topk_ids, float *topk_w, const MoeScratch &sc,
                                           int rows, int n_experts, int topk,
                                           bool norm_topk_prob, float routed_scale,
                                           int e_beg, int e_end) {
  if (rows <= 0 || rows > 32 || n_experts <= 0 || n_experts > 128 || topk <= 0 || topk > 8 || rows * topk > 256) {
    throw std::invalid_argument("nemotron_h: route_and_bin_small expects rows<=32, E<=128, topk<=8");
  }
  const int total_rk = rows * topk;
  const int n_local = e_end - e_beg;
  int32_t *bin_rk = sc.bin_rk;
  int32_t *t_e = sc.task_e;
  int32_t *t_beg = sc.task_beg;
  int32_t *t_cnt = sc.task_cnt;
  int32_t *n_tasks = sc.n_tasks;

  // Ultra-fast 128-wide ESIMD fused router + binning (WG=32, 0 serial exp loops, 1-thread 7-step SIMD scan!)
  if (n_experts == 128) {
    constexpr uint32_t kOffIds = 0;          // 256 * 4 B = 1024 B
    constexpr uint32_t kOffCinc = 1024;      // 128 * 4 B = 512 B
    constexpr uint32_t kOffTinc = 1536;      // 128 * 4 B = 512 B
    constexpr uint32_t kSlmBytes = 2048;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<NemotronRouteBin128EsimdK>(
          sycl::nd_range<1>(32, 32),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kSlmBytes>();
            const int tid = static_cast<int>(it.get_local_id(0));

            // 1. 128-wide SIMD sigmoid + bias + top-k for rows 0..rows-1 in parallel!
            if (tid < rows) {
              esimd::simd<float, 128> lr = esimd::block_load<float, 128>(logits + static_cast<size_t>(tid) * 128);
              esimd::simd<float, 128> sv = 1.0f / (1.0f + esimd::exp(-lr));
              esimd::simd<float, 128> ch = sv;
              if (bias != nullptr) ch += esimd::block_load<float, 128>(bias);
              const esimd::simd<uint32_t, 128> e_idx(0u, 1u);
              float wsum = 0.0f;
              for (int k = 0; k < topk; ++k) {
                const float best_c = esimd::hmax<float>(ch);
                esimd::simd<uint32_t, 128> cand(128u);
                cand.merge(e_idx, ch == best_c);
                int best_e = static_cast<int>(esimd::hmin<uint32_t>(cand));
                if (best_e >= 128) best_e = 0;
                const int rk = tid * topk + k;
                const float wv = sv[best_e];
                topk_ids[rk] = best_e;
                topk_w[rk] = wv;
                esimd::slm_scatter<int32_t, 1>(
                    esimd::simd<uint32_t, 1>(kOffIds + static_cast<uint32_t>(rk * 4)),
                    esimd::simd<int32_t, 1>(best_e));
                wsum += wv;
                ch.merge(-1e30f, e_idx == static_cast<uint32_t>(best_e));
              }
              const float inv = norm_topk_prob ? (routed_scale / (wsum + 1e-20f)) : routed_scale;
              for (int k = 0; k < topk; ++k) {
                topk_w[tid * topk + k] *= inv;
              }
            }
            esimd::barrier();

            // 2. Each of 32 threads owns 4 local experts: el = tid*4 + j (0..3)
            esimd::simd<int32_t, 4> cnt4(0);
            esimd::simd<int32_t, 4> tcnt4(0);
            const int el_base = tid * 4;
            for (int rk0 = 0; rk0 < total_rk; rk0 += 32) {
              esimd::simd<int32_t, 32> ids = esimd::slm_block_load<int32_t, 32>(kOffIds + static_cast<uint32_t>(rk0 * 4));
              const int rem = total_rk - rk0;
              const esimd::simd<int32_t, 32> lane_idx(0, 1);
              const esimd::simd_mask<32> valid = (lane_idx < rem);
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const int el = el_base + j;
                if (el < n_local) {
                  const esimd::simd_mask<32> hit = valid & (ids == (e_beg + el));
                  esimd::simd<int32_t, 32> ones(0);
                  ones.merge(1, hit);
                  cnt4[j] += esimd::reduce<int32_t>(ones, std::plus<>());
                }
              }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int c = cnt4[j];
              tcnt4[j] = (c > 0) ? ((c + kBinM - 1) / kBinM) : 0;
            }
            esimd::slm_block_store<int32_t, 4>(kOffCinc + static_cast<uint32_t>(el_base * 4), cnt4);
            esimd::slm_block_store<int32_t, 4>(kOffTinc + static_cast<uint32_t>(el_base * 4), tcnt4);
            esimd::barrier();

            // 3. Single-thread 7-step 128-wide SIMD inclusive prefix sum (~14 cycles, 0 extra barriers!)
            if (tid == 0) {
              esimd::simd<int32_t, 128> cv = esimd::slm_block_load<int32_t, 128>(kOffCinc);
              esimd::simd<int32_t, 128> tv = esimd::slm_block_load<int32_t, 128>(kOffTinc);
              cv.select<127, 1>(1) += cv.select<127, 1>(0);
              cv.select<126, 1>(2) += cv.select<126, 1>(0);
              cv.select<124, 1>(4) += cv.select<124, 1>(0);
              cv.select<120, 1>(8) += cv.select<120, 1>(0);
              cv.select<112, 1>(16) += cv.select<112, 1>(0);
              cv.select<96, 1>(32) += cv.select<96, 1>(0);
              cv.select<64, 1>(64) += cv.select<64, 1>(0);
              tv.select<127, 1>(1) += tv.select<127, 1>(0);
              tv.select<126, 1>(2) += tv.select<126, 1>(0);
              tv.select<124, 1>(4) += tv.select<124, 1>(0);
              tv.select<120, 1>(8) += tv.select<120, 1>(0);
              tv.select<112, 1>(16) += tv.select<112, 1>(0);
              tv.select<96, 1>(32) += tv.select<96, 1>(0);
              tv.select<64, 1>(64) += tv.select<64, 1>(0);
              esimd::slm_block_store<int32_t, 128>(kOffCinc, cv);
              esimd::slm_block_store<int32_t, 128>(kOffTinc, tv);
              n_tasks[0] = (n_local > 0) ? tv[n_local - 1] : 0;
            }
            esimd::barrier();

            // 4. Write deterministic task descriptors and bin_rk for our 4 experts
            esimd::simd<int32_t, 4> cinc4 = esimd::slm_block_load<int32_t, 4>(kOffCinc + static_cast<uint32_t>(el_base * 4));
            esimd::simd<int32_t, 4> tinc4 = esimd::slm_block_load<int32_t, 4>(kOffTinc + static_cast<uint32_t>(el_base * 4));
            for (int j = 0; j < 4; ++j) {
              const int el = el_base + j;
              const int c = cnt4[j];
              if (el < n_local && c > 0) {
                const int base_off = cinc4[j] - c;
                const int base_t = tinc4[j] - tcnt4[j];
                int ti = 0;
                for (int s = 0; s < c; s += kBinM, ++ti) {
                  t_e[base_t + ti] = el;
                  t_beg[base_t + ti] = base_off + s;
                  t_cnt[base_t + ti] = (c - s < kBinM) ? (c - s) : kBinM;
                }
                int pos = base_off;
                const int target = e_beg + el;
                for (int rk = 0; rk < total_rk; ++rk) {
                  const int32_t v = esimd::slm_gather<int32_t, 1>(
                      esimd::simd<uint32_t, 1>(kOffIds + static_cast<uint32_t>(rk * 4)))[0];
                  if (v == target) bin_rk[pos++] = rk;
                }
              }
            }
          });
    });
  }

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<int32_t, 1> sm_ids(sycl::range<1>(256), h);
    sycl::local_accessor<int32_t, 1> sm_cinc(sycl::range<1>(128), h);
    sycl::local_accessor<int32_t, 1> sm_tinc(sycl::range<1>(128), h);
    h.parallel_for(sycl::nd_range<1>(128, 128), [=](sycl::nd_item<1> it) {
      const int tid = static_cast<int>(it.get_local_id(0));
      auto grp = it.get_group();
      if (tid < rows) {
        const float *lr = logits + static_cast<size_t>(tid) * n_experts;
        float sv[128];
        float ch[128];
        for (int e = 0; e < n_experts; ++e) {
          const float s = 1.0f / (1.0f + sycl::exp(-lr[e]));
          sv[e] = s;
          ch[e] = s + (bias ? bias[e] : 0.0f);
        }
        int idx[8];
        float wt[8];
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
          int best_e = 0;
          float best_c = -1e30f;
          for (int e = 0; e < n_experts; ++e) {
            if (ch[e] > best_c) { best_c = ch[e]; best_e = e; }
          }
          idx[k] = best_e;
          wt[k] = sv[best_e];
          wsum += sv[best_e];
          ch[best_e] = -1e30f;
        }
        const float inv = norm_topk_prob ? (routed_scale / (wsum + 1e-20f)) : routed_scale;
        for (int k = 0; k < topk; ++k) {
          const int rk = tid * topk + k;
          topk_ids[rk] = idx[k];
          topk_w[rk] = wt[k] * inv;
          sm_ids[rk] = idx[k];
        }
      }
      sycl::group_barrier(grp);
      int c = 0;
      if (tid < n_local) {
        const int target = e_beg + tid;
        for (int rk = 0; rk < total_rk; ++rk) {
          if (sm_ids[rk] == target) ++c;
        }
      }
      const int tc = (c > 0) ? ((c + kBinM - 1) / kBinM) : 0;
      sm_cinc[tid] = c;
      sm_tinc[tid] = tc;
      sycl::group_barrier(grp);
      for (int off = 1; off < 128; off <<= 1) {
        const int vc = (tid >= off) ? sm_cinc[tid - off] : 0;
        const int vt = (tid >= off) ? sm_tinc[tid - off] : 0;
        sycl::group_barrier(grp);
        sm_cinc[tid] += vc;
        sm_tinc[tid] += vt;
        sycl::group_barrier(grp);
      }
      if (tid == 0) n_tasks[0] = (n_local > 0) ? sm_tinc[n_local - 1] : 0;
      if (tid < n_local && c > 0) {
        const int base_off = (tid > 0) ? sm_cinc[tid - 1] : 0;
        const int base_t = (tid > 0) ? sm_tinc[tid - 1] : 0;
        int ti = 0;
        for (int s = 0; s < c; s += kBinM, ++ti) {
          t_e[base_t + ti] = tid;
          t_beg[base_t + ti] = base_off + s;
          t_cnt[base_t + ti] = (c - s < kBinM) ? (c - s) : kBinM;
        }
        int pos = base_off;
        const int target = e_beg + tid;
        for (int rk = 0; rk < total_rk; ++rk) {
          if (sm_ids[rk] == target) bin_rk[pos++] = rk;
        }
      }
    });
  });
}

sycl::event k_moe_nvfp4_verify_binned(sycl::queue &q,
                                      const bf16 *x, const float *topk_w,
                                      const uint8_t *up_w, const uint8_t *up_s, const float *up_amax,
                                      const uint8_t *dn_w, const uint8_t *dn_s, const float *dn_amax,
                                      bf16 *act_buf, MoeScratch *scratch,
                                      int rows, int hidden, int inter, int topk, int n_local, bool stream_l2) {
  if (!scratch || !scratch->w2_part || rows <= 0 || rows > 32 || n_local <= 0 || n_local > 128 ||
      (rows * topk * 2) > (scratch->cap_rows * topk)) {
    throw std::runtime_error("nemotron_h: k_moe_nvfp4_verify_binned bad MoeScratch");
  }
  const int total_rk = rows * topk;
  const int max_tasks = std::min(total_rk, (total_rk + kBinM - 1) / kBinM + n_local);
  float *w2_part_f32 = reinterpret_cast<float *>(scratch->w2_part);

  Nvfp4VerifyArgs up_a{
      x, topk_w, up_w, up_s, up_amax, act_buf,
      scratch->task_e, scratch->task_beg, scratch->task_cnt, scratch->bin_rk, scratch->n_tasks,
      inter, hidden, topk, hidden / 16, inter / 16, n_local};
  Nvfp4VerifyArgs dn_a{
      act_buf, topk_w, dn_w, dn_s, dn_amax, w2_part_f32,
      scratch->task_e, scratch->task_beg, scratch->task_cnt, scratch->bin_rk, scratch->n_tasks,
      hidden, inter, topk, inter / 16, hidden / 16, n_local};

  if ((hidden % 32) != 0 || (inter % 32) != 0) {
    throw std::invalid_argument("nemotron_h: k_moe_nvfp4_verify_binned requires hidden,inter % 32 == 0");
  }
  if (rows <= 4) {
    if (stream_l2) {
      launch_nvfp4_binned_m4<true, true>(q, up_a, max_tasks);
      return launch_nvfp4_binned_m4<false, true>(q, dn_a, max_tasks);
    }
    launch_nvfp4_binned_m4<true, false>(q, up_a, max_tasks);
    return launch_nvfp4_binned_m4<false, false>(q, dn_a, max_tasks);
  }
  if (stream_l2) {
    launch_nvfp4_binned_m8<true, true>(q, up_a, max_tasks);
    return launch_nvfp4_binned_m8<false, true>(q, dn_a, max_tasks);
  }
  launch_nvfp4_binned_m8<true, false>(q, up_a, max_tasks);
  return launch_nvfp4_binned_m8<false, false>(q, dn_a, max_tasks);
}

sycl::event k_moe_reduce_add_resid_f32(sycl::queue &q, const float *w2_part_f32, const int32_t *topk_ids,
                                       const float *shared_f32, bf16 *dst_h, float *out_f32,
                                       int rows, int hidden, int topk, int e_beg, int e_end, bool add_to_h) {
  constexpr size_t kWG = 256;
  const size_t total = static_cast<size_t>(rows) * hidden;
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const size_t gid = it.get_global_linear_id();
      if (gid >= total) return;
      const int r = static_cast<int>(gid / hidden);
      const int c = static_cast<int>(gid % hidden);
      float acc = 0.0f;
      for (int k = 0; k < topk; ++k) {
        const int rk = r * topk + k;
        const int e = topk_ids[rk];
        if (e >= e_beg && e < e_end) {
          acc += w2_part_f32[static_cast<size_t>(rk) * hidden + c];
        }
      }
      const float routed_b = static_cast<float>(bf16(acc));
      if (add_to_h) {
        dst_h[gid] = bf16(static_cast<float>(dst_h[gid]) + routed_b + shared_f32[gid]);
      } else {
        out_f32[gid] = routed_b + shared_f32[gid];
      }
    });
  });
}

sycl::event k_moe_nvfp4_forward(sycl::queue &q,
                                const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                                const uint8_t *up_w, const uint8_t *up_s, const float *up_amax,
                                const uint8_t *dn_w, const uint8_t *dn_s, const float *dn_amax,
                                bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                                int rows, int hidden, int inter, int topk, bool stream_l2,
                                int e_beg, int e_end) {
  if (rows <= 8 && topk == 6 && (hidden % 16) == 0 && (inter % 16) == 0) {
    const bool sl2 = stream_l2 && (rows == 1);
    if (sl2) {
      launch_nvfp4_up_dec<true>(q, x, topk_ids, up_w, up_s, up_amax, act_buf, rows, hidden, inter, topk, e_beg, e_end);
      return launch_nvfp4_dn_dec<true>(q, act_buf, topk_ids, topk_w, dn_w, dn_s, dn_amax, out, rows, hidden, inter, topk, e_beg, e_end);
    } else {
      launch_nvfp4_up_dec<false>(q, x, topk_ids, up_w, up_s, up_amax, act_buf, rows, hidden, inter, topk, e_beg, e_end);
      return launch_nvfp4_dn_dec<false>(q, act_buf, topk_ids, topk_w, dn_w, dn_s, dn_amax, out, rows, hidden, inter, topk, e_beg, e_end);
    }
  }
  if (!scratch || !scratch->w2_part || rows > scratch->cap_rows) {
    throw std::runtime_error("nemotron_h: k_moe_nvfp4_forward missing/undersized MoeScratch");
  }
  const int total_rk = rows * topk;
  const int max_tasks = std::min(total_rk, (total_rk + kBinM - 1) / kBinM + 128);
  build_expert_bins(q, topk_ids, rows * topk, *scratch, e_beg, e_end);
  launch_nvfp4_xmx<true>(q, x, topk_w, up_w, up_s, up_amax, act_buf, *scratch, max_tasks, inter, hidden, topk);
  launch_nvfp4_xmx<false>(q, act_buf, topk_w, dn_w, dn_s, dn_amax, scratch->w2_part, *scratch, max_tasks, hidden, inter, topk);
  return k_moe_reduce_sum(q, scratch->w2_part, topk_ids, out, rows, hidden, topk, e_beg, e_end);
}

sycl::event k_moe_iq_forward(sycl::queue &q, MoeFmt fmt,
                             const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                             const uint8_t *up_iq, const uint8_t *dn_iq,
                             const uint64_t *grid_bf16_d, const uint8_t *iq2xs_signs_d,
                             bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                             int rows, int hidden, int inter, int topk, bool stream_l2, int e_beg, int e_end) {
  if (rows <= 8 || !scratch || rows > scratch->cap_rows) {
    auto run_dec = [&]<int Fmt>() -> sycl::event {
      if (stream_l2) {
        launch_iq_up_dec<Fmt, true>(q, x, topk_ids, up_iq, grid_bf16_d, iq2xs_signs_d, act_buf, rows, hidden, inter, topk, e_beg, e_end);
        return launch_iq_dn_dec<Fmt, true>(q, act_buf, topk_ids, topk_w, dn_iq, grid_bf16_d, iq2xs_signs_d, out, rows, hidden, inter, topk, e_beg, e_end);
      } else {
        launch_iq_up_dec<Fmt, false>(q, x, topk_ids, up_iq, grid_bf16_d, iq2xs_signs_d, act_buf, rows, hidden, inter, topk, e_beg, e_end);
        return launch_iq_dn_dec<Fmt, false>(q, act_buf, topk_ids, topk_w, dn_iq, grid_bf16_d, iq2xs_signs_d, out, rows, hidden, inter, topk, e_beg, e_end);
      }
    };
    if (fmt == MoeFmt::iq3s) return run_dec.template operator()<4>();
    if (fmt == MoeFmt::iq2s) return run_dec.template operator()<3>();
    if (fmt == MoeFmt::iq2xs) return run_dec.template operator()<1>();
    return run_dec.template operator()<2>();
  }
  const int max_tasks = std::min(rows * topk + 128, scratch->cap_rows * topk + 128);
  build_expert_bins(q, topk_ids, rows * topk, *scratch, e_beg, e_end);
  if (fmt == MoeFmt::iq3s) {
    launch_iq_xmx_m8<4, true>(q, x, topk_w, up_iq, grid_bf16_d, grid_bf16_d, act_buf, *scratch, max_tasks, inter, hidden, topk);
    launch_iq_xmx_m8<4, false>(q, act_buf, topk_w, dn_iq, grid_bf16_d, grid_bf16_d, scratch->w2_part, *scratch, max_tasks, hidden, inter, topk);
  } else if (fmt == MoeFmt::iq2s) {
    launch_iq_xmx_m8<3, true>(q, x, topk_w, up_iq, grid_bf16_d, grid_bf16_d, act_buf, *scratch, max_tasks, inter, hidden, topk);
    launch_iq_xmx_m8<3, false>(q, act_buf, topk_w, dn_iq, grid_bf16_d, grid_bf16_d, scratch->w2_part, *scratch, max_tasks, hidden, inter, topk);
  } else if (fmt == MoeFmt::iq2xs) {
    launch_iq2xs_xmx_m8<true>(q, x, topk_w, up_iq, grid_bf16_d, iq2xs_signs_d, act_buf, *scratch, max_tasks, inter, hidden, topk);
    launch_iq2xs_xmx_m8<false>(q, act_buf, topk_w, dn_iq, grid_bf16_d, iq2xs_signs_d, scratch->w2_part, *scratch, max_tasks, hidden, inter, topk);
  } else {
    launch_iq2xxs_xmx_m8<true>(q, x, topk_w, up_iq, grid_bf16_d, iq2xs_signs_d, act_buf, *scratch, max_tasks, inter, hidden, topk);
    launch_iq2xxs_xmx_m8<false>(q, act_buf, topk_w, dn_iq, grid_bf16_d, iq2xs_signs_d, scratch->w2_part, *scratch, max_tasks, hidden, inter, topk);
  }
  return k_moe_reduce_sum(q, scratch->w2_part, topk_ids, out, rows, hidden, topk, e_beg, e_end);
}

}  // namespace xenithium::arch::nemotron_h
