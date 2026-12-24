// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/hy41_moe_esimd.hpp"
#include "nemochonk/iq_grids.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace xenithium::arch::hy41 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

inline float host_bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t host_f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline uint16_t read_u16_le(const uint8_t *p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t *p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

SYCL_ESIMD_FUNCTION inline float esimd_hsum16(esimd::simd<float, 16> v) {
  esimd::simd<float, 8> a = v.select<8, 1>(0) + v.select<8, 1>(8);
  esimd::simd<float, 4> b = a.select<4, 1>(0) + a.select<4, 1>(4);
  esimd::simd<float, 2> c = b.select<2, 1>(0) + b.select<2, 1>(2);
  return c[0] + c[1];
}

SYCL_ESIMD_FUNCTION inline float esimd_hy41_swiglu_scalar(float g, float u, float limit) {
  if (g > limit) g = limit;
  if (u > limit) u = limit;
  if (u < -limit) u = -limit;
  const esimd::simd<float, 1> ng(-g);
  const float e = esimd::exp(ng)[0];
  return (g / (1.0f + e)) * u;
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> esimd_hy41_swiglu16(esimd::simd<float, 16> g,
                                                                      esimd::simd<float, 16> u,
                                                                      float limit) {
  g = esimd::min<float>(g, limit);
  u = esimd::min<float>(esimd::max<float>(u, -limit), limit);
  esimd::simd<float, 16> sig = 1.0f / (1.0f + esimd::exp(-g));
  return (g * sig) * u;
}

// ===========================================================================
// PART 1: Multi-Row (k=1..8) Vectorized BMG ESIMD INT4-g128 LatentMoE Kernels
// ===========================================================================
// Compact kernel argument structs (strictly << 512 B ESIMD payload limit!).
struct Int4MultiGuArgs {
  const bf16 *lat_in;
  const int32_t *tok_pos;
  const uint32_t *gu_packed;
  const bf16 *gu_scale;
  bf16 *act_out;
  int n_tok;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(Int4MultiGuArgs) <= 64, "compact ESIMD payload");

struct Int4MultiDnArgs {
  const bf16 *act_in;
  const int32_t *tok_pos;
  const float *tok_w;
  const uint32_t *dn_packed;
  const bf16 *dn_scale;
  float *lat_out;
  int n_tok;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(Int4MultiDnArgs) <= 64, "compact ESIMD payload");

struct Int4BatchedGuArgs {
  const bf16 *lat_in;
  const Hy41Int4BatchedJob *jobs;
  bf16 *act_out;  // [n_jobs * 8, moe_inter]
  int n_jobs;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(Int4BatchedGuArgs) <= 48, "compact ESIMD payload");

struct Int4BatchedDnArgs {
  const bf16 *act_in;  // [n_jobs * 8, moe_inter]
  const Hy41Int4BatchedJob *jobs;
  float *part_out;     // [n_jobs * 8, moe_hidden]
  int n_jobs;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(Int4BatchedDnArgs) <= 48, "compact ESIMD payload");

struct Hy41Int4MultiGuK;
struct Hy41Int4MultiDnK;
struct Hy41Int4BatchedGuK;
struct Hy41Int4BatchedDnK;
struct Hy41BatchedReduceK;

// Helper: vectorized SIMD-16 INT4-g128 dot product for ONE group of 128 weights across 1 token!
// Uses 100% ESIMD SIMD-16 nibble extraction (zero scalar lane inserts!) and keeps GRFs tiny (~14 GRFs).
SYCL_ESIMD_FUNCTION inline void int4_g128_group_gu_1tok(const bf16 *xg,
                                                        esimd::simd<uint32_t, 16> gp,
                                                        esimd::simd<uint32_t, 16> up,
                                                        float sg, float su,
                                                        float &g_acc, float &u_acc) {
  esimd::simd<bf16, 128> xb = esimd::block_load<bf16, 128>(xg);
  esimd::simd<float, 16> gs(0.0f);
  esimd::simd<float, 16> us(0.0f);
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    esimd::simd<float, 16> xf = xb.select<16, 8>(b);
    esimd::simd<int32_t, 16> gi = esimd::simd<int32_t, 16>((gp >> (4 * b)) & 0xFu) - 8;
    esimd::simd<int32_t, 16> ui = esimd::simd<int32_t, 16>((up >> (4 * b)) & 0xFu) - 8;
    gs += xf * esimd::simd<float, 16>(gi);
    us += xf * esimd::simd<float, 16>(ui);
  }
  g_acc += esimd_hsum16(gs) * sg;
  u_acc += esimd_hsum16(us) * su;
}

SYCL_ESIMD_FUNCTION inline void int4_g128_group_dn_1tok(const bf16 *ag,
                                                        esimd::simd<uint32_t, 16> dp,
                                                        float sd,
                                                        float &d_acc) {
  esimd::simd<bf16, 128> ab = esimd::block_load<bf16, 128>(ag);
  esimd::simd<float, 16> ds(0.0f);
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    esimd::simd<float, 16> af = ab.select<16, 8>(b);
    esimd::simd<int32_t, 16> di = esimd::simd<int32_t, 16>((dp >> (4 * b)) & 0xFu) - 8;
    ds += af * esimd::simd<float, 16>(di);
  }
  d_acc += esimd_hsum16(ds) * sd;
}

}  // namespace

void k_hy41_moe_int4_multirow_esimd(sycl::queue &q, int n_tok, int moe_hidden, int moe_inter,
                                    const bf16 *lat_in, const int32_t *tok_pos, const float *tok_w,
                                    const uint32_t *gu_packed, const bf16 *gu_scale,
                                    const uint32_t *dn_packed, const bf16 *dn_scale,
                                    float swiglu_limit, bf16 *act_scratch, float *lat_out_f32) {
  if (n_tok <= 0) return;
  if (n_tok > 8) throw std::invalid_argument("k_hy41_moe_int4_multirow_esimd: n_tok must be 1..8");
  if ((moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("k_hy41_moe_int4_multirow_esimd: dims must be multiples of 128");
  }

  constexpr int kWg = 32;
  const Int4MultiGuArgs ga{lat_in, tok_pos, gu_packed, gu_scale, act_scratch, n_tok, moe_hidden, moe_inter, swiglu_limit};
  const int n_grp_a = (moe_inter + kWg - 1) / kWg;
  sycl::event ev_gu = q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Int4MultiGuK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_grp_a) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int i = static_cast<int>(it.get_global_id(0));
          if (i >= ga.moe_inter) return;

          const int nt = ga.n_tok;
          int32_t rpos[8];
          for (int t = 0; t < nt; ++t) rpos[t] = ga.tok_pos[t];

          const int n_grp = ga.moe_hidden / 128;
          const int k_u32 = ga.moe_hidden / 8;
          const uint32_t *g_pk = ga.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(k_u32);
          const uint32_t *u_pk = ga.gu_packed + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(k_u32);
          const bf16 *g_sc = ga.gu_scale + static_cast<size_t>(i) * static_cast<size_t>(n_grp);
          const bf16 *u_sc = ga.gu_scale + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(n_grp);

          float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

          // Each 128-weight group loaded ONCE from GDDR6 and reused across all nt tokens (1..8)!
          for (int g = 0; g < n_grp; ++g) {
            const float sg = static_cast<float>(g_sc[g]);
            const float su = static_cast<float>(u_sc[g]);
            const esimd::simd<uint32_t, 16> gp = esimd::block_load<uint32_t, 16>(g_pk + g * 16);
            const esimd::simd<uint32_t, 16> up = esimd::block_load<uint32_t, 16>(u_pk + g * 16);
            for (int t = 0; t < nt; ++t) {
              const bf16 *xg = ga.lat_in + static_cast<size_t>(rpos[t]) * static_cast<size_t>(ga.moe_hidden) + g * 128;
              int4_g128_group_gu_1tok(xg, gp, up, sg, su, g_acc[t], u_acc[t]);
            }
          }
          for (int t = 0; t < nt; ++t) {
            const float a = esimd_hy41_swiglu_scalar(g_acc[t], u_acc[t], ga.swiglu_limit);
            ga.act_out[static_cast<size_t>(t) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(i)] = bf16(a);
          }
        });
  });

  const Int4MultiDnArgs da{act_scratch, tok_pos, tok_w, dn_packed, dn_scale, lat_out_f32, n_tok, moe_hidden, moe_inter};
  const int n_grp_b = (moe_hidden + kWg - 1) / kWg;
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41Int4MultiDnK>(
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_grp_b) * kWg), sycl::range<1>(kWg)),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int o = static_cast<int>(it.get_global_id(0));
          if (o >= da.moe_hidden) return;

          const int nt = da.n_tok;
          int32_t rpos[8];
          float tw[8];
          for (int t = 0; t < nt; ++t) {
            rpos[t] = da.tok_pos[t];
            tw[t] = da.tok_w[t];
          }

          const int n_grp = da.moe_inter / 128;
          const int k_u32 = da.moe_inter / 8;
          const uint32_t *d_pk = da.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(k_u32);
          const bf16 *d_sc = da.dn_scale + static_cast<size_t>(o) * static_cast<size_t>(n_grp);

          float d_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int g = 0; g < n_grp; ++g) {
            const float sd = static_cast<float>(d_sc[g]);
            const esimd::simd<uint32_t, 16> dp = esimd::block_load<uint32_t, 16>(d_pk + g * 16);
            for (int t = 0; t < nt; ++t) {
              const bf16 *ag = da.act_in + static_cast<size_t>(t) * static_cast<size_t>(da.moe_inter) + g * 128;
              int4_g128_group_dn_1tok(ag, dp, sd, d_acc[t]);
            }
          }
          for (int t = 0; t < nt; ++t) {
            da.lat_out[static_cast<size_t>(rpos[t]) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(o)] +=
                d_acc[t] * tw[t];
          }
        });
  });
}

void k_hy41_moe_int4_batched_esimd(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                   const bf16 *lat_in, const Hy41Int4BatchedJob *jobs_dev,
                                   float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                   float *lat_out_f32, bool zero_out) {
  if (total_rows <= 0) return;
  sycl::event ev_zero;
  bool has_zero = false;
  if (zero_out) {
    ev_zero = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    has_zero = true;
  }
  if (n_jobs <= 0) return;
  if ((moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("k_hy41_moe_int4_batched_esimd: dims must be multiples of 128");
  }

  constexpr int kWg = 32;
  // Launch 1: ALL active experts' gate_up + SwiGLU across all jobs in ONE kernel!
  const Int4BatchedGuArgs ga{lat_in, jobs_dev, act_scratch, n_jobs, moe_hidden, moe_inter, swiglu_limit};
  const int n_grp_a = (moe_inter + kWg - 1) / kWg;
  sycl::event ev_gu = q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41Int4BatchedGuK>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(n_grp_a) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int j = static_cast<int>(it.get_global_id(0));
          const int i = static_cast<int>(it.get_global_id(1));
          if (j >= ga.n_jobs || i >= ga.moe_inter) return;

          const Hy41Int4BatchedJob job = ga.jobs[j];
          const int nt = job.n_tok;
          if (nt <= 0) return;

          const int n_grp = ga.moe_hidden / 128;
          const int k_u32 = ga.moe_hidden / 8;
          const uint32_t *g_pk = job.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(k_u32);
          const uint32_t *u_pk = job.gu_packed + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(k_u32);
          const bf16 *g_sc = job.gu_scale + static_cast<size_t>(i) * static_cast<size_t>(n_grp);
          const bf16 *u_sc = job.gu_scale + static_cast<size_t>(i + ga.moe_inter) * static_cast<size_t>(n_grp);

          float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int g = 0; g < n_grp; ++g) {
            const float sg = static_cast<float>(g_sc[g]);
            const float su = static_cast<float>(u_sc[g]);
            const esimd::simd<uint32_t, 16> gp = esimd::block_load<uint32_t, 16>(g_pk + g * 16);
            const esimd::simd<uint32_t, 16> up = esimd::block_load<uint32_t, 16>(u_pk + g * 16);
            for (int t = 0; t < nt; ++t) {
              const bf16 *xg =
                  ga.lat_in + static_cast<size_t>(job.tok_pos[t]) * static_cast<size_t>(ga.moe_hidden) + g * 128;
              int4_g128_group_gu_1tok(xg, gp, up, sg, su, g_acc[t], u_acc[t]);
            }
          }
          bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
          for (int t = 0; t < nt; ++t) {
            const float a = esimd_hy41_swiglu_scalar(g_acc[t], u_acc[t], ga.swiglu_limit);
            a_base[static_cast<size_t>(t) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(i)] = bf16(a);
          }
        });
  });

  // Launch 2: ALL active experts' down_proj * tok_w -> part_scratch [n_jobs * 8, moe_hidden]
  const Int4BatchedDnArgs da{act_scratch, jobs_dev, part_scratch, n_jobs, moe_hidden, moe_inter};
  const int n_grp_b = (moe_hidden + kWg - 1) / kWg;
  sycl::event ev_dn = q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41Int4BatchedDnK>(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(n_grp_b) * kWg),
                          sycl::range<2>(1, kWg)),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int j = static_cast<int>(it.get_global_id(0));
          const int o = static_cast<int>(it.get_global_id(1));
          if (j >= da.n_jobs || o >= da.moe_hidden) return;

          const Hy41Int4BatchedJob job = da.jobs[j];
          const int nt = job.n_tok;
          if (nt <= 0) return;

          const int n_grp = da.moe_inter / 128;
          const int k_u32 = da.moe_inter / 8;
          const uint32_t *d_pk = job.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(k_u32);
          const bf16 *d_sc = job.dn_scale + static_cast<size_t>(o) * static_cast<size_t>(n_grp);

          float d_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_inter);
          for (int g = 0; g < n_grp; ++g) {
            const float sd = static_cast<float>(d_sc[g]);
            const esimd::simd<uint32_t, 16> dp = esimd::block_load<uint32_t, 16>(d_pk + g * 16);
            for (int t = 0; t < nt; ++t) {
              const bf16 *ag = a_base + static_cast<size_t>(t) * static_cast<size_t>(da.moe_inter) + g * 128;
              int4_g128_group_dn_1tok(ag, dp, sd, d_acc[t]);
            }
          }
          float *p_base = da.part_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_hidden);
          for (int t = 0; t < nt; ++t) {
            p_base[static_cast<size_t>(t) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(o)] =
                d_acc[t] * job.tok_w[t];
          }
        });
  });

  // Deterministic zero-atomic reduction into lat_out_f32 [total_rows, moe_hidden]
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_dn);
    if (has_zero) h.depends_on(ev_zero);
    h.parallel_for<Hy41BatchedReduceK>(
        sycl::range<2>(static_cast<size_t>(total_rows), static_cast<size_t>(moe_hidden)),
        [=](sycl::id<2> id) {
          const int r = static_cast<int>(id[0]);
          const int o = static_cast<int>(id[1]);
          float sum = lat_out_f32[static_cast<size_t>(r) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o)];
          for (int j = 0; j < n_jobs; ++j) {
            const int nt = jobs_dev[j].n_tok;
            for (int t = 0; t < nt; ++t) {
              if (jobs_dev[j].tok_pos[t] == r) {
                sum += part_scratch[(static_cast<size_t>(j) * 8u + static_cast<size_t>(t)) *
                                        static_cast<size_t>(moe_hidden) +
                                    static_cast<size_t>(o)];
              }
            }
          }
          lat_out_f32[static_cast<size_t>(r) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o)] = sum;
        });
  });
}

// ===========================================================================
// PART 2: Wave 2 SOA-16 IQ3_S / IQ2_S / IQ2_XXS Repacker, Host Ref & ESIMD
// ===========================================================================
void repack_hy41_iq_soa16(const uint8_t *src, uint8_t *dst,
                          int n_exp, int out_dim, int cols, Hy41IqFmt fmt) {
  const size_t blk_bytes = hy41_iq_block_bytes(fmt);
  if (!src || !dst || n_exp <= 0 || out_dim <= 0 || cols <= 0 || (out_dim % 16) != 0 ||
      (cols % 256) != 0 || blk_bytes == 0 || (blk_bytes % 2) != 0) {
    throw std::invalid_argument("repack_hy41_iq_soa16: invalid geometry");
  }
  const int nb = cols / 256;
  const int n_tiles = out_dim / 16;
  const int n_u16 = static_cast<int>(blk_bytes / 2);
  const size_t src_row_u16 = static_cast<size_t>(nb) * static_cast<size_t>(n_u16);
  const size_t src_exp_u16 = static_cast<size_t>(out_dim) * src_row_u16;
  const size_t dst_sb_u16 = static_cast<size_t>(n_u16) * 16u;
  const size_t dst_tile_u16 = static_cast<size_t>(nb) * dst_sb_u16;
  const size_t dst_exp_u16 = static_cast<size_t>(n_tiles) * dst_tile_u16;

  const auto *s16 = reinterpret_cast<const uint16_t *>(src);
  auto *d16 = reinterpret_cast<uint16_t *>(dst);

  for (int e = 0; e < n_exp; ++e) {
    const uint16_t *se = s16 + static_cast<size_t>(e) * src_exp_u16;
    uint16_t *de = d16 + static_cast<size_t>(e) * dst_exp_u16;
    for (int nt = 0; nt < n_tiles; ++nt) {
      const uint16_t *st = se + static_cast<size_t>(nt * 16) * src_row_u16;
      uint16_t *dt = de + static_cast<size_t>(nt) * dst_tile_u16;
      for (int b = 0; b < nb; ++b) {
        uint16_t *dsb = dt + static_cast<size_t>(b) * dst_sb_u16;
        for (int lane = 0; lane < 16; ++lane) {
          const uint16_t *sb = st + static_cast<size_t>(lane) * src_row_u16 + static_cast<size_t>(b) * static_cast<size_t>(n_u16);
          for (int u = 0; u < n_u16; ++u) {
            dsb[static_cast<size_t>(u) * 16u + static_cast<size_t>(lane)] = sb[u];
          }
        }
      }
    }
  }
}

void dequant_hy41_iq_row_host(const uint8_t *src_row, float *dst_f32, int cols, Hy41IqFmt fmt) {
  if (!src_row || !dst_f32 || cols <= 0 || (cols % 256) != 0) {
    throw std::invalid_argument("dequant_hy41_iq_row_host: cols must be positive multiple of 256");
  }
  const int nb = cols / 256;
  if (fmt == Hy41IqFmt::iq3s) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 110u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *qh = blk + 66;
      const uint8_t *signs = blk + 74;
      const uint8_t *scales = blk + 106;
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc_byte = scales[ib >> 1];
        const uint8_t sc_nib = (ib & 1) ? static_cast<uint8_t>(sc_byte >> 4) : static_cast<uint8_t>(sc_byte & 0xFu);
        const float db = d * static_cast<float>(1u + 2u * sc_nib);
        const uint8_t qhb = qh[ib];
        const uint8_t *qs_ib = qs + ib * 8;
        const uint8_t *sg_ib = signs + ib * 4;
        for (int l = 0; l < 4; ++l) {
          const int i1 = static_cast<int>(qs_ib[2 * l + 0]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 256);
          const int i2 = static_cast<int>(qs_ib[2 * l + 1]) | ((static_cast<int>(qhb) << (7 - 2 * l)) & 256);
          const uint32_t g1 = xenithium::nemochonk::iq::kIq3sGrid[i1];
          const uint32_t g2 = xenithium::nemochonk::iq::kIq3sGrid[i2];
          const uint8_t sg_m = sg_ib[l];
          const int base = b * 256 + ib * 32 + l * 8;
          for (int j = 0; j < 4; ++j) {
            const float w0 = db * static_cast<float>((g1 >> (8 * j)) & 0xFFu);
            const float w4 = db * static_cast<float>((g2 >> (8 * j)) & 0xFFu);
            dst_f32[base + j] = (sg_m & (1u << j)) ? -w0 : w0;
            dst_f32[base + j + 4] = (sg_m & (1u << (j + 4))) ? -w4 : w4;
          }
        }
      }
    }
  } else if (fmt == Hy41IqFmt::iq2s) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 82u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(read_u16_le(blk));
      const uint8_t *qs = blk + 2;
      const uint8_t *signs = blk + 34;
      const uint8_t *qh = blk + 66;
      const uint8_t *scales = blk + 74;
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t sc = scales[ib];
        const float db0 = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
        const uint8_t qhb = qh[ib];
        const uint8_t *qs_ib = qs + ib * 4;
        const uint8_t *sg_ib = signs + ib * 4;
        for (int l = 0; l < 4; ++l) {
          const float dl = (l < 2) ? db0 : db1;
          const int gidx = static_cast<int>(qs_ib[l]) | ((static_cast<int>(qhb) << (8 - 2 * l)) & 0x300);
          const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[gidx];
          const uint8_t sg_m = sg_ib[l];
          const int base = b * 256 + ib * 32 + l * 8;
          for (int j = 0; j < 8; ++j) {
            const float w = dl * static_cast<float>((g >> (8 * j)) & 0xFFu);
            dst_f32[base + j] = (sg_m & (1u << j)) ? -w : w;
          }
        }
      }
    }
  } else if (fmt == Hy41IqFmt::iq2xxs) {
    for (int b = 0; b < nb; ++b) {
      const uint8_t *blk = src_row + static_cast<size_t>(b) * 66u;
      const float d = xenithium::nemochonk::iq::fp16_to_f32(read_u16_le(blk));
      for (int ib = 0; ib < 8; ++ib) {
        const uint8_t *q = blk + 2 + 8 * ib;
        const uint32_t a1 = read_u32_le(q + 4);
        const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
          const uint64_t g = xenithium::nemochonk::iq::kIq2xxsGrid[q[l]];
          const uint8_t sg = xenithium::nemochonk::iq::kSignsIq2xs[(a1 >> (7 * l)) & 127u];
          const int base = b * 256 + ib * 32 + l * 8;
          for (int j = 0; j < 8; ++j) {
            const float w = db * static_cast<float>((g >> (8 * j)) & 0xFFu);
            dst_f32[base + j] = ((sg >> j) & 1u) ? -w : w;
          }
        }
      }
    }
  } else {
    throw std::invalid_argument("dequant_hy41_iq_row_host: unknown fmt");
  }
}

void hy41_moe_iq_host_ref(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                          Hy41IqFmt fmt, const uint16_t *lat_in_bf16,
                          const Hy41IqHostJob *jobs, int n_jobs,
                          float *lat_out_f32, bool zero_out) {
  if (total_rows <= 0 || moe_hidden <= 0 || moe_inter <= 0 || (moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("hy41_moe_iq_host_ref: dims must be multiples of 256");
  }
  if (zero_out) {
    std::memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
  }
  if (!jobs || n_jobs <= 0) return;

  const size_t h_rb = static_cast<size_t>(moe_hidden / 256) * hy41_iq_block_bytes(fmt);
  const size_t i_rb = static_cast<size_t>(moe_inter / 256) * hy41_iq_block_bytes(fmt);
  std::vector<float> w_row(static_cast<size_t>(std::max(moe_hidden, moe_inter)));
  std::vector<float> act(static_cast<size_t>(moe_inter));

  for (int j = 0; j < n_jobs; ++j) {
    const auto &jb = jobs[j];
    for (int t = 0; t < jb.n_tok; ++t) {
      const int r = jb.tok_pos[t];
      const float tw = jb.tok_w[t];
      const uint16_t *x_row = lat_in_bf16 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);

      for (int i = 0; i < moe_inter; ++i) {
        dequant_hy41_iq_row_host(jb.gu_raw + static_cast<size_t>(i) * h_rb, w_row.data(), moe_hidden, fmt);
        double ga = 0.0;
        for (int c = 0; c < moe_hidden; ++c) ga += static_cast<double>(host_bf16_to_f32(x_row[c])) * w_row[static_cast<size_t>(c)];

        dequant_hy41_iq_row_host(jb.gu_raw + static_cast<size_t>(i + moe_inter) * h_rb, w_row.data(), moe_hidden, fmt);
        double ua = 0.0;
        for (int c = 0; c < moe_hidden; ++c) ua += static_cast<double>(host_bf16_to_f32(x_row[c])) * w_row[static_cast<size_t>(c)];

        float g = static_cast<float>(ga), u = static_cast<float>(ua);
        if (g > swiglu_limit) g = swiglu_limit;
        if (u > swiglu_limit) u = swiglu_limit;
        if (u < -swiglu_limit) u = -swiglu_limit;
        const float a = (g / (1.0f + std::exp(-g))) * u;
        act[static_cast<size_t>(i)] = host_bf16_to_f32(host_f32_to_bf16_rne(a));
      }

      float *y_row = lat_out_f32 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden);
      for (int o = 0; o < moe_hidden; ++o) {
        dequant_hy41_iq_row_host(jb.dn_raw + static_cast<size_t>(o) * i_rb, w_row.data(), moe_inter, fmt);
        double acc = 0.0;
        for (int c = 0; c < moe_inter; ++c) acc += static_cast<double>(act[static_cast<size_t>(c)]) * w_row[static_cast<size_t>(c)];
        y_row[o] += static_cast<float>(acc) * tw;
      }
    }
  }
}

Hy41IqTablesDev upload_hy41_iq_tables(sycl::queue &q) {
  Hy41IqTablesDev t;
  t.iq3s_grid = sycl::malloc_device<uint32_t>(512, q);
  t.iq2s_grid = sycl::malloc_device<uint64_t>(1024, q);
  t.iq2xxs_grid = sycl::malloc_device<uint64_t>(256, q);
  t.ksigns_128 = sycl::malloc_device<uint8_t>(256, q);
  q.memset(t.ksigns_128, 0, 256);
  q.memcpy(t.iq3s_grid, xenithium::nemochonk::iq::kIq3sGrid, 512 * sizeof(uint32_t));
  q.memcpy(t.iq2s_grid, xenithium::nemochonk::iq::kIq2sGrid, 1024 * sizeof(uint64_t));
  q.memcpy(t.iq2xxs_grid, xenithium::nemochonk::iq::kIq2xxsGrid, 256 * sizeof(uint64_t));
  q.memcpy(t.ksigns_128, xenithium::nemochonk::iq::kSignsIq2xs, 128 * sizeof(uint8_t));
  q.wait();
  return t;
}

void free_hy41_iq_tables(sycl::queue &q, Hy41IqTablesDev &t) {
  if (t.iq3s_grid) sycl::free(t.iq3s_grid, q);
  if (t.iq2s_grid) sycl::free(t.iq2s_grid, q);
  if (t.iq2xxs_grid) sycl::free(t.iq2xxs_grid, q);
  if (t.ksigns_128) sycl::free(t.ksigns_128, q);
  t = {};
}

namespace {

// Compact ESIMD argument structs for Wave 2 SOA-16 IQ3_S / IQ2_S / IQ2_XXS (<< 512 B payload!).
struct IqBatchedGuArgs {
  const bf16 *lat_in;
  const Hy41IqBatchedJob *jobs;
  const uint32_t *iq3s_grid;
  const uint64_t *iq2s_grid;
  const uint64_t *iq2xxs_grid;
  const uint8_t *ksigns_128;
  bf16 *act_out;  // [n_jobs * 8, moe_inter]
  int n_jobs;
  int moe_hidden;
  int moe_inter;
  float swiglu_limit;
};
static_assert(sizeof(IqBatchedGuArgs) <= 80, "compact IQ ESIMD payload");

struct IqBatchedDnArgs {
  const bf16 *act_in;  // [n_jobs * 8, moe_inter]
  const Hy41IqBatchedJob *jobs;
  const uint32_t *iq3s_grid;
  const uint64_t *iq2s_grid;
  const uint64_t *iq2xxs_grid;
  const uint8_t *ksigns_128;
  float *part_out;     // [n_jobs * 8, moe_hidden]
  int n_jobs;
  int moe_hidden;
  int moe_inter;
};
static_assert(sizeof(IqBatchedDnArgs) <= 80, "compact IQ ESIMD payload");

template <int FmtId> struct Hy41IqGuK;
template <int FmtId> struct Hy41IqDnK;
template <int FmtId> struct Hy41IqReduceK;

// SOA-16 tile helper: extract byte at byte_offset `bo` inside a blk_bytes block across all 16 output lanes.
SYCL_ESIMD_FUNCTION inline esimd::simd<uint32_t, 16> soa16_load_u8(const uint16_t *sb_ptr, int byte_off) {
  const esimd::simd<uint16_t, 16> w = esimd::block_load<uint16_t, 16>(sb_ptr + static_cast<size_t>(byte_off >> 1) * 16u);
  esimd::simd<uint32_t, 16> u32 = w;
  return (byte_off & 1) ? (u32 >> 8) : (u32 & 0xFFu);
}

SYCL_ESIMD_FUNCTION inline esimd::simd<float, 16> soa16_load_fp16_d(const uint16_t *sb_ptr) {
  const esimd::simd<sycl::half, 16> h = esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(sb_ptr));
  return esimd::simd<float, 16>(h);
}

// Compute 16 output rows x k (1..8) tokens for ONE matrix tile (either gate, up, or down) in SOA-16 IQ format.
// Reads every 256-weight SOA-16 block ONCE from GDDR6 and reuses the decoded 16-lane weights across all nt tokens!
template <int FmtId>
SYCL_ESIMD_FUNCTION inline void iq_soa16_tile_dot(const uint16_t *tile_ptr, int cols, int nt,
                                                  const bf16 *x_base, const int32_t *tok_pos,
                                                  bool use_tok_pos,
                                                  const uint32_t *iq3s_grid, const uint64_t *iq2s_grid,
                                                  const uint64_t *iq2xxs_grid, const uint8_t *ksigns_128,
                                                  esimd::simd<float, 16> acc[8]) {
  for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
  const int nb = cols / 256;
  constexpr size_t kBlkU16 = (FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u);

  for (int b = 0; b < nb; ++b) {
    const uint16_t *sb = tile_ptr + static_cast<size_t>(b) * (kBlkU16 * 16u);
    const esimd::simd<float, 16> d = soa16_load_fp16_d(sb);

    if constexpr (FmtId == 4) {
      // IQ3_S: 110 B = fp16 d (0..1), qs[64] (2..65), qh[8] (66..73), signs[32] (74..105), scales[4] (106..109)
      for (int ib = 0; ib < 8; ++ib) {
        const esimd::simd<uint32_t, 16> sc_byte = soa16_load_u8(sb, 106 + (ib >> 1));
        const esimd::simd<uint32_t, 16> sc_nib = (ib & 1) ? (sc_byte >> 4) : (sc_byte & 0xFu);
        const esimd::simd<float, 16> db = d * esimd::simd<float, 16>(1u + 2u * sc_nib);
        const esimd::simd<uint32_t, 16> qhb = soa16_load_u8(sb, 66 + ib);

        esimd::simd<float, 16> sub_acc[8];
        for (int t = 0; t < nt; ++t) sub_acc[t] = 0.0f;

        for (int l = 0; l < 4; ++l) {
          const esimd::simd<uint32_t, 16> q0 = soa16_load_u8(sb, 2 + ib * 8 + 2 * l + 0);
          const esimd::simd<uint32_t, 16> q1 = soa16_load_u8(sb, 2 + ib * 8 + 2 * l + 1);
          const esimd::simd<uint32_t, 16> sg = soa16_load_u8(sb, 74 + ib * 4 + l);
          const esimd::simd<uint32_t, 16> i1 = q0 | ((qhb << (8 - 2 * l)) & 256u);
          const esimd::simd<uint32_t, 16> i2 = q1 | ((qhb << (7 - 2 * l)) & 256u);
          const esimd::simd<uint32_t, 16> g1 = esimd::gather<uint32_t, 16>(iq3s_grid, i1 * 4u);
          const esimd::simd<uint32_t, 16> g2 = esimd::gather<uint32_t, 16>(iq3s_grid, i2 * 4u);
          const int col_base = b * 256 + ib * 32 + l * 8;

          for (int j = 0; j < 4; ++j) {
            esimd::simd<float, 16> w0 = esimd::simd<float, 16>((g1 >> (8 * j)) & 0xFFu);
            esimd::simd<float, 16> w4 = esimd::simd<float, 16>((g2 >> (8 * j)) & 0xFFu);
            w0.merge(-w0, ((sg >> j) & 1u) != 0u);
            w4.merge(-w4, ((sg >> (j + 4)) & 1u) != 0u);
            for (int t = 0; t < nt; ++t) {
              const size_t r = use_tok_pos ? static_cast<size_t>(tok_pos[t]) : static_cast<size_t>(t);
              const bf16 *xr = x_base + r * static_cast<size_t>(cols) + static_cast<size_t>(col_base);
              const float x0 = static_cast<float>(xr[j]);
              const float x4 = static_cast<float>(xr[j + 4]);
              sub_acc[t] += w0 * x0 + w4 * x4;
            }
          }
        }
        for (int t = 0; t < nt; ++t) acc[t] += sub_acc[t] * db;
      }
    } else if constexpr (FmtId == 3) {
      // IQ2_S: 82 B = fp16 d (0..1), qs[32] (2..33), signs[32] (34..65), qh[8] (66..73), scales[8] (74..81)
      for (int ib = 0; ib < 8; ++ib) {
        const esimd::simd<uint32_t, 16> sc = soa16_load_u8(sb, 74 + ib);
        const esimd::simd<float, 16> db0 = d * (0.5f + esimd::simd<float, 16>(sc & 0xFu)) * 0.25f;
        const esimd::simd<float, 16> db1 = d * (0.5f + esimd::simd<float, 16>(sc >> 4)) * 0.25f;
        const esimd::simd<uint32_t, 16> qhb = soa16_load_u8(sb, 66 + ib);

        for (int l = 0; l < 4; ++l) {
          const esimd::simd<float, 16> dl = (l < 2) ? db0 : db1;
          const esimd::simd<uint32_t, 16> q0 = soa16_load_u8(sb, 2 + ib * 4 + l);
          const esimd::simd<uint32_t, 16> sg = soa16_load_u8(sb, 34 + ib * 4 + l);
          const esimd::simd<uint32_t, 16> gidx = q0 | ((qhb << (8 - 2 * l)) & 0x300u);
          const esimd::simd<uint32_t, 16> glo =
              esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(iq2s_grid), (gidx * 2u) * 4u);
          const esimd::simd<uint32_t, 16> ghi =
              esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(iq2s_grid), (gidx * 2u + 1u) * 4u);
          const int col_base = b * 256 + ib * 32 + l * 8;

          esimd::simd<float, 16> sub_acc[8];
          for (int t = 0; t < nt; ++t) sub_acc[t] = 0.0f;

          for (int j = 0; j < 4; ++j) {
            esimd::simd<float, 16> w0 = esimd::simd<float, 16>((glo >> (8 * j)) & 0xFFu);
            esimd::simd<float, 16> w4 = esimd::simd<float, 16>((ghi >> (8 * j)) & 0xFFu);
            w0.merge(-w0, ((sg >> j) & 1u) != 0u);
            w4.merge(-w4, ((sg >> (j + 4)) & 1u) != 0u);
            for (int t = 0; t < nt; ++t) {
              const size_t r = use_tok_pos ? static_cast<size_t>(tok_pos[t]) : static_cast<size_t>(t);
              const bf16 *xr = x_base + r * static_cast<size_t>(cols) + static_cast<size_t>(col_base);
              sub_acc[t] += w0 * static_cast<float>(xr[j]) + w4 * static_cast<float>(xr[j + 4]);
            }
          }
          for (int t = 0; t < nt; ++t) acc[t] += sub_acc[t] * dl;
        }
      }
    } else {
      // IQ2_XXS: 66 B = fp16 d (0..1), 8 * 8B sub-blocks (4B grid idx + 4B aux32: 4x7b sign idx + 4b scale)
      for (int ib = 0; ib < 8; ++ib) {
        const int base_off = 2 + 8 * ib;
        const esimd::simd<uint32_t, 16> a_lo =
            esimd::simd<uint32_t, 16>(esimd::block_load<uint16_t, 16>(sb + static_cast<size_t>((base_off + 4) >> 1) * 16u));
        const esimd::simd<uint32_t, 16> a_hi =
            esimd::simd<uint32_t, 16>(esimd::block_load<uint16_t, 16>(sb + static_cast<size_t>((base_off + 6) >> 1) * 16u));
        const esimd::simd<uint32_t, 16> a1 = a_lo | (a_hi << 16);
        const esimd::simd<float, 16> db = d * (0.5f + esimd::simd<float, 16>(a1 >> 28)) * 0.25f;

        esimd::simd<float, 16> sub_acc[8];
        for (int t = 0; t < nt; ++t) sub_acc[t] = 0.0f;

        for (int l = 0; l < 4; ++l) {
          const esimd::simd<uint32_t, 16> qidx = soa16_load_u8(sb, base_off + l);
          const esimd::simd<uint32_t, 16> sidx = (a1 >> (7 * l)) & 127u;
          const esimd::simd<uint32_t, 16> sg = esimd::gather<uint8_t, 16>(ksigns_128, sidx);
          const esimd::simd<uint32_t, 16> glo =
              esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(iq2xxs_grid), (qidx * 2u) * 4u);
          const esimd::simd<uint32_t, 16> ghi =
              esimd::gather<uint32_t, 16>(reinterpret_cast<const uint32_t *>(iq2xxs_grid), (qidx * 2u + 1u) * 4u);
          const int col_base = b * 256 + ib * 32 + l * 8;

          for (int j = 0; j < 4; ++j) {
            esimd::simd<float, 16> w0 = esimd::simd<float, 16>((glo >> (8 * j)) & 0xFFu);
            esimd::simd<float, 16> w4 = esimd::simd<float, 16>((ghi >> (8 * j)) & 0xFFu);
            w0.merge(-w0, ((sg >> j) & 1u) != 0u);
            w4.merge(-w4, ((sg >> (j + 4)) & 1u) != 0u);
            for (int t = 0; t < nt; ++t) {
              const size_t r = use_tok_pos ? static_cast<size_t>(tok_pos[t]) : static_cast<size_t>(t);
              const bf16 *xr = x_base + r * static_cast<size_t>(cols) + static_cast<size_t>(col_base);
              sub_acc[t] += w0 * static_cast<float>(xr[j]) + w4 * static_cast<float>(xr[j + 4]);
            }
          }
        }
        for (int t = 0; t < nt; ++t) acc[t] += sub_acc[t] * db;
      }
    }
  }
}

template <int FmtId>
void launch_iq_batched_impl(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                            const Hy41IqTablesDev &tables, const bf16 *lat_in, const Hy41IqBatchedJob *jobs_dev,
                            float swiglu_limit, bf16 *act_scratch, float *part_scratch, float *lat_out_f32,
                            bool has_zero, sycl::event ev_zero) {
  constexpr size_t kBlkU16 = (FmtId == 4) ? 55u : (FmtId == 3 ? 41u : 33u);
  const int h_nb = moe_hidden / 256;
  const int i_nb = moe_inter / 256;
  const int gu_tiles = moe_inter / 16;
  const int dn_tiles = moe_hidden / 16;

  // Stage A: gate_up + SwiGLU(limit) — 1 ESIMD thread per 16-row tile, reading each SOA-16 block ONCE across nt=1..8!
  const IqBatchedGuArgs ga{lat_in, jobs_dev, tables.iq3s_grid, tables.iq2s_grid, tables.iq2xxs_grid,
                           tables.ksigns_128, act_scratch, n_jobs, moe_hidden, moe_inter, swiglu_limit};
  sycl::event ev_gu = q.submit([&](sycl::handler &h) {
    h.parallel_for<Hy41IqGuK<FmtId>>(
        sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(gu_tiles)),
        [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
          const int j = static_cast<int>(id[0]);
          const int tile = static_cast<int>(id[1]);
          const Hy41IqBatchedJob job = ga.jobs[j];
          const int nt = job.n_tok;
          if (nt <= 0) return;

          const size_t tile_u16 = static_cast<size_t>(h_nb) * (kBlkU16 * 16u);
          const uint16_t *g_tile = job.gu_soa16 + static_cast<size_t>(tile) * tile_u16;
          const uint16_t *u_tile = job.gu_soa16 + static_cast<size_t>(tile + (ga.moe_inter / 16)) * tile_u16;

          esimd::simd<float, 16> g_acc[8];
          esimd::simd<float, 16> u_acc[8];
          iq_soa16_tile_dot<FmtId>(g_tile, ga.moe_hidden, nt, ga.lat_in, job.tok_pos, true,
                                   ga.iq3s_grid, ga.iq2s_grid, ga.iq2xxs_grid, ga.ksigns_128, g_acc);
          iq_soa16_tile_dot<FmtId>(u_tile, ga.moe_hidden, nt, ga.lat_in, job.tok_pos, true,
                                   ga.iq3s_grid, ga.iq2s_grid, ga.iq2xxs_grid, ga.ksigns_128, u_acc);

          bf16 *a_base = ga.act_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(ga.moe_inter);
          for (int t = 0; t < nt; ++t) {
            const esimd::simd<float, 16> act = esimd_hy41_swiglu16(g_acc[t], u_acc[t], ga.swiglu_limit);
            const esimd::simd<bf16, 16> act_b = act;
            esimd::block_store<bf16, 16>(
                a_base + static_cast<size_t>(t) * static_cast<size_t>(ga.moe_inter) + static_cast<size_t>(tile * 16),
                act_b);
          }
        });
  });

  // Stage B: down_proj * tok_w -> part_scratch [n_jobs * 8, moe_hidden]
  const IqBatchedDnArgs da{act_scratch, jobs_dev, tables.iq3s_grid, tables.iq2s_grid, tables.iq2xxs_grid,
                           tables.ksigns_128, part_scratch, n_jobs, moe_hidden, moe_inter};
  sycl::event ev_dn = q.submit([&](sycl::handler &h) {
    h.depends_on(ev_gu);
    h.parallel_for<Hy41IqDnK<FmtId>>(
        sycl::range<2>(static_cast<size_t>(n_jobs), static_cast<size_t>(dn_tiles)),
        [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
          const int j = static_cast<int>(id[0]);
          const int tile = static_cast<int>(id[1]);
          const Hy41IqBatchedJob job = da.jobs[j];
          const int nt = job.n_tok;
          if (nt <= 0) return;

          const size_t tile_u16 = static_cast<size_t>(i_nb) * (kBlkU16 * 16u);
          const uint16_t *d_tile = job.dn_soa16 + static_cast<size_t>(tile) * tile_u16;
          const bf16 *a_base = da.act_in + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_inter);

          esimd::simd<float, 16> d_acc[8];
          iq_soa16_tile_dot<FmtId>(d_tile, da.moe_inter, nt, a_base, nullptr, false,
                                   da.iq3s_grid, da.iq2s_grid, da.iq2xxs_grid, da.ksigns_128, d_acc);

          float *p_base = da.part_out + static_cast<size_t>(j) * 8u * static_cast<size_t>(da.moe_hidden);
          for (int t = 0; t < nt; ++t) {
            const esimd::simd<float, 16> weighted = d_acc[t] * job.tok_w[t];
            esimd::block_store<float, 16>(
                p_base + static_cast<size_t>(t) * static_cast<size_t>(da.moe_hidden) + static_cast<size_t>(tile * 16),
                weighted);
          }
        });
  });

  // Deterministic zero-atomic reduction into lat_out_f32 [total_rows, moe_hidden]
  q.submit([&](sycl::handler &h) {
    h.depends_on(ev_dn);
    if (has_zero) h.depends_on(ev_zero);
    h.parallel_for<Hy41IqReduceK<FmtId>>(
        sycl::range<2>(static_cast<size_t>(total_rows), static_cast<size_t>(moe_hidden)),
        [=](sycl::id<2> id) {
          const int r = static_cast<int>(id[0]);
          const int o = static_cast<int>(id[1]);
          float sum = lat_out_f32[static_cast<size_t>(r) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o)];
          for (int j = 0; j < n_jobs; ++j) {
            const int nt = jobs_dev[j].n_tok;
            for (int t = 0; t < nt; ++t) {
              if (jobs_dev[j].tok_pos[t] == r) {
                sum += part_scratch[(static_cast<size_t>(j) * 8u + static_cast<size_t>(t)) *
                                        static_cast<size_t>(moe_hidden) +
                                    static_cast<size_t>(o)];
              }
            }
          }
          lat_out_f32[static_cast<size_t>(r) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o)] = sum;
        });
  });
}

}  // namespace

void k_hy41_moe_iq_batched_esimd(sycl::queue &q, int total_rows, int n_jobs, int moe_hidden, int moe_inter,
                                 Hy41IqFmt fmt, const Hy41IqTablesDev &tables,
                                 const bf16 *lat_in, const Hy41IqBatchedJob *jobs_dev,
                                 float swiglu_limit, bf16 *act_scratch, float *part_scratch,
                                 float *lat_out_f32, bool zero_out) {
  if (total_rows <= 0) return;
  sycl::event ev_zero;
  bool has_zero = false;
  if (zero_out) {
    ev_zero = q.memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    has_zero = true;
  }
  if (n_jobs <= 0) return;
  if ((moe_hidden % 256) != 0 || (moe_inter % 256) != 0) {
    throw std::invalid_argument("k_hy41_moe_iq_batched_esimd: dims must be multiples of 256");
  }
  switch (fmt) {
    case Hy41IqFmt::iq3s:
      launch_iq_batched_impl<4>(q, total_rows, n_jobs, moe_hidden, moe_inter, tables, lat_in, jobs_dev,
                                swiglu_limit, act_scratch, part_scratch, lat_out_f32, has_zero, ev_zero);
      break;
    case Hy41IqFmt::iq2s:
      launch_iq_batched_impl<3>(q, total_rows, n_jobs, moe_hidden, moe_inter, tables, lat_in, jobs_dev,
                                swiglu_limit, act_scratch, part_scratch, lat_out_f32, has_zero, ev_zero);
      break;
    case Hy41IqFmt::iq2xxs:
      launch_iq_batched_impl<1>(q, total_rows, n_jobs, moe_hidden, moe_inter, tables, lat_in, jobs_dev,
                                swiglu_limit, act_scratch, part_scratch, lat_out_f32, has_zero, ev_zero);
      break;
    default:
      throw std::invalid_argument("k_hy41_moe_iq_batched_esimd: unsupported format");
  }
}

}  // namespace xenithium::arch::hy41
