// Xenithium · muse arch: mixed-precision Intel B70 SYCL kernels (Q8_0, Q4_K, Q5_K, Q6_K).
#include "mix_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "xenithium/kernels/gemm/onednn_pf.hpp"

namespace xenithium::arch::muse::mix {
namespace {

constexpr int kSg = 16;
constexpr int kSgPerWg = 4;
constexpr int kCols = 2;
using u32x4 = sycl::vec<uint32_t, 4>;

inline float bf16_round(float f) {
  uint32_t u = __builtin_bit_cast(uint32_t, f);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  return __builtin_bit_cast(float, u);
}

inline bf16 f2b(float f) { return bf16(f); }
inline float b2f(bf16 v) { return static_cast<float>(v); }
inline float lo_f(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
inline float hi_f(uint32_t w) { return __builtin_bit_cast(float, w & 0xffff0000u); }
inline float half_u16(uint16_t h) { return static_cast<float>(__builtin_bit_cast(sycl::half, h)); }
inline float read_f16_le(const uint8_t *p) {
  const uint16_t h = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
  return half_u16(h);
}

inline float butterfly16(sycl::sub_group sg, float v) {
  v += sycl::permute_group_by_xor(sg, v, 8);
  v += sycl::permute_group_by_xor(sg, v, 4);
  v += sycl::permute_group_by_xor(sg, v, 2);
  v += sycl::permute_group_by_xor(sg, v, 1);
  return v;
}

inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t &sc, uint8_t &m) {
  if (j < 4) {
    sc = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    sc = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

inline float q8_wdec_byte(uint32_t word, int byte, float d) {
  const int8_t q = static_cast<int8_t>((word >> (8 * byte)) & 0xffu);
  return bf16_round(static_cast<float>(static_cast<int32_t>(q)) * d);
}

// Lookup a single element (row, col) from a repacked tile-contiguous Q8_0 matrix.
inline float q8_elem(const uint8_t *w, size_t row_bytes, int row, int col) {
  const int p = col >> 8;
  const int bi = (col >> 7) & 1;
  const int el = col & 127;
  const int l = el >> 3;
  const int e = el & 7;
  const int g = l >> 2;
  const uint8_t *rec = w + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(p) * kQ8RecBytes;
  const int8_t q = static_cast<int8_t>(rec[16 * l + 8 * bi + e]);
  const float d = read_f16_le(rec + 256 + 4 * g + 2 * bi);
  return bf16_round(static_cast<float>(static_cast<int32_t>(q)) * d);
}

// ---- Q8_0 Embed + RMSNorm ------------------------------------------------------------------------
class MixEmbedNormQ8K;
class MixEmbedRowsQ8K;

// ---- Q8_0 GEMV (tile-contiguous 272 B / 256-elem records) ----------------------------------------
template <int RP> class MixQ8GemvK;

template <int RP>
sycl::event launch_q8_gemv(sycl::queue &q, const MixMat &w, const bf16 *a, float *out, int rows, int ldc) {
  const int n = w.n, k = w.k;
  const int npair = k / 256;
  const size_t rowb = w.row_bytes;
  const uint8_t *wq = w.w;
  const uint16_t *xb_all = reinterpret_cast<const uint16_t *>(a);
  const bool x_aligned = (reinterpret_cast<uintptr_t>(a) & 15u) == 0;
  const int slots = (n + kCols - 1) / kCols;
  const int ncg = (slots + kSgPerWg - 1) / kSgPerWg;
  const int npass = (rows + RP - 1) / RP;
  const size_t wgs = static_cast<size_t>(ncg) * static_cast<size_t>(npass);
  constexpr int kUP = 2;

  return q.parallel_for<MixQ8GemvK<RP>>(
      sycl::nd_range<1>(wgs * kSgPerWg * kSg, kSgPerWg * kSg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int pass = static_cast<int>(g % npass);
        const int cgrp = static_cast<int>(g / npass);
        const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());
        const int r0 = pass * RP;
        const int nr = (rows - r0 < RP) ? (rows - r0) : RP;
        const int64_t j0 = slot * kCols < n ? slot * kCols : (n - 1);
        const uint8_t *wr[kCols];
        wr[0] = wq + static_cast<size_t>(j0) * rowb;
        wr[1] = wq + static_cast<size_t>(j0 + 1 < n ? j0 + 1 : j0) * rowb;
        const uint16_t *xb = xb_all + static_cast<int64_t>(r0) * k;

        float acc[kCols][RP];
#pragma unroll
        for (int c = 0; c < kCols; ++c)
#pragma unroll
          for (int r = 0; r < RP; ++r) acc[c][r] = 0.0f;

        for (int p0 = 0; p0 < npair; p0 += kUP) {
          u32x4 qv[kUP][kCols];
          uint32_t sc[kUP][kCols];
#pragma unroll
          for (int u = 0; u < kUP; ++u) {
            const int p = (p0 + u < npair) ? (p0 + u) : (npair - 1);
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              const uint8_t *rec = wr[c] + static_cast<size_t>(p) * kQ8RecBytes;
              qv[u][c] = *reinterpret_cast<const u32x4 *>(rec + 16 * lane);
              sc[u][c] = *reinterpret_cast<const uint32_t *>(rec + 256 + 4 * (lane >> 2));
            }
          }
#pragma unroll
          for (int u = 0; u < kUP; ++u) {
            if (p0 + u >= npair) continue;
            const int p = p0 + u;
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
              const int base = 256 * p + 128 * bi + 8 * lane;
              float wf[kCols][8];
#pragma unroll
              for (int c = 0; c < kCols; ++c) {
                const uint16_t dh = static_cast<uint16_t>(bi == 0 ? (sc[u][c] & 0xffffu) : (sc[u][c] >> 16));
                const float d = half_u16(dh);
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                  for (int b = 0; b < 4; ++b) wf[c][4 * i + b] = q8_wdec_byte(qv[u][c][2 * bi + i], b, d);
              }
#pragma unroll
              for (int r = 0; r < RP; ++r) {
                if (r < nr) {
                  float xf[8];
                  const uint16_t *xr = xb + static_cast<int64_t>(r) * k + base;
                  if (x_aligned) {
                    const u32x4 xv = *reinterpret_cast<const u32x4 *>(xr);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                      xf[2 * i] = lo_f(xv[i]);
                      xf[2 * i + 1] = hi_f(xv[i]);
                    }
                  } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) xf[i] = lo_f(static_cast<uint32_t>(xr[i]));
                  }
#pragma unroll
                  for (int e = 0; e < 8; ++e)
#pragma unroll
                    for (int c = 0; c < kCols; ++c) acc[c][r] += xf[e] * wf[c][e];
                }
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < RP; ++r) {
          float v[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) v[c] = butterfly16(sg, acc[c][r]);
          if (lane == 0 && r < nr) {
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              const int64_t j = slot * kCols + c;
              if (j < n) out[static_cast<int64_t>(r0 + r) * ldc + j] = v[c];
            }
          }
        }
      });
}

// ---- Q4_K GEMV (144 B / 256-elem ggml super-blocks) ----------------------------------------------
template <int RP> class MixQ4KGemvK;

template <int RP>
sycl::event launch_q4k_gemv(sycl::queue &q, const MixMat &w, const bf16 *a, float *out, int rows, int ldc) {
  const int n = w.n, k = w.k;
  const int nb = k / 256;
  const size_t rowb = w.row_bytes;
  const uint8_t *wq = w.w;
  const int slots = (n + kCols - 1) / kCols;
  const int ncg = (slots + kSgPerWg - 1) / kSgPerWg;
  const int npass = (rows + RP - 1) / RP;
  const size_t wgs = static_cast<size_t>(ncg) * static_cast<size_t>(npass);

  return q.parallel_for<MixQ4KGemvK<RP>>(
      sycl::nd_range<1>(wgs * kSgPerWg * kSg, kSgPerWg * kSg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int pass = static_cast<int>(g % npass);
        const int cgrp = static_cast<int>(g / npass);
        const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());
        const int r0 = pass * RP;
        const int nr = (rows - r0 < RP) ? (rows - r0) : RP;
        const int64_t j0 = slot * kCols < n ? slot * kCols : (n - 1);
        const uint8_t *wr[kCols];
        wr[0] = wq + static_cast<size_t>(j0) * rowb;
        wr[1] = wq + static_cast<size_t>(j0 + 1 < n ? j0 + 1 : j0) * rowb;
        const bf16 *ab = a + static_cast<int64_t>(r0) * k;

        float acc[kCols][RP];
#pragma unroll
        for (int c = 0; c < kCols; ++c)
#pragma unroll
          for (int r = 0; r < RP; ++r) acc[c][r] = 0.0f;

        const int l0 = 2 * lane;
        for (int b = 0; b < nb; ++b) {
          float dv[kCols], dmv[kCols];
          const uint8_t *sc_p[kCols];
          const uint8_t *qs_p[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            const uint8_t *blk = wr[c] + static_cast<size_t>(b) * kQ4KBlockBytes;
            dv[c] = read_f16_le(blk + 0);
            dmv[c] = read_f16_le(blk + 2);
            sc_p[c] = blk + 4;
            qs_p[c] = blk + 16;
          }
#pragma unroll
          for (int grp = 0; grp < 4; ++grp) {
            float wlo[kCols][2], whi[kCols][2];
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              uint8_t s1, m1, s2, m2;
              get_scale_min_k4(2 * grp, sc_p[c], s1, m1);
              get_scale_min_k4(2 * grp + 1, sc_p[c], s2, m2);
              const float d1 = dv[c] * static_cast<float>(s1);
              const float min1 = dmv[c] * static_cast<float>(m1);
              const float d2 = dv[c] * static_cast<float>(s2);
              const float min2 = dmv[c] * static_cast<float>(m2);
              const uint8_t q0 = qs_p[c][32 * grp + l0];
              const uint8_t q1 = qs_p[c][32 * grp + l0 + 1];
              wlo[c][0] = bf16_round(d1 * static_cast<float>(q0 & 0x0Fu) - min1);
              wlo[c][1] = bf16_round(d1 * static_cast<float>(q1 & 0x0Fu) - min1);
              whi[c][0] = bf16_round(d2 * static_cast<float>(q0 >> 4) - min2);
              whi[c][1] = bf16_round(d2 * static_cast<float>(q1 >> 4) - min2);
            }
            const int base_lo = 256 * b + 64 * grp + l0;
            const int base_hi = base_lo + 32;
#pragma unroll
            for (int r = 0; r < RP; ++r) {
              if (r < nr) {
                const bf16 *ar = ab + static_cast<int64_t>(r) * k;
                const float xlo0 = b2f(ar[base_lo]);
                const float xlo1 = b2f(ar[base_lo + 1]);
                const float xhi0 = b2f(ar[base_hi]);
                const float xhi1 = b2f(ar[base_hi + 1]);
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
                  acc[c][r] += xlo0 * wlo[c][0] + xlo1 * wlo[c][1] + xhi0 * whi[c][0] + xhi1 * whi[c][1];
                }
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < RP; ++r) {
          float v[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) v[c] = butterfly16(sg, acc[c][r]);
          if (lane == 0 && r < nr) {
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              const int64_t j = slot * kCols + c;
              if (j < n) out[static_cast<int64_t>(r0 + r) * ldc + j] = v[c];
            }
          }
        }
      });
}

// ---- Q5_K GEMV (176 B / 256-elem ggml super-blocks) ----------------------------------------------
template <int RP> class MixQ5KGemvK;

template <int RP>
sycl::event launch_q5k_gemv(sycl::queue &q, const MixMat &w, const bf16 *a, float *out, int rows, int ldc) {
  const int n = w.n, k = w.k;
  const int nb = k / 256;
  const size_t rowb = w.row_bytes;
  const uint8_t *wq = w.w;
  const int slots = (n + kCols - 1) / kCols;
  const int ncg = (slots + kSgPerWg - 1) / kSgPerWg;
  const int npass = (rows + RP - 1) / RP;
  const size_t wgs = static_cast<size_t>(ncg) * static_cast<size_t>(npass);

  return q.parallel_for<MixQ5KGemvK<RP>>(
      sycl::nd_range<1>(wgs * kSgPerWg * kSg, kSgPerWg * kSg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int pass = static_cast<int>(g % npass);
        const int cgrp = static_cast<int>(g / npass);
        const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());
        const int r0 = pass * RP;
        const int nr = (rows - r0 < RP) ? (rows - r0) : RP;
        const int64_t j0 = slot * kCols < n ? slot * kCols : (n - 1);
        const uint8_t *wr[kCols];
        wr[0] = wq + static_cast<size_t>(j0) * rowb;
        wr[1] = wq + static_cast<size_t>(j0 + 1 < n ? j0 + 1 : j0) * rowb;
        const bf16 *ab = a + static_cast<int64_t>(r0) * k;

        float acc[kCols][RP];
#pragma unroll
        for (int c = 0; c < kCols; ++c)
#pragma unroll
          for (int r = 0; r < RP; ++r) acc[c][r] = 0.0f;

        const int l0 = 2 * lane;
        for (int b = 0; b < nb; ++b) {
          float dv[kCols], dmv[kCols];
          const uint8_t *sc_p[kCols];
          const uint8_t *qh_p[kCols];
          const uint8_t *qs_p[kCols];
          uint8_t h0[kCols], h1[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            const uint8_t *blk = wr[c] + static_cast<size_t>(b) * kQ5KBlockBytes;
            dv[c] = read_f16_le(blk + 0);
            dmv[c] = read_f16_le(blk + 2);
            sc_p[c] = blk + 4;
            qh_p[c] = blk + 16;
            qs_p[c] = blk + 48;
            h0[c] = qh_p[c][l0];
            h1[c] = qh_p[c][l0 + 1];
          }
#pragma unroll
          for (int grp = 0; grp < 4; ++grp) {
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * grp));
            const uint8_t u2 = static_cast<uint8_t>(1u << (2 * grp + 1));
            float wlo[kCols][2], whi[kCols][2];
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              uint8_t s1, m1, s2, m2;
              get_scale_min_k4(2 * grp, sc_p[c], s1, m1);
              get_scale_min_k4(2 * grp + 1, sc_p[c], s2, m2);
              const float d1 = dv[c] * static_cast<float>(s1);
              const float min1 = dmv[c] * static_cast<float>(m1);
              const float d2 = dv[c] * static_cast<float>(s2);
              const float min2 = dmv[c] * static_cast<float>(m2);
              const uint8_t q0 = qs_p[c][32 * grp + l0];
              const uint8_t q1 = qs_p[c][32 * grp + l0 + 1];
              const int v_lo0 = static_cast<int>(q0 & 0x0Fu) + ((h0[c] & u1) ? 16 : 0);
              const int v_lo1 = static_cast<int>(q1 & 0x0Fu) + ((h1[c] & u1) ? 16 : 0);
              const int v_hi0 = static_cast<int>(q0 >> 4) + ((h0[c] & u2) ? 16 : 0);
              const int v_hi1 = static_cast<int>(q1 >> 4) + ((h1[c] & u2) ? 16 : 0);
              wlo[c][0] = bf16_round(d1 * static_cast<float>(v_lo0) - min1);
              wlo[c][1] = bf16_round(d1 * static_cast<float>(v_lo1) - min1);
              whi[c][0] = bf16_round(d2 * static_cast<float>(v_hi0) - min2);
              whi[c][1] = bf16_round(d2 * static_cast<float>(v_hi1) - min2);
            }
            const int base_lo = 256 * b + 64 * grp + l0;
            const int base_hi = base_lo + 32;
#pragma unroll
            for (int r = 0; r < RP; ++r) {
              if (r < nr) {
                const bf16 *ar = ab + static_cast<int64_t>(r) * k;
                const float xlo0 = b2f(ar[base_lo]);
                const float xlo1 = b2f(ar[base_lo + 1]);
                const float xhi0 = b2f(ar[base_hi]);
                const float xhi1 = b2f(ar[base_hi + 1]);
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
                  acc[c][r] += xlo0 * wlo[c][0] + xlo1 * wlo[c][1] + xhi0 * whi[c][0] + xhi1 * whi[c][1];
                }
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < RP; ++r) {
          float v[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) v[c] = butterfly16(sg, acc[c][r]);
          if (lane == 0 && r < nr) {
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              const int64_t j = slot * kCols + c;
              if (j < n) out[static_cast<int64_t>(r0 + r) * ldc + j] = v[c];
            }
          }
        }
      });
}

// ---- Q6_K GEMV (210 B / 256-elem ggml super-blocks) ----------------------------------------------
template <int RP> class MixQ6KGemvK;

template <int RP>
sycl::event launch_q6k_gemv(sycl::queue &q, const MixMat &w, const bf16 *a, float *out, int rows, int ldc) {
  const int n = w.n, k = w.k;
  const int nb = k / 256;
  const size_t rowb = w.row_bytes;
  const uint8_t *wq = w.w;
  const int slots = (n + kCols - 1) / kCols;
  const int ncg = (slots + kSgPerWg - 1) / kSgPerWg;
  const int npass = (rows + RP - 1) / RP;
  const size_t wgs = static_cast<size_t>(ncg) * static_cast<size_t>(npass);

  return q.parallel_for<MixQ6KGemvK<RP>>(
      sycl::nd_range<1>(wgs * kSgPerWg * kSg, kSgPerWg * kSg),
      [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int64_t g = static_cast<int64_t>(it.get_group(0));
        const int pass = static_cast<int>(g % npass);
        const int cgrp = static_cast<int>(g / npass);
        const int64_t slot = static_cast<int64_t>(cgrp) * kSgPerWg + static_cast<int64_t>(sg.get_group_linear_id());
        const int r0 = pass * RP;
        const int nr = (rows - r0 < RP) ? (rows - r0) : RP;
        const int64_t j0 = slot * kCols < n ? slot * kCols : (n - 1);
        const uint8_t *wr[kCols];
        wr[0] = wq + static_cast<size_t>(j0) * rowb;
        wr[1] = wq + static_cast<size_t>(j0 + 1 < n ? j0 + 1 : j0) * rowb;
        const bf16 *ab = a + static_cast<int64_t>(r0) * k;

        float acc[kCols][RP];
#pragma unroll
        for (int c = 0; c < kCols; ++c)
#pragma unroll
          for (int r = 0; r < RP; ++r) acc[c][r] = 0.0f;

        const int l0 = 2 * lane;
        const int is = l0 >> 4;  // 0 for lane 0..7, 1 for lane 8..15 (same for l0 and l0+1!)
        for (int b = 0; b < nb; ++b) {
          float dv[kCols];
          const uint8_t *ql_p[kCols];
          const uint8_t *qh_p[kCols];
          const int8_t *sc_p[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            const uint8_t *blk = wr[c] + static_cast<size_t>(b) * kQ6KBlockBytes;
            ql_p[c] = blk + 0;
            qh_p[c] = blk + 128;
            sc_p[c] = reinterpret_cast<const int8_t *>(blk + 192);
            dv[c] = read_f16_le(blk + 208);
          }
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            float wv[kCols][4][2];
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              const uint8_t *ql = ql_p[c] + 64 * half;
              const uint8_t *qh = qh_p[c] + 32 * half;
              const int8_t *sc = sc_p[c] + 8 * half;
              const float d = dv[c];
              const float s0 = d * static_cast<float>(sc[is + 0]);
              const float s2 = d * static_cast<float>(sc[is + 2]);
              const float s4 = d * static_cast<float>(sc[is + 4]);
              const float s6 = d * static_cast<float>(sc[is + 6]);
#pragma unroll
              for (int t = 0; t < 2; ++t) {
                const int l = l0 + t;
                const uint8_t ql_a = ql[l];
                const uint8_t ql_b = ql[l + 32];
                const uint8_t qh_v = qh[l];
                const int q1 = static_cast<int>((ql_a & 0x0Fu) | (((qh_v >> 0) & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql_b & 0x0Fu) | (((qh_v >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql_a >> 4) | (((qh_v >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql_b >> 4) | (((qh_v >> 6) & 3u) << 4)) - 32;
                wv[c][0][t] = bf16_round(s0 * static_cast<float>(q1));
                wv[c][1][t] = bf16_round(s2 * static_cast<float>(q2));
                wv[c][2][t] = bf16_round(s4 * static_cast<float>(q3));
                wv[c][3][t] = bf16_round(s6 * static_cast<float>(q4));
              }
            }
            const int base = 256 * b + 128 * half + l0;
#pragma unroll
            for (int r = 0; r < RP; ++r) {
              if (r < nr) {
                const bf16 *ar = ab + static_cast<int64_t>(r) * k;
                float xv[4][2];
#pragma unroll
                for (int q_i = 0; q_i < 4; ++q_i) {
                  xv[q_i][0] = b2f(ar[base + 32 * q_i]);
                  xv[q_i][1] = b2f(ar[base + 32 * q_i + 1]);
                }
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
#pragma unroll
                  for (int q_i = 0; q_i < 4; ++q_i) {
                    acc[c][r] += xv[q_i][0] * wv[c][q_i][0] + xv[q_i][1] * wv[c][q_i][1];
                  }
                }
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < RP; ++r) {
          float v[kCols];
#pragma unroll
          for (int c = 0; c < kCols; ++c) v[c] = butterfly16(sg, acc[c][r]);
          if (lane == 0 && r < nr) {
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              const int64_t j = slot * kCols + c;
              if (j < n) out[static_cast<int64_t>(r0 + r) * ldc + j] = v[c];
            }
          }
        }
      });
}

// ---- Tiled Dequant-to-BF16 kernels (for oneDNN BF16 XMX prefill) ---------------------------------
class MixDeqQ8K;
class MixDeqQ4KK;
class MixDeqQ5KK;
class MixDeqQ6KK;

}  // namespace

MixFmt fmt_from_row_bytes(int k, size_t row_bytes) {
  if (k <= 0 || (k % 256) != 0)
    throw std::invalid_argument("muse mix: k=" + std::to_string(k) + " must be a positive multiple of 256");
  const size_t nb = static_cast<size_t>(k / 256);
  if (row_bytes == nb * kQ8RecBytes) return MixFmt::q8_0;
  if (row_bytes == nb * kQ6KBlockBytes) return MixFmt::q6_k;
  if (row_bytes == nb * kQ5KBlockBytes) return MixFmt::q5_k;
  if (row_bytes == nb * kQ4KBlockBytes) return MixFmt::q4_k;
  throw std::invalid_argument("muse mix: unrecognized row_bytes=" + std::to_string(row_bytes) +
                              " for k=" + std::to_string(k));
}

const char *fmt_name(MixFmt fmt) {
  switch (fmt) {
    case MixFmt::q8_0: return "Q8_0";
    case MixFmt::q4_k: return "Q4_K";
    case MixFmt::q5_k: return "Q5_K";
    case MixFmt::q6_k: return "Q6_K";
    default: return "none";
  }
}

void q8_repack_host(const uint8_t *src, int n, int k, uint8_t *dst) {
  if (n <= 0 || k <= 0 || (k % 256) != 0)
    throw std::invalid_argument("q8_repack_host: invalid shape");
  const size_t src_row = static_cast<size_t>(k / 32) * 34;
  const size_t dst_row = static_cast<size_t>(k / 256) * kQ8RecBytes;
  const int npair = k / 256;
  for (int j = 0; j < n; ++j) {
    const uint8_t *s = src + static_cast<size_t>(j) * src_row;
    uint8_t *d = dst + static_cast<size_t>(j) * dst_row;
    for (int p = 0; p < npair; ++p) {
      uint8_t *rec = d + static_cast<size_t>(p) * kQ8RecBytes;
      for (int bi = 0; bi < 2; ++bi) {
        for (int l = 0; l < 16; ++l) {
          for (int e = 0; e < 8; ++e) {
            const int el = 8 * l + e;
            const uint8_t *blk = s + static_cast<size_t>(4 * (2 * p + bi) + (el >> 5)) * 34;
            rec[16 * l + 8 * bi + e] = blk[2 + (el & 31)];
          }
        }
        for (int g = 0; g < 4; ++g) {
          const uint8_t *blk = s + static_cast<size_t>(4 * (2 * p + bi) + g) * 34;
          rec[256 + 4 * g + 2 * bi] = blk[0];
          rec[256 + 4 * g + 2 * bi + 1] = blk[1];
        }
      }
    }
  }
}

sycl::event embed_norm_q8(sycl::queue &q, const MixMat &embed, const int32_t *ids, int rows, float eps, bf16 *res) {
  if (embed.fmt != MixFmt::q8_0 || !embed.w || rows < 1)
    throw std::invalid_argument("embed_norm_q8: invalid embed matrix");
  const int D = embed.k;
  if (D <= 0 || D > 8192) throw std::invalid_argument("embed_norm_q8: hidden dim out of range");
  const uint8_t *wq = embed.w;
  const size_t rowb = embed.row_bytes;
  return q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float, 1> red(sycl::range<1>(256), cgh);
    cgh.parallel_for<MixEmbedNormQ8K>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * 256, 256), [=](sycl::nd_item<1> it) {
          const int tid = static_cast<int>(it.get_local_id(0));
          const int row = static_cast<int>(it.get_group(0));
          const int tok = ids[row];
          const int per = (D + 255) / 256;
          float ss = 0.0f;
          float vals[32];
          int n = 0;
          for (int i = 0; i < per && n < 32; ++i, ++n) {
            const int j = tid + i * 256;
            const float v = j < D ? q8_elem(wq, rowb, tok, j) : 0.0f;
            vals[n] = v;
            ss += v * v;
          }
          red[tid] = ss;
          sycl::group_barrier(it.get_group());
          for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) red[tid] += red[tid + stride];
            sycl::group_barrier(it.get_group());
          }
          const float inv = 1.0f / sycl::sqrt(red[0] / static_cast<float>(D) + eps);
          for (int i = 0; i < n; ++i) {
            const int j = tid + i * 256;
            if (j < D) res[static_cast<size_t>(row) * D + j] = f2b(vals[i] * inv);
          }
        });
  });
}

sycl::event embed_rows_q8(sycl::queue &q, const MixMat &embed, const int32_t *ids, int rows, bf16 *out) {
  if (embed.fmt != MixFmt::q8_0 || !embed.w || rows < 1)
    throw std::invalid_argument("embed_rows_q8: invalid embed matrix");
  const int D = embed.k;
  const uint8_t *wq = embed.w;
  const size_t rowb = embed.row_bytes;
  return q.parallel_for<MixEmbedRowsQ8K>(
      sycl::range<2>(static_cast<size_t>(rows), static_cast<size_t>(D)), [=](sycl::id<2> ix) {
        const int row = static_cast<int>(ix[0]);
        const int j = static_cast<int>(ix[1]);
        out[static_cast<size_t>(row) * D + j] = f2b(q8_elem(wq, rowb, ids[row], j));
      });
}

sycl::event mix_gemv(sycl::queue &q, const MixMat &w, const bf16 *a, float *out, int rows, int ldc) {
  if (!w.valid() || rows < 1 || w.n < 1 || w.k < 256 || (w.k % 256) != 0 || ldc < w.n)
    throw std::invalid_argument("mix_gemv: invalid arguments");
  switch (w.fmt) {
    case MixFmt::q8_0:
      if (rows <= 1) return launch_q8_gemv<1>(q, w, a, out, rows, ldc);
      if (rows <= 4) return launch_q8_gemv<4>(q, w, a, out, rows, ldc);
      return launch_q8_gemv<8>(q, w, a, out, rows, ldc);
    case MixFmt::q4_k:
      if (rows <= 1) return launch_q4k_gemv<1>(q, w, a, out, rows, ldc);
      if (rows <= 4) return launch_q4k_gemv<4>(q, w, a, out, rows, ldc);
      return launch_q4k_gemv<8>(q, w, a, out, rows, ldc);
    case MixFmt::q5_k:
      if (rows <= 1) return launch_q5k_gemv<1>(q, w, a, out, rows, ldc);
      if (rows <= 4) return launch_q5k_gemv<4>(q, w, a, out, rows, ldc);
      return launch_q5k_gemv<8>(q, w, a, out, rows, ldc);
    case MixFmt::q6_k:
      if (rows <= 1) return launch_q6k_gemv<1>(q, w, a, out, rows, ldc);
      if (rows <= 4) return launch_q6k_gemv<4>(q, w, a, out, rows, ldc);
      return launch_q6k_gemv<8>(q, w, a, out, rows, ldc);
    default:
      throw std::invalid_argument("mix_gemv: unsupported format");
  }
}

sycl::event mix_dequant_tile(sycl::queue &q, const MixMat &w, int n0, int nt, bf16 *dst) {
  if (!w.valid() || n0 < 0 || nt < 1 || n0 + nt > w.n || w.k < 256 || (w.k % 256) != 0)
    throw std::invalid_argument("mix_dequant_tile: invalid tile range");
  const int k = w.k;
  const int nb = k / 256;
  const size_t rowb = w.row_bytes;
  const uint8_t *base_w = w.w + static_cast<size_t>(n0) * rowb;
  const size_t total_blks = static_cast<size_t>(nt) * static_cast<size_t>(nb);

  // Each 256-elem block is dequantized by 16 work-items (one SIMD16 sub-group).
  constexpr int kWg = 256;  // 16 blocks per work-group
  const size_t global = ((total_blks * 16 + kWg - 1) / kWg) * kWg;

  if (w.fmt == MixFmt::q8_0) {
    return q.parallel_for<MixDeqQ8K>(
        sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const size_t gid = it.get_global_linear_id();
          const size_t blk_idx = gid >> 4;
          const int lane = static_cast<int>(gid & 15u);
          if (blk_idx >= total_blks) return;
          const size_t r = blk_idx / static_cast<size_t>(nb);
          const int p = static_cast<int>(blk_idx % static_cast<size_t>(nb));
          const uint8_t *rec = base_w + r * rowb + static_cast<size_t>(p) * kQ8RecBytes;
          const u32x4 qv = *reinterpret_cast<const u32x4 *>(rec + 16 * lane);
          const uint32_t sc = *reinterpret_cast<const uint32_t *>(rec + 256 + 4 * (lane >> 2));
          bf16 *out = dst + r * static_cast<size_t>(k) + static_cast<size_t>(p) * 256;
#pragma unroll
          for (int bi = 0; bi < 2; ++bi) {
            const float d = half_u16(static_cast<uint16_t>(bi == 0 ? (sc & 0xffffu) : (sc >> 16)));
            bf16 *ob = out + 128 * bi + 8 * lane;
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
              for (int b = 0; b < 4; ++b) ob[4 * i + b] = f2b(q8_wdec_byte(qv[2 * bi + i], b, d));
          }
        });
  }
  if (w.fmt == MixFmt::q4_k) {
    return q.parallel_for<MixDeqQ4KK>(
        sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const size_t gid = it.get_global_linear_id();
          const size_t blk_idx = gid >> 4;
          const int lane = static_cast<int>(gid & 15u);
          if (blk_idx >= total_blks) return;
          const size_t r = blk_idx / static_cast<size_t>(nb);
          const int p = static_cast<int>(blk_idx % static_cast<size_t>(nb));
          const uint8_t *blk = base_w + r * rowb + static_cast<size_t>(p) * kQ4KBlockBytes;
          const float d = read_f16_le(blk + 0);
          const float dmin = read_f16_le(blk + 2);
          const uint8_t *sc_p = blk + 4;
          const uint8_t *qs_p = blk + 16;
          bf16 *out = dst + r * static_cast<size_t>(k) + static_cast<size_t>(p) * 256;
          const int l0 = 2 * lane;
#pragma unroll
          for (int grp = 0; grp < 4; ++grp) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4(2 * grp, sc_p, s1, m1);
            get_scale_min_k4(2 * grp + 1, sc_p, s2, m2);
            const float d1 = d * static_cast<float>(s1), min1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(s2), min2 = dmin * static_cast<float>(m2);
            const uint8_t q0 = qs_p[32 * grp + l0];
            const uint8_t q1 = qs_p[32 * grp + l0 + 1];
            out[64 * grp + l0] = f2b(d1 * static_cast<float>(q0 & 0x0Fu) - min1);
            out[64 * grp + l0 + 1] = f2b(d1 * static_cast<float>(q1 & 0x0Fu) - min1);
            out[64 * grp + 32 + l0] = f2b(d2 * static_cast<float>(q0 >> 4) - min2);
            out[64 * grp + 32 + l0 + 1] = f2b(d2 * static_cast<float>(q1 >> 4) - min2);
          }
        });
  }
  if (w.fmt == MixFmt::q5_k) {
    return q.parallel_for<MixDeqQ5KK>(
        sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const size_t gid = it.get_global_linear_id();
          const size_t blk_idx = gid >> 4;
          const int lane = static_cast<int>(gid & 15u);
          if (blk_idx >= total_blks) return;
          const size_t r = blk_idx / static_cast<size_t>(nb);
          const int p = static_cast<int>(blk_idx % static_cast<size_t>(nb));
          const uint8_t *blk = base_w + r * rowb + static_cast<size_t>(p) * kQ5KBlockBytes;
          const float d = read_f16_le(blk + 0);
          const float dmin = read_f16_le(blk + 2);
          const uint8_t *sc_p = blk + 4;
          const uint8_t *qh_p = blk + 16;
          const uint8_t *qs_p = blk + 48;
          bf16 *out = dst + r * static_cast<size_t>(k) + static_cast<size_t>(p) * 256;
          const int l0 = 2 * lane;
          const uint8_t h0 = qh_p[l0];
          const uint8_t h1 = qh_p[l0 + 1];
#pragma unroll
          for (int grp = 0; grp < 4; ++grp) {
            uint8_t s1, m1, s2, m2;
            get_scale_min_k4(2 * grp, sc_p, s1, m1);
            get_scale_min_k4(2 * grp + 1, sc_p, s2, m2);
            const float d1 = d * static_cast<float>(s1), min1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(s2), min2 = dmin * static_cast<float>(m2);
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * grp));
            const uint8_t u2 = static_cast<uint8_t>(1u << (2 * grp + 1));
            const uint8_t q0 = qs_p[32 * grp + l0];
            const uint8_t q1 = qs_p[32 * grp + l0 + 1];
            out[64 * grp + l0] = f2b(d1 * static_cast<float>(static_cast<int>(q0 & 0x0Fu) + ((h0 & u1) ? 16 : 0)) - min1);
            out[64 * grp + l0 + 1] = f2b(d1 * static_cast<float>(static_cast<int>(q1 & 0x0Fu) + ((h1 & u1) ? 16 : 0)) - min1);
            out[64 * grp + 32 + l0] = f2b(d2 * static_cast<float>(static_cast<int>(q0 >> 4) + ((h0 & u2) ? 16 : 0)) - min2);
            out[64 * grp + 32 + l0 + 1] = f2b(d2 * static_cast<float>(static_cast<int>(q1 >> 4) + ((h1 & u2) ? 16 : 0)) - min2);
          }
        });
  }
  if (w.fmt == MixFmt::q6_k) {
    return q.parallel_for<MixDeqQ6KK>(
        sycl::nd_range<1>(global, kWg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          const size_t gid = it.get_global_linear_id();
          const size_t blk_idx = gid >> 4;
          const int lane = static_cast<int>(gid & 15u);
          if (blk_idx >= total_blks) return;
          const size_t r = blk_idx / static_cast<size_t>(nb);
          const int p = static_cast<int>(blk_idx % static_cast<size_t>(nb));
          const uint8_t *blk = base_w + r * rowb + static_cast<size_t>(p) * kQ6KBlockBytes;
          const uint8_t *ql_p = blk + 0;
          const uint8_t *qh_p = blk + 128;
          const int8_t *sc_p = reinterpret_cast<const int8_t *>(blk + 192);
          const float d = read_f16_le(blk + 208);
          bf16 *out = dst + r * static_cast<size_t>(k) + static_cast<size_t>(p) * 256;
          const int l0 = 2 * lane;
          const int is = l0 >> 4;
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const uint8_t *ql = ql_p + 64 * half;
            const uint8_t *qh = qh_p + 32 * half;
            const int8_t *sc = sc_p + 8 * half;
            const float s0 = d * static_cast<float>(sc[is + 0]);
            const float s2 = d * static_cast<float>(sc[is + 2]);
            const float s4 = d * static_cast<float>(sc[is + 4]);
            const float s6 = d * static_cast<float>(sc[is + 6]);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              const int l = l0 + t;
              const uint8_t ql_a = ql[l];
              const uint8_t ql_b = ql[l + 32];
              const uint8_t qh_v = qh[l];
              const int q1 = static_cast<int>((ql_a & 0x0Fu) | (((qh_v >> 0) & 3u) << 4)) - 32;
              const int q2 = static_cast<int>((ql_b & 0x0Fu) | (((qh_v >> 2) & 3u) << 4)) - 32;
              const int q3 = static_cast<int>((ql_a >> 4) | (((qh_v >> 4) & 3u) << 4)) - 32;
              const int q4 = static_cast<int>((ql_b >> 4) | (((qh_v >> 6) & 3u) << 4)) - 32;
              out[128 * half + l] = f2b(s0 * static_cast<float>(q1));
              out[128 * half + l + 32] = f2b(s2 * static_cast<float>(q2));
              out[128 * half + l + 64] = f2b(s4 * static_cast<float>(q3));
              out[128 * half + l + 96] = f2b(s6 * static_cast<float>(q4));
            }
          }
        });
  }
  throw std::invalid_argument("mix_dequant_tile: unsupported format");
}

sycl::event mix_gemm(sycl::queue &q, const MixMat &w, const bf16 *a, float *out, int rows, int ldc,
                     bf16 *pf_scratch, int pf_tile_n) {
  // Small batch (decode / verify) or narrow matrices (e.g. k_proj/v_proj n=256) stay on pure SYCL GEMV;
  // large prefill tiles (rows >= 32, n >= 512) run dequant -> oneDNN BF16 XMX jit:gemm:any.
  if (rows < 32 || w.n < 512 || !pf_scratch || pf_tile_n < 1) {
    return mix_gemv(q, w, a, out, rows, ldc);
  }
  sycl::event last;
  for (int n0 = 0; n0 < w.n; n0 += pf_tile_n) {
    const int nt = std::min(pf_tile_n, w.n - n0);
    if (nt < 512) {
      MixMat tail = w;
      tail.w = w.w + static_cast<size_t>(n0) * w.row_bytes;
      tail.n = nt;
      last = mix_gemv(q, tail, a, out + n0, rows, ldc);
      continue;
    }
    mix_dequant_tile(q, w, n0, nt, pf_scratch);
    try {
      last = kernels::onednn_bf16_gemm(q, rows, nt, w.k, a, pf_scratch, out + n0, ldc);
    } catch (const std::exception &) {
      MixMat slice = w;
      slice.w = w.w + static_cast<size_t>(n0) * w.row_bytes;
      slice.n = nt;
      last = mix_gemv(q, slice, a, out + n0, rows, ldc);
    }
  }
  return last;
}

}  // namespace xenithium::arch::muse::mix
