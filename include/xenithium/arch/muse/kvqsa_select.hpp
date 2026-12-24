// SPDX-License-Identifier: Apache-2.0
// Pure-C++ / SYCL-shared deterministic 10-bit histogram cutoff & sink/recent page pinning
// for Muse 13-Global-Layer KVQSA Sparse Attention (Issue #114).
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>

namespace xenithium::arch::muse {

static constexpr int kQsaHistBins = 1024;
static constexpr uint32_t kQsaBinBaseBits = 0x3D000000u;  // 0.03125f
static constexpr uint32_t kQsaBinShift = 17u;             // 64 bins/octave (1.5625% width), 16 octaves -> 2048.0f
static constexpr int kQsaDefaultSinkPages = 2;            // first 128 tokens (BOS + system prompt + attention sinks)
static constexpr int kQsaDefaultRecentPages = 4;          // last 256 tokens before seam_page (question + recent CoT)
static constexpr int kQsaMaxTopKBlocks = 8192;            // up to 32,768 selected tokens

// Monotone IEEE-754 non-negative float -> 10-bit bucket [0..1023]:
//   sv <= 0.03125 (0x3D000000) or NaN -> 0
//   0.03125 .. 2032.0                 -> 64 mantissa sub-bins per octave (1.5625% width)
//   sv >= 2032.0                      -> 1023
inline uint32_t qsa_score_bin(float sv) {
  const float s = (sv > 0.0f) ? sv : 0.0f;
  const uint32_t u = __builtin_bit_cast(uint32_t, s);
  if (u <= kQsaBinBaseBits) return 0u;
  const uint32_t d = (u - kQsaBinBaseBits) >> kQsaBinShift;
  return (d >= static_cast<uint32_t>(kQsaHistBins)) ? static_cast<uint32_t>(kQsaHistBins - 1) : d;
}

// Deterministic FP32 score cutoff from a 1024-bin histogram [0..1023]:
// Finds threshold bin `th` where cumulative count from top reaches `top_k`,
// and interpolates the FP32 cutoff inside [lo_f, hi_f) so PackMasksK needs
// zero global atomics (100% deterministic across runs and graphs ON/OFF)
// and keeps the highest-scoring blocks inside the boundary bin.
inline float qsa_hist_cutoff(const uint32_t *hist, int top_k) {
  if (top_k <= 0) return __builtin_bit_cast(float, 0x7F800000u);  // +inf
  uint32_t cum = 0u;
  uint32_t th = 0u;
  uint32_t bin_cnt = 0u;
  uint32_t tie_budget = 0u;
  const uint32_t target = static_cast<uint32_t>(top_k);
  for (int bin = kQsaHistBins - 1; bin >= 0; --bin) {
    const uint32_t c = hist[bin];
    if (cum + c >= target) {
      th = static_cast<uint32_t>(bin);
      bin_cnt = c;
      tie_budget = target - cum;
      break;
    }
    cum += c;
  }
  if (bin_cnt == 0u) return 0.0f;
  const float lo_f = (th == 0u) ? 0.0f : __builtin_bit_cast(float, kQsaBinBaseBits + (th << kQsaBinShift));
  if (tie_budget >= bin_cnt || th == static_cast<uint32_t>(kQsaHistBins - 1)) return lo_f;
  const float hi_f = __builtin_bit_cast(float, kQsaBinBaseBits + ((th + 1u) << kQsaBinShift));
  const float drop_frac = static_cast<float>(bin_cnt - tie_budget) / static_cast<float>(bin_cnt);
  return lo_f + drop_frac * (hi_f - lo_f);
}

// Partition prior pages [0, seam_page) into unconditionally pinned sink pages [0, sink_end),
// scored middle pages [sink_end, recent_beg) (blocks [b_lo, b_hi)), and pinned recent pages [recent_beg, seam_page).
struct QsaPinRange {
  int sink_end = 0;
  int recent_beg = 0;
  int b_lo = 0;
  int b_hi = 0;
  int n_cand = 0;
};

inline QsaPinRange qsa_pin_range(int seam_page, int max_blocks, int sink_pages, int recent_pages) {
  QsaPinRange r;
  const int sp = (seam_page > 0) ? seam_page : 0;
  const int sk = (sink_pages > 0) ? (sink_pages < sp ? sink_pages : sp) : 0;
  const int rc_raw = (recent_pages > 0) ? (sp - recent_pages) : sp;
  const int rc = (rc_raw < sk) ? sk : rc_raw;
  r.sink_end = sk;
  r.recent_beg = rc;
  const int b_lo = sk * 16;
  const int b_hi = rc * 16;
  r.b_lo = (b_lo < max_blocks) ? b_lo : max_blocks;
  r.b_hi = (b_hi < max_blocks) ? b_hi : max_blocks;
  if (r.b_hi < r.b_lo) r.b_hi = r.b_lo;
  r.n_cand = r.b_hi - r.b_lo;
  return r;
}

inline int parse_qsa_pin_pages(const char *env_val, int def_val, int max_val) {
  if (!env_val || env_val[0] == 0) return std::clamp(def_val, 0, max_val);
  char *end = nullptr;
  long v = std::strtol(env_val, &end, 10);
  if (end == env_val) return std::clamp(def_val, 0, max_val);
  return std::clamp(static_cast<int>(v), 0, max_val);
}

}  // namespace xenithium::arch::muse
