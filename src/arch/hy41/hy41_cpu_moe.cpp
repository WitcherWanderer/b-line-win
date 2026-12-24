// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 nxtlvltech. B-Line, built on Niluthon's Xenithium; Apache-2.0 (see LICENSE, NOTICE).
#include "xenithium/arch/hy41/hy41_cpu_moe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace xenithium::arch::hy41 {
namespace {

inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) ? 0x0040u : 0u));
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float hy41_swiglu(float g, float u, float limit) {
  if (g > limit) g = limit;
  if (u > limit) u = limit;
  if (u < -limit) u = -limit;
  const float sig = 1.0f / (1.0f + std::exp(-g));
  return (g * sig) * u;
}

// Split contiguous FP32 vector [k] into even-indexed [k/2] and odd-indexed [k/2] elements.
// This aligns 1:1 with packed INT4 bytes (low nibble = even col, high nibble = odd col)
// so the AVX2 inner loop needs ZERO shuffles!
inline void split_even_odd_bf16(const uint16_t *src_bf16, int k, float *even_out, float *odd_out) {
  const int half = k / 2;
  for (int i = 0; i < half; ++i) {
    even_out[i] = bf16_bits_to_f32(src_bf16[2 * i + 0]);
    odd_out[i] = bf16_bits_to_f32(src_bf16[2 * i + 1]);
  }
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s);
  s = _mm_add_ps(s, shuf);
  shuf = _mm_movehl_ps(shuf, s);
  s = _mm_add_ss(s, shuf);
  return _mm_cvtss_f32(s);
}

// Multi-row (K = 1..8) INT4-g128 dot product for ONE output row against K even/odd-split input vectors.
// Reads the 128-element (64B) weight cache line ONCE and reuses it across all K tokens!
template <int K>
inline void dot_int4_g128_row_avx2(const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                                   const float *const *x_even, const float *const *x_odd,
                                   float out[K]) {
  const __m256i mask0f = _mm256_set1_epi32(0x0F);
  const __m256i eight = _mm256_set1_epi32(8);

  __m256 total[K];
  for (int t = 0; t < K; ++t) total[t] = _mm256_setzero_ps();

  const uint8_t *w_bytes = reinterpret_cast<const uint8_t *>(w_pk);
  for (int g = 0; g < n_grp; ++g) {
    const __m256 sc = _mm256_set1_ps(bf16_bits_to_f32(w_sc[g]));
    __m256 grp[K];
    for (int t = 0; t < K; ++t) grp[t] = _mm256_setzero_ps();

    const uint8_t *gb = w_bytes + static_cast<size_t>(g) * 64u;
    const int x_base = g * 64;  // 64 even + 64 odd = 128 elements

    // 64 bytes = 8 iterations of 8 bytes (= 16 INT4 weights = 8 even + 8 odd)
    for (int c = 0; c < 8; ++c) {
      const __m128i raw8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(gb + c * 8));
      const __m256i b32 = _mm256_cvtepu8_epi32(raw8);
      const __m256i lo_i = _mm256_sub_epi32(_mm256_and_si256(b32, mask0f), eight);
      const __m256i hi_i = _mm256_sub_epi32(_mm256_srli_epi32(b32, 4), eight);
      const __m256 w_ev = _mm256_cvtepi32_ps(lo_i);
      const __m256 w_od = _mm256_cvtepi32_ps(hi_i);
      const int xoff = x_base + c * 8;
      for (int t = 0; t < K; ++t) {
        const __m256 xv_ev = _mm256_loadu_ps(x_even[t] + xoff);
        const __m256 xv_od = _mm256_loadu_ps(x_odd[t] + xoff);
        grp[t] = _mm256_fmadd_ps(w_ev, xv_ev, grp[t]);
        grp[t] = _mm256_fmadd_ps(w_od, xv_od, grp[t]);
      }
    }
    for (int t = 0; t < K; ++t) {
      total[t] = _mm256_fmadd_ps(grp[t], sc, total[t]);
    }
  }
  for (int t = 0; t < K; ++t) out[t] = hsum256_ps(total[t]);
}
#endif

// Portable scalar multi-row (K = 1..8) fallback with identical math & single-pass weight reuse.
template <int K>
inline void dot_int4_g128_row_scalar(const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                                     const float *const *x_even, const float *const *x_odd,
                                     float out[K]) {
  for (int t = 0; t < K; ++t) out[t] = 0.0f;
  const uint8_t *w_bytes = reinterpret_cast<const uint8_t *>(w_pk);
  for (int g = 0; g < n_grp; ++g) {
    const float sc = bf16_bits_to_f32(w_sc[g]);
    float grp[K];
    for (int t = 0; t < K; ++t) grp[t] = 0.0f;
    const uint8_t *gb = w_bytes + static_cast<size_t>(g) * 64u;
    const int x_base = g * 64;
    for (int i = 0; i < 64; ++i) {
      const uint8_t b = gb[i];
      const float w_ev = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
      const float w_od = static_cast<float>(static_cast<int>(b >> 4) - 8);
      for (int t = 0; t < K; ++t) {
        grp[t] += w_ev * x_even[t][x_base + i] + w_od * x_odd[t][x_base + i];
      }
    }
    for (int t = 0; t < K; ++t) out[t] += grp[t] * sc;
  }
}

template <int K>
inline void dot_int4_g128_row(const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                              const float *const *x_even, const float *const *x_odd,
                              float out[K]) {
#if defined(__AVX2__)
  dot_int4_g128_row_avx2<K>(w_pk, w_sc, n_grp, x_even, x_odd, out);
#else
  dot_int4_g128_row_scalar<K>(w_pk, w_sc, n_grp, x_even, x_odd, out);
#endif
}

// Dispatch runtime k in [1..8] to compile-time specialized K so inner loop unrolls cleanly in YMM regs.
inline void dot_int4_g128_row_dyn(int k, const uint32_t *w_pk, const uint16_t *w_sc, int n_grp,
                                  const float *const *x_even, const float *const *x_odd,
                                  float *out) {
  switch (k) {
    case 1: dot_int4_g128_row<1>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 2: dot_int4_g128_row<2>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 3: dot_int4_g128_row<3>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 4: dot_int4_g128_row<4>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 5: dot_int4_g128_row<5>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 6: dot_int4_g128_row<6>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 7: dot_int4_g128_row<7>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    case 8: dot_int4_g128_row<8>(w_pk, w_sc, n_grp, x_even, x_odd, out); break;
    default: throw std::invalid_argument("hy41_cpu_moe: k must be in 1..8");
  }
}

inline uint64_t fnv1a_64(const void *data, size_t bytes) {
  const uint8_t *p = reinterpret_cast<const uint8_t *>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ull;
  }
  return h;
}

}  // namespace

void hy41_cpu_moe_int4_scalar_ref(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                                  const uint16_t *lat_in_bf16,
                                  const Hy41CpuExpertJob *jobs, int n_jobs,
                                  float *lat_out_f32, bool zero_out) {
  if (total_rows <= 0 || moe_hidden <= 0 || moe_inter <= 0 || (moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
    throw std::invalid_argument("hy41_cpu_moe_int4_scalar_ref: invalid dims");
  }
  if (zero_out) {
    std::memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
  }
  if (!jobs || n_jobs <= 0) return;

  const int h_u32 = moe_hidden / 8;
  const int h_grp = moe_hidden / 128;
  const int i_u32 = moe_inter / 8;
  const int i_grp = moe_inter / 128;

  std::vector<float> act_f32(static_cast<size_t>(moe_inter));
  for (int j = 0; j < n_jobs; ++j) {
    const auto &job = jobs[j];
    for (int t = 0; t < job.n_tok; ++t) {
      const int row = job.tok_pos[t];
      const float tw = job.tok_w[t];
      const uint16_t *x_bf16 = lat_in_bf16 + static_cast<size_t>(row) * static_cast<size_t>(moe_hidden);

      // Gate + Up + SwiGLU (BF16 round between Stage A and Stage B matching GPU act_scratch)
      for (int i = 0; i < moe_inter; ++i) {
        const uint32_t *g_pk = job.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(h_u32);
        const uint32_t *u_pk = job.gu_packed + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_u32);
        const uint16_t *g_sc = job.gu_scale_bf16 + static_cast<size_t>(i) * static_cast<size_t>(h_grp);
        const uint16_t *u_sc = job.gu_scale_bf16 + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_grp);
        double g_acc = 0.0, u_acc = 0.0;
        for (int g = 0; g < h_grp; ++g) {
          const double sg = static_cast<double>(bf16_bits_to_f32(g_sc[g]));
          const double su = static_cast<double>(bf16_bits_to_f32(u_sc[g]));
          double gb = 0.0, ub = 0.0;
          for (int w = 0; w < 16; ++w) {
            const uint32_t gw = g_pk[g * 16 + w];
            const uint32_t uw = u_pk[g * 16 + w];
            for (int b = 0; b < 8; ++b) {
              const double xv = static_cast<double>(bf16_bits_to_f32(x_bf16[g * 128 + w * 8 + b]));
              const double gf = static_cast<double>(static_cast<int>((gw >> (4 * b)) & 0xFu) - 8);
              const double uf = static_cast<double>(static_cast<int>((uw >> (4 * b)) & 0xFu) - 8);
              gb += xv * gf;
              ub += xv * uf;
            }
          }
          g_acc += gb * sg;
          u_acc += ub * su;
        }
        const float a = hy41_swiglu(static_cast<float>(g_acc), static_cast<float>(u_acc), swiglu_limit);
        act_f32[static_cast<size_t>(i)] = bf16_bits_to_f32(f32_to_bf16_rne(a));
      }

      // Down + weighted accumulate
      float *y_row = lat_out_f32 + static_cast<size_t>(row) * static_cast<size_t>(moe_hidden);
      for (int o = 0; o < moe_hidden; ++o) {
        const uint32_t *d_pk = job.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(i_u32);
        const uint16_t *d_sc = job.dn_scale_bf16 + static_cast<size_t>(o) * static_cast<size_t>(i_grp);
        double acc = 0.0;
        for (int g = 0; g < i_grp; ++g) {
          const double sd = static_cast<double>(bf16_bits_to_f32(d_sc[g]));
          double db = 0.0;
          for (int w = 0; w < 16; ++w) {
            const uint32_t dw = d_pk[g * 16 + w];
            for (int b = 0; b < 8; ++b) {
              const double av = static_cast<double>(act_f32[static_cast<size_t>(g * 128 + w * 8 + b)]);
              const double df = static_cast<double>(static_cast<int>((dw >> (4 * b)) & 0xFu) - 8);
              db += av * df;
            }
          }
          acc += db * sd;
        }
        y_row[o] += static_cast<float>(acc) * tw;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Hy41CpuMoePool::Impl — Persistent low-latency thread pool + async dispatcher
// ---------------------------------------------------------------------------
struct Hy41CpuMoePool::Impl {
  struct SubJob {
    const uint32_t *gu_packed = nullptr;
    const uint16_t *gu_scale = nullptr;
    const uint32_t *dn_packed = nullptr;
    const uint16_t *dn_scale = nullptr;
    int32_t tok_pos[8] = {};
    float tok_w[8] = {};
    int k = 0;  // 1..8
  };

  int n_threads = 1;
  std::vector<std::thread> workers;

  // Low-latency static-partition worker pool synchronization (atomic spin-then-park, zero mutex contention)
  std::mutex pool_mu;
  std::condition_variable pool_cv;
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> wave_gen{0};
  std::atomic<int> remaining_workers{0};
  int wave_n_tasks = 0;
  const std::function<void(int, int)> *wave_range_fn = nullptr;

  // Async top-level runner thread (so submit_async() returns immediately to GPU caller)
  std::thread async_runner;
  std::mutex async_mu;
  std::condition_variable async_cv;
  std::condition_variable async_done_cv;
  bool async_stop = false;
  bool async_busy = false;
  std::function<void()> async_task;
  std::exception_ptr async_err;

  // Reusable scratch buffers (zero per-step mallocs after warmup!)
  std::vector<float> x_even_buf;   // [total_rows * (moe_hidden / 2)]
  std::vector<float> x_odd_buf;    // [total_rows * (moe_hidden / 2)]
  std::vector<SubJob> sub_jobs;
  std::vector<float> act_even_buf; // [n_sub * 8 * (moe_inter / 2)]
  std::vector<float> act_odd_buf;  // [n_sub * 8 * (moe_inter / 2)]
  std::vector<float> dn_part_buf;  // [n_sub * 8 * moe_hidden]

  explicit Impl(int nt) : n_threads(std::max(1, nt)) {
    if (n_threads > 1) {
      workers.reserve(static_cast<size_t>(n_threads - 1));
      for (int tid = 1; tid < n_threads; ++tid) {
        workers.emplace_back([this, tid]() { worker_loop(tid); });
      }
    }
    async_runner = std::thread([this]() { async_loop(); });
  }

  ~Impl() {
    try {
      wait_async();
    } catch (...) {
    }
    {
      std::lock_guard<std::mutex> lk(async_mu);
      async_stop = true;
    }
    async_cv.notify_one();
    if (async_runner.joinable()) async_runner.join();

    {
      std::lock_guard<std::mutex> lk(pool_mu);
      stop.store(true, std::memory_order_release);
      wave_gen.fetch_add(1, std::memory_order_release);
    }
    pool_cv.notify_all();
    for (auto &w : workers) {
      if (w.joinable()) w.join();
    }
  }

  void worker_loop(int tid) {
    uint64_t seen = 0;
    while (true) {
      // Short spin (~20 us) for back-to-back MoE layers, then park cleanly on CV (0% idle CPU!)
      uint64_t cur = wave_gen.load(std::memory_order_acquire);
      if (cur == seen) {
        for (int spin = 0; spin < 4000; ++spin) {
          cur = wave_gen.load(std::memory_order_acquire);
          if (cur != seen) break;
#if defined(__x86_64__) || defined(_M_X64)
          _mm_pause();
#endif
        }
      }
      if (cur == seen) {
        std::unique_lock<std::mutex> lk(pool_mu);
        pool_cv.wait(lk, [&]() { return stop.load(std::memory_order_acquire) || wave_gen.load(std::memory_order_acquire) != seen; });
        cur = wave_gen.load(std::memory_order_acquire);
      }
      if (stop.load(std::memory_order_acquire)) return;
      seen = cur;
      const int n_tasks = wave_n_tasks;
      const int begin = (n_tasks * tid) / n_threads;
      const int end = (n_tasks * (tid + 1)) / n_threads;
      if (begin < end) (*wave_range_fn)(begin, end);
      remaining_workers.fetch_sub(1, std::memory_order_release);
    }
  }

  void parallel_for(int n_tasks, const std::function<void(int)> &task_fn) {
    if (n_tasks <= 0) return;
    if (n_threads <= 1 || n_tasks == 1) {
      for (int i = 0; i < n_tasks; ++i) task_fn(i);
      return;
    }
    std::function<void(int, int)> range_fn = [&](int b, int e) {
      for (int i = b; i < e; ++i) task_fn(i);
    };
    wave_n_tasks = n_tasks;
    wave_range_fn = &range_fn;
    remaining_workers.store(n_threads - 1, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(pool_mu);
      wave_gen.fetch_add(1, std::memory_order_release);
    }
    pool_cv.notify_all();
    const int begin0 = 0;
    const int end0 = n_tasks / n_threads;
    if (begin0 < end0) range_fn(begin0, end0);
    while (remaining_workers.load(std::memory_order_acquire) > 0) {
#if defined(__x86_64__) || defined(_M_X64)
      _mm_pause();
#endif
    }
  }

  void async_loop() {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lk(async_mu);
        async_cv.wait(lk, [&]() { return async_stop || async_busy; });
        if (async_stop) return;
        task = std::move(async_task);
      }
      std::exception_ptr err;
      try {
        task();
      } catch (...) {
        err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(async_mu);
        async_err = err;
        async_busy = false;
      }
      async_done_cv.notify_one();
    }
  }

  void wait_async() {
    std::exception_ptr err;
    {
      std::unique_lock<std::mutex> lk(async_mu);
      async_done_cv.wait(lk, [&]() { return !async_busy; });
      err = async_err;
      async_err = nullptr;
    }
    if (err) std::rethrow_exception(err);
  }

  void run_sync(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                const uint16_t *lat_in_bf16,
                const Hy41CpuExpertJob *jobs, int n_jobs,
                float *lat_out_f32, bool zero_out) {
    if (total_rows <= 0 || moe_hidden <= 0 || moe_inter <= 0 || (moe_hidden % 128) != 0 || (moe_inter % 128) != 0) {
      throw std::invalid_argument("Hy41CpuMoePool: invalid dims (must be multiples of 128)");
    }
    if (zero_out) {
      std::memset(lat_out_f32, 0, static_cast<size_t>(total_rows) * static_cast<size_t>(moe_hidden) * sizeof(float));
    }
    if (!jobs || n_jobs <= 0) return;

    // 1. Split all active jobs into chunks of <= 8 tokens (for register-tiled multi-row reuse)
    sub_jobs.clear();
    for (int j = 0; j < n_jobs; ++j) {
      const auto &jb = jobs[j];
      if (jb.n_tok <= 0) continue;
      for (int off = 0; off < jb.n_tok; off += 8) {
        SubJob sj;
        sj.gu_packed = jb.gu_packed;
        sj.gu_scale = jb.gu_scale_bf16;
        sj.dn_packed = jb.dn_packed;
        sj.dn_scale = jb.dn_scale_bf16;
        sj.k = std::min(8, jb.n_tok - off);
        for (int t = 0; t < sj.k; ++t) {
          if (jb.tok_pos[off + t] < 0 || jb.tok_pos[off + t] >= total_rows) {
            throw std::out_of_range("Hy41CpuMoePool: tok_pos out of range");
          }
          sj.tok_pos[t] = jb.tok_pos[off + t];
          sj.tok_w[t] = jb.tok_w[off + t];
        }
        sub_jobs.push_back(sj);
      }
    }
    const int n_sub = static_cast<int>(sub_jobs.size());
    if (n_sub == 0) return;

    const int h_half = moe_hidden / 2;
    const int i_half = moe_inter / 2;
    const int h_u32 = moe_hidden / 8;
    const int h_grp = moe_hidden / 128;
    const int i_u32 = moe_inter / 8;
    const int i_grp = moe_inter / 128;

    x_even_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(h_half));
    x_odd_buf.resize(static_cast<size_t>(total_rows) * static_cast<size_t>(h_half));
    for (int r = 0; r < total_rows; ++r) {
      split_even_odd_bf16(lat_in_bf16 + static_cast<size_t>(r) * static_cast<size_t>(moe_hidden),
                          moe_hidden,
                          x_even_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(h_half),
                          x_odd_buf.data() + static_cast<size_t>(r) * static_cast<size_t>(h_half));
    }

    act_even_buf.resize(static_cast<size_t>(n_sub) * 8u * static_cast<size_t>(i_half));
    act_odd_buf.resize(static_cast<size_t>(n_sub) * 8u * static_cast<size_t>(i_half));
    dn_part_buf.resize(static_cast<size_t>(n_sub) * 8u * static_cast<size_t>(moe_hidden));

    // 2. Stage A: gate_up + SwiGLU(limit) + BF16 rounding -> even/odd split activations
    // Tile size = 32 output rows (16 even/odd pairs -> zero false sharing!)
    constexpr int kTile = 32;
    const int gu_tiles = (moe_inter + kTile - 1) / kTile;
    parallel_for(n_sub * gu_tiles, [&](int task_id) {
      const int sj_idx = task_id / gu_tiles;
      const int tile = task_id % gu_tiles;
      const int r0 = tile * kTile;
      const int r1 = std::min(moe_inter, r0 + kTile);
      const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
      const int k = sj.k;

      const float *xe[8];
      const float *xo[8];
      for (int t = 0; t < k; ++t) {
        const size_t off = static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(h_half);
        xe[t] = x_even_buf.data() + off;
        xo[t] = x_odd_buf.data() + off;
      }

      float *ae_base = act_even_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(i_half);
      float *ao_base = act_odd_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(i_half);

      for (int i = r0; i < r1; ++i) {
        const uint32_t *g_pk = sj.gu_packed + static_cast<size_t>(i) * static_cast<size_t>(h_u32);
        const uint32_t *u_pk = sj.gu_packed + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_u32);
        const uint16_t *g_sc = sj.gu_scale + static_cast<size_t>(i) * static_cast<size_t>(h_grp);
        const uint16_t *u_sc = sj.gu_scale + static_cast<size_t>(i + moe_inter) * static_cast<size_t>(h_grp);
        float g_out[8], u_out[8];
        dot_int4_g128_row_dyn(k, g_pk, g_sc, h_grp, xe, xo, g_out);
        dot_int4_g128_row_dyn(k, u_pk, u_sc, h_grp, xe, xo, u_out);
        const int half_i = i >> 1;
        const bool is_odd = (i & 1) != 0;
        for (int t = 0; t < k; ++t) {
          const float a = bf16_bits_to_f32(f32_to_bf16_rne(hy41_swiglu(g_out[t], u_out[t], swiglu_limit)));
          if (is_odd) {
            ao_base[static_cast<size_t>(t) * static_cast<size_t>(i_half) + static_cast<size_t>(half_i)] = a;
          } else {
            ae_base[static_cast<size_t>(t) * static_cast<size_t>(i_half) + static_cast<size_t>(half_i)] = a;
          }
        }
      }
    });

    // 3. Stage B: down_proj * tok_w -> per-subjob partial buffers (100% deterministic!)
    const int dn_tiles = (moe_hidden + kTile - 1) / kTile;
    parallel_for(n_sub * dn_tiles, [&](int task_id) {
      const int sj_idx = task_id / dn_tiles;
      const int tile = task_id % dn_tiles;
      const int r0 = tile * kTile;
      const int r1 = std::min(moe_hidden, r0 + kTile);
      const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
      const int k = sj.k;

      const float *ae[8];
      const float *ao[8];
      const float *ae_base = act_even_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(i_half);
      const float *ao_base = act_odd_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(i_half);
      for (int t = 0; t < k; ++t) {
        ae[t] = ae_base + static_cast<size_t>(t) * static_cast<size_t>(i_half);
        ao[t] = ao_base + static_cast<size_t>(t) * static_cast<size_t>(i_half);
      }
      float *p_base = dn_part_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(moe_hidden);

      for (int o = r0; o < r1; ++o) {
        const uint32_t *d_pk = sj.dn_packed + static_cast<size_t>(o) * static_cast<size_t>(i_u32);
        const uint16_t *d_sc = sj.dn_scale + static_cast<size_t>(o) * static_cast<size_t>(i_grp);
        float d_out[8];
        dot_int4_g128_row_dyn(k, d_pk, d_sc, i_grp, ae, ao, d_out);
        for (int t = 0; t < k; ++t) {
          p_base[static_cast<size_t>(t) * static_cast<size_t>(moe_hidden) + static_cast<size_t>(o)] =
              d_out[t] * sj.tok_w[t];
        }
      }
    });

    // 4. Deterministic reduction into lat_out_f32 [total_rows, moe_hidden] (tiny: <= 8 * 1536 floats)
    for (int sj_idx = 0; sj_idx < n_sub; ++sj_idx) {
      const SubJob &sj = sub_jobs[static_cast<size_t>(sj_idx)];
      const float *p_base = dn_part_buf.data() + static_cast<size_t>(sj_idx) * 8u * static_cast<size_t>(moe_hidden);
      for (int t = 0; t < sj.k; ++t) {
        float *dst = lat_out_f32 + static_cast<size_t>(sj.tok_pos[t]) * static_cast<size_t>(moe_hidden);
        const float *src = p_base + static_cast<size_t>(t) * static_cast<size_t>(moe_hidden);
        for (int o = 0; o < moe_hidden; ++o) dst[o] += src[o];
      }
    }
  }
};

Hy41CpuMoePool::Hy41CpuMoePool(int threads) {
  int nt = threads;
  if (nt <= 0) {
    if (const char *e = std::getenv("XEN_HY41_CPU_THREADS"); e && *e) {
      nt = std::atoi(e);
    }
  }
  if (nt <= 0) {
    const unsigned hw = std::thread::hardware_concurrency();
    // On EPYC 64C/128T, using physical core count (or up to 64 threads) saturates 8-ch DDR4 cleanly.
    nt = hw > 2 ? static_cast<int>(std::min<unsigned>(64u, std::max<unsigned>(1u, hw / 2u))) : 1;
  }
  n_threads_ = std::max(1, nt);
  impl_ = std::make_unique<Impl>(n_threads_);
}

Hy41CpuMoePool::~Hy41CpuMoePool() = default;

bool Hy41CpuMoePool::using_avx2() const {
#if defined(__AVX2__)
  return true;
#else
  return false;
#endif
}

void Hy41CpuMoePool::execute(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                             const uint16_t *lat_in_bf16,
                             const Hy41CpuExpertJob *jobs, int n_jobs,
                             float *lat_out_f32, bool zero_out) {
  impl_->wait_async();
  impl_->run_sync(total_rows, moe_hidden, moe_inter, swiglu_limit, lat_in_bf16, jobs, n_jobs, lat_out_f32, zero_out);
}

void Hy41CpuMoePool::submit_async(int total_rows, int moe_hidden, int moe_inter, float swiglu_limit,
                                  const uint16_t *lat_in_bf16,
                                  const Hy41CpuExpertJob *jobs, int n_jobs,
                                  float *lat_out_f32, bool zero_out) {
  std::exception_ptr prev_err;
  {
    std::unique_lock<std::mutex> lk(impl_->async_mu);
    impl_->async_done_cv.wait(lk, [&]() { return !impl_->async_busy; });
    prev_err = impl_->async_err;
    impl_->async_err = nullptr;
    if (!prev_err) {
      impl_->async_busy = true;
      impl_->async_task = [this, total_rows, moe_hidden, moe_inter, swiglu_limit,
                           lat_in_bf16, jobs, n_jobs, lat_out_f32, zero_out]() {
        impl_->run_sync(total_rows, moe_hidden, moe_inter, swiglu_limit, lat_in_bf16, jobs, n_jobs, lat_out_f32, zero_out);
      };
    }
  }
  if (prev_err) std::rethrow_exception(prev_err);
  impl_->async_cv.notify_one();
}

void Hy41CpuMoePool::wait_async() { impl_->wait_async(); }

// ---------------------------------------------------------------------------
// Hy41HotRanker (HY41XRC1 / hy41.xrc / XEN_HOT_RANK)
// ---------------------------------------------------------------------------
Hy41HotRanker::Hy41HotRanker(int n_moe_layers, int n_experts)
    : n_layers_(n_moe_layers),
      n_experts_(n_experts),
      counts_(static_cast<size_t>(std::max(0, n_moe_layers)) * static_cast<size_t>(std::max(0, n_experts)), 0ull) {}

void Hy41HotRanker::record(int moe_layer, const int32_t *topk_ids, int count_n) {
  if (moe_layer < 0 || moe_layer >= n_layers_ || !topk_ids || count_n <= 0) return;
  const size_t base = static_cast<size_t>(moe_layer) * static_cast<size_t>(n_experts_);
  for (int i = 0; i < count_n; ++i) {
    const int e = topk_ids[i];
    if (e >= 0 && e < n_experts_) counts_[base + static_cast<size_t>(e)] += 1ull;
  }
}

uint64_t Hy41HotRanker::count(int moe_layer, int expert_id) const {
  if (moe_layer < 0 || moe_layer >= n_layers_ || expert_id < 0 || expert_id >= n_experts_) return 0ull;
  return counts_[static_cast<size_t>(moe_layer) * static_cast<size_t>(n_experts_) + static_cast<size_t>(expert_id)];
}

uint64_t Hy41HotRanker::layer_total(int moe_layer) const {
  if (moe_layer < 0 || moe_layer >= n_layers_) return 0ull;
  const size_t base = static_cast<size_t>(moe_layer) * static_cast<size_t>(n_experts_);
  uint64_t s = 0;
  for (int e = 0; e < n_experts_; ++e) s += counts_[base + static_cast<size_t>(e)];
  return s;
}

Hy41HotPlacement Hy41HotRanker::build_placement(int moe_layer, int e_begin, int e_local, int hot_experts) const {
  Hy41HotPlacement p;
  p.e_begin = e_begin;
  p.e_local = std::max(0, e_local);
  p.hot_experts = std::clamp(hot_experts, 0, p.e_local);
  p.slot_to_global.resize(static_cast<size_t>(p.e_local));
  for (int i = 0; i < p.e_local; ++i) p.slot_to_global[static_cast<size_t>(i)] = e_begin + i;

  if (moe_layer >= 0 && moe_layer < n_layers_) {
    std::stable_sort(p.slot_to_global.begin(), p.slot_to_global.end(), [&](int32_t a, int32_t b) {
      const uint64_t ca = count(moe_layer, a);
      const uint64_t cb = count(moe_layer, b);
      if (ca != cb) return ca > cb;
      return a < b;
    });
  }

  p.local_global_to_slot.assign(static_cast<size_t>(p.e_local), -1);
  for (int slot = 0; slot < p.e_local; ++slot) {
    const int loc = p.slot_to_global[static_cast<size_t>(slot)] - e_begin;
    if (loc >= 0 && loc < p.e_local) p.local_global_to_slot[static_cast<size_t>(loc)] = slot;
  }
  return p;
}

double Hy41HotRanker::hot_hit_rate(int moe_layer, const Hy41HotPlacement &placement) const {
  if (moe_layer < 0 || moe_layer >= n_layers_ || placement.e_local <= 0) return 0.0;
  uint64_t total = 0, hot = 0;
  for (int slot = 0; slot < placement.e_local; ++slot) {
    const uint64_t c = count(moe_layer, placement.slot_to_global[static_cast<size_t>(slot)]);
    total += c;
    if (slot < placement.hot_experts) hot += c;
  }
  return total > 0 ? static_cast<double>(hot) / static_cast<double>(total) : 0.0;
}

namespace {
struct XrcHeader {
  uint32_t magic;
  uint32_t arch_tag;
  uint32_t n_layers;
  uint32_t n_experts;
  uint64_t checksum_fnv1a;
};
static_assert(sizeof(XrcHeader) == 24, "XrcHeader must be 24 bytes packed");
}  // namespace

bool Hy41HotRanker::save(const std::string &path, std::string *err) const {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    if (err) *err = "failed to open for write: " + path;
    return false;
  }
  XrcHeader hdr{kMagic, kArchTag, static_cast<uint32_t>(n_layers_), static_cast<uint32_t>(n_experts_),
                fnv1a_64(counts_.data(), counts_.size() * sizeof(uint64_t))};
  out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
  out.write(reinterpret_cast<const char *>(counts_.data()), static_cast<std::streamsize>(counts_.size() * sizeof(uint64_t)));
  if (!out.good()) {
    if (err) *err = "write failed: " + path;
    return false;
  }
  return true;
}

bool Hy41HotRanker::load(const std::string &path, std::string *err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    if (err) *err = "failed to open for read: " + path;
    return false;
  }
  XrcHeader hdr{};
  in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!in.good() || hdr.magic != kMagic || hdr.arch_tag != kArchTag) {
    if (err) *err = "invalid HY41XRC1 header: " + path;
    return false;
  }
  if (static_cast<int>(hdr.n_layers) != n_layers_ || static_cast<int>(hdr.n_experts) != n_experts_) {
    if (err) *err = "HY41XRC1 dimension mismatch";
    return false;
  }
  std::vector<uint64_t> tmp(counts_.size());
  in.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(uint64_t)));
  if (!in.good()) {
    if (err) *err = "truncated HY41XRC1 payload: " + path;
    return false;
  }
  if (fnv1a_64(tmp.data(), tmp.size() * sizeof(uint64_t)) != hdr.checksum_fnv1a) {
    if (err) *err = "HY41XRC1 checksum mismatch: " + path;
    return false;
  }
  counts_.swap(tmp);
  return true;
}

std::string Hy41HotRanker::resolve_path(const std::string &model_dir) {
  if (const char *env = std::getenv("XEN_HOT_RANK"); env && *env) return std::string(env);
  if (!model_dir.empty()) {
    std::error_code ec;
    const std::filesystem::path cand = std::filesystem::path(model_dir) / "hy41.xrc";
    if (std::filesystem::is_regular_file(cand, ec)) return cand.string();
  }
  return {};
}

}  // namespace xenithium::arch::hy41
