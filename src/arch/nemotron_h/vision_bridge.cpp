// SPDX-License-Identifier: Apache-2.0
#include "xenithium/arch/nemotron_h/vision_bridge.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <exception>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "xenithium/util/json.hpp"

namespace xenithium::arch::nemotron_h {

struct PostVisionThreadPool {
  using TaskFn = std::function<void(int, int)>;

  int n_threads = 1;
  std::mutex dispatch_mu;
  std::mutex mu;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  std::vector<std::thread> workers;
  bool stop = false;
  uint64_t gen = 0;
  int pending = 0;
  int total_items = 0;
  std::shared_ptr<const TaskFn> task_fn;
  std::exception_ptr first_exc;

  explicit PostVisionThreadPool(int threads) : n_threads(std::max(1, threads)) {
    const int nw = n_threads - 1;
    workers.reserve(static_cast<size_t>(nw));
    for (int w = 0; w < nw; ++w) {
      workers.emplace_back([this, w]() {
        uint64_t seen = 0;
        for (;;) {
          int begin_i = 0;
          int end_i = 0;
          std::shared_ptr<const TaskFn> fn;
          {
            std::unique_lock<std::mutex> lk(mu);
            cv_work.wait(lk, [&] { return stop || gen != seen; });
            if (stop) return;
            seen = gen;
            const int tid = w + 1;
            const int n = total_items;
            const int nt = n_threads;
            begin_i = static_cast<int>((static_cast<int64_t>(n) * tid) / nt);
            end_i = static_cast<int>((static_cast<int64_t>(n) * (tid + 1)) / nt);
            fn = task_fn;
          }
          std::exception_ptr local_exc;
          if (fn && begin_i < end_i) {
            try {
              (*fn)(begin_i, end_i);
            } catch (...) {
              local_exc = std::current_exception();
            }
          }
          {
            std::lock_guard<std::mutex> lk(mu);
            if (local_exc && !first_exc) first_exc = local_exc;
            if (--pending == 0) cv_done.notify_one();
          }
        }
      });
    }
  }

  ~PostVisionThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_work.notify_all();
    for (auto &t : workers) {
      if (t.joinable()) t.join();
    }
  }

  template <typename Fn>
  void parallel_for(int n, Fn &&fn) {
    if (n <= 0) return;
    if (n_threads <= 1 || n < 2) {
      fn(0, n);
      return;
    }
    std::lock_guard<std::mutex> dlk(dispatch_mu);
    const int nw = static_cast<int>(workers.size());
    auto fn_sp = std::make_shared<const TaskFn>([&fn](int b, int e) { fn(b, e); });
    {
      std::lock_guard<std::mutex> lk(mu);
      total_items = n;
      task_fn = fn_sp;
      first_exc = nullptr;
      pending = nw;
      ++gen;
    }
    cv_work.notify_all();
    std::exception_ptr main_exc;
    const int end0 = static_cast<int>(static_cast<int64_t>(n) / n_threads);
    if (end0 > 0) {
      try {
        fn(0, end0);
      } catch (...) {
        main_exc = std::current_exception();
      }
    }
    std::exception_ptr rethrow_exc;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv_done.wait(lk, [&] { return pending == 0; });
      task_fn.reset();
      rethrow_exc = main_exc ? main_exc : first_exc;
      first_exc = nullptr;
    }
    if (rethrow_exc) std::rethrow_exception(rethrow_exc);
  }
};

namespace {

constexpr const char *kDefaultBridgeFile = "cascade3_inkling_vision_graft_v1.safetensors";
constexpr const char *kDory2BridgeFile = "dory2_ds41_vision_graft_v1.safetensors";

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint16_t h = static_cast<uint16_t>(u >> 16);
    if ((u & 0x007FFFFFu) != 0u && (h & 0x007Fu) == 0u) h |= 1u;
    return h;
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16_rne(f)); }

// Deterministic 8-way unrolled FP32 dot product (auto-vectorizes to AVX2/AVX-512 FMA under -fp-model=precise)
inline float dot_f32(const float *a, const float *b, int n) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
  int k = 0;
  for (; k + 8 <= n; k += 8) {
    s0 += a[k + 0] * b[k + 0];
    s1 += a[k + 1] * b[k + 1];
    s2 += a[k + 2] * b[k + 2];
    s3 += a[k + 3] * b[k + 3];
    s4 += a[k + 4] * b[k + 4];
    s5 += a[k + 5] * b[k + 5];
    s6 += a[k + 6] * b[k + 6];
    s7 += a[k + 7] * b[k + 7];
  }
  float acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
  for (; k < n; ++k) acc += a[k] * b[k];
  return acc;
}

struct TensorRec {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t off0 = 0;
  uint64_t off1 = 0;
};

void parse_safetensors_header(std::ifstream &in, uint64_t file_size, uint64_t &data_off,
                              std::unordered_map<std::string, TensorRec> &out) {
  if (file_size < 8) throw std::runtime_error("vision_bridge: safetensors file truncated (< 8 bytes)");
  uint64_t hlen = 0;
  in.read(reinterpret_cast<char *>(&hlen), 8);
  if (!in || hlen == 0 || hlen > (64ULL << 20) || hlen > file_size - 8)
    throw std::runtime_error("vision_bridge: invalid safetensors header length");
  std::string hdr(static_cast<size_t>(hlen), '\0');
  in.read(hdr.data(), static_cast<std::streamsize>(hlen));
  if (!in) throw std::runtime_error("vision_bridge: failed reading safetensors header");
  data_off = 8 + hlen;

  json::Value jv;
  if (!json::parse(hdr, jv) || !jv.is_object())
    throw std::runtime_error("vision_bridge: invalid JSON in safetensors header");
  const uint64_t data_size = file_size - data_off;

  for (const auto &[k, v] : jv.obj) {
    if (k == "__metadata__") continue;
    if (!v.is_object()) throw std::runtime_error("vision_bridge: invalid tensor entry: " + k);
    const auto *dt = v.get("dtype");
    const auto *sh = v.get("shape");
    const auto *offs = v.get("data_offsets");
    if (!dt || !dt->is_string() || !sh || !sh->is_array() || !offs || !offs->is_array() ||
        offs->arr.size() != 2) {
      throw std::runtime_error("vision_bridge: malformed tensor metadata: " + k);
    }
    TensorRec r;
    r.dtype = dt->str;
    for (const auto &d : sh->arr) {
      if (!d.is_number() || d.num < 0)
        throw std::runtime_error("vision_bridge: invalid shape dim for " + k);
      r.shape.push_back(static_cast<int64_t>(d.num));
    }
    if (!offs->arr[0].is_number() || !offs->arr[1].is_number() || offs->arr[0].num < 0 || offs->arr[1].num < 0)
      throw std::runtime_error("vision_bridge: non-numeric data_offsets for " + k);
    r.off0 = static_cast<uint64_t>(offs->arr[0].num);
    r.off1 = static_cast<uint64_t>(offs->arr[1].num);
    if (r.off0 > r.off1 || r.off1 > data_size)
      throw std::runtime_error("vision_bridge: out-of-bounds data_offsets for " + k);
    out.emplace(k, std::move(r));
  }
}

void read_tensor_f32(std::ifstream &in, uint64_t data_off,
                     const std::unordered_map<std::string, TensorRec> &hdr, const std::string &name,
                     const std::vector<int64_t> &expected_shape, std::vector<float> &out) {
  auto it = hdr.find(name);
  if (it == hdr.end()) throw std::runtime_error("vision_bridge: missing required tensor: " + name);
  const TensorRec &r = it->second;
  if (r.shape != expected_shape) {
    std::ostringstream oss;
    oss << "vision_bridge: shape mismatch for " << name << " (expected [";
    for (size_t i = 0; i < expected_shape.size(); ++i) oss << (i ? "," : "") << expected_shape[i];
    oss << "], got [";
    for (size_t i = 0; i < r.shape.size(); ++i) oss << (i ? "," : "") << r.shape[i];
    oss << "])";
    throw std::runtime_error(oss.str());
  }
  size_t elems = 1;
  for (int64_t d : r.shape) elems *= static_cast<size_t>(d);
  out.resize(elems);
  const uint64_t nbytes = r.off1 - r.off0;
  in.seekg(static_cast<std::streamoff>(data_off + r.off0), std::ios::beg);
  if (!in) throw std::runtime_error("vision_bridge: seek failed for " + name);

  if (r.dtype == "BF16") {
    if (nbytes != static_cast<uint64_t>(elems) * 2)
      throw std::runtime_error("vision_bridge: byte size mismatch (BF16) for " + name);
    std::vector<uint16_t> tmp(elems);
    in.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(nbytes));
    if (!in) throw std::runtime_error("vision_bridge: read failed for " + name);
    for (size_t i = 0; i < elems; ++i) {
      const float fv = bf16_to_f32(tmp[i]);
      if (!std::isfinite(fv)) throw std::runtime_error("vision_bridge: non-finite weight in " + name);
      out[i] = fv;
    }
  } else if (r.dtype == "F32") {
    if (nbytes != static_cast<uint64_t>(elems) * 4)
      throw std::runtime_error("vision_bridge: byte size mismatch (F32) for " + name);
    in.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(nbytes));
    if (!in) throw std::runtime_error("vision_bridge: read failed for " + name);
    for (size_t i = 0; i < elems; ++i) {
      if (!std::isfinite(out[i]))
        throw std::runtime_error("vision_bridge: non-finite weight in " + name);
    }
  } else {
    throw std::runtime_error("vision_bridge: unsupported dtype " + r.dtype + " for " + name + " (expected BF16 or F32)");
  }
}

bool exists_regular(const std::filesystem::path &p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

// Compute out = RMSNorm(x, w, eps) matching PyTorch BF16 RMSNorm:
//   rms = rsqrt(mean(x^2) + eps); out = round_bf16(round_bf16(x * rms) * w)
void rmsnorm_rows_bf16(const float *x, const float *w, int rows, int dim, float eps,
                       float *out, PostVisionThreadPool *pool) {
  auto work = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float *xr = x + static_cast<size_t>(r) * dim;
      float *orow = out + static_cast<size_t>(r) * dim;
      double ss = 0.0;
      for (int i = 0; i < dim; ++i) {
        const double v = static_cast<double>(xr[i]);
        ss += v * v;
      }
      const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps)));
      for (int i = 0; i < dim; ++i) {
        orow[i] = round_bf16(round_bf16(xr[i] * inv) * w[i]);
      }
    }
  };
  if (pool && rows >= 8) {
    pool->parallel_for(rows, work);
  } else {
    work(0, rows);
  }
}

// Compute y = round_bf16(x @ W^T), x: [rows, K], W: [M, K], y: [rows, M]
void linear_rows_bf16(const float *x, const float *W, int rows, int M, int K,
                      float *y, PostVisionThreadPool *pool) {
  if (rows >= 16) {
    auto work = [&](int r0, int r1) {
      for (int r = r0; r < r1; ++r) {
        const float *xr = x + static_cast<size_t>(r) * K;
        float *yr = y + static_cast<size_t>(r) * M;
        for (int m = 0; m < M; ++m) {
          const float *wm = W + static_cast<size_t>(m) * K;
          yr[m] = round_bf16(dot_f32(wm, xr, K));
        }
      }
    };
    if (pool) pool->parallel_for(rows, work);
    else work(0, rows);
  } else {
    const int total = rows * M;
    auto work = [&](int i0, int i1) {
      for (int idx = i0; idx < i1; ++idx) {
        const int r = idx / M;
        const int m = idx % M;
        const float *xr = x + static_cast<size_t>(r) * K;
        const float *wm = W + static_cast<size_t>(m) * K;
        y[idx] = round_bf16(dot_f32(wm, xr, K));
      }
    };
    if (pool && total >= 64) pool->parallel_for(total, work);
    else work(0, total);
  }
}

// Fused SwiGLU gate+up: sw = round_bf16(round_bf16(silu(gate(x))) * up(x))
void swiglu_gate_up_bf16(const float *x, const float *W_gate, const float *W_up,
                         int rows, int M, int K, float *out,
                         PostVisionThreadPool *pool) {
  const int total = rows * M;
  auto work = [&](int i0, int i1) {
    for (int idx = i0; idx < i1; ++idx) {
      const int r = idx / M;
      const int m = idx % M;
      const float *xr = x + static_cast<size_t>(r) * K;
      const float *wg = W_gate + static_cast<size_t>(m) * K;
      const float *wu = W_up + static_cast<size_t>(m) * K;
      const float gb = round_bf16(dot_f32(wg, xr, K));
      const float ub = round_bf16(dot_f32(wu, xr, K));
      const float silu_g = round_bf16(gb / (1.0f + std::exp(-gb)));
      out[idx] = round_bf16(silu_g * ub);
    }
  };
  if (pool && total >= 64) pool->parallel_for(total, work);
  else work(0, total);
}

}  // namespace

std::string resolve_cascade3_vision_bridge_file(const std::string &model_dir, const std::string &bridge_opt) {
  namespace fs = std::filesystem;
  auto try_path = [](const fs::path &p, std::string &out) -> bool {
    if (exists_regular(p)) { out = p.string(); return true; }
    const fs::path f = p / kDefaultBridgeFile;
    if (exists_regular(f)) { out = f.string(); return true; }
    return false;
  };
  std::string found;
  if (!bridge_opt.empty()) {
    if (try_path(fs::path(bridge_opt), found)) return found;
    throw std::runtime_error("nemotron_h --vision-bridge not found: " + bridge_opt +
                             " (expected " + std::string(kDefaultBridgeFile) + ")");
  }
  const fs::path md(model_dir);
  const std::vector<fs::path> candidates = {
      md / "vision-graft" / kDefaultBridgeFile,
      md / "vision-bridge" / kDefaultBridgeFile,
      md / "Vision-Graft" / kDefaultBridgeFile,
      md / kDefaultBridgeFile,
      md.parent_path() / "Vision-Graft" / kDefaultBridgeFile,
      md.parent_path() / "cascade3-vision-graft" / kDefaultBridgeFile,
      md.parent_path() / "cascade3-vision-bridge" / kDefaultBridgeFile,
  };
  for (const auto &c : candidates) {
    if (exists_regular(c)) return c.string();
  }
  throw std::runtime_error("nemotron_h --vision requires Cascade3PostVisionGraft checkpoint (" +
                           std::string(kDefaultBridgeFile) +
                           "); pass --vision-bridge <path> or place it under <model_dir>/vision-graft/");
}

std::string resolve_dory2_vision_bridge_file(const std::string &model_dir, const std::string &bridge_opt) {
  namespace fs = std::filesystem;
  auto try_path = [](const fs::path &p, std::string &out) -> bool {
    if (exists_regular(p)) { out = p.string(); return true; }
    const fs::path f = p / kDory2BridgeFile;
    if (exists_regular(f)) { out = f.string(); return true; }
    return false;
  };
  std::string found;
  if (!bridge_opt.empty()) {
    if (try_path(fs::path(bridge_opt), found)) return found;
    throw std::runtime_error("dory2 --vision-bridge not found: " + bridge_opt +
                             " (expected " + std::string(kDory2BridgeFile) + ")");
  }
  const fs::path md(model_dir);
  const std::vector<fs::path> candidates = {
      md / "vision-graft" / kDory2BridgeFile,
      md / "vision-bridge" / kDory2BridgeFile,
      md / "Vision-Graft" / kDory2BridgeFile,
      md / kDory2BridgeFile,
      md.parent_path() / "Vision-Graft" / kDory2BridgeFile,
      md.parent_path() / "dory2-vision-graft" / kDory2BridgeFile,
      md.parent_path() / "dory2-vision-bridge" / kDory2BridgeFile,
  };
  for (const auto &c : candidates) {
    if (exists_regular(c)) return c.string();
  }
  throw std::runtime_error("dory2 --vision requires Dory2PostVisionGraft checkpoint (" +
                           std::string(kDory2BridgeFile) +
                           "); pass --vision-bridge <path> or place it under <model_dir>/Vision-Graft/");
}

void make_2d_sincos(int ht, int wt, int pos_dim, std::vector<float> &out) {
  if (ht <= 0 || wt <= 0 || pos_dim <= 0 || (pos_dim % 4) != 0)
    throw std::invalid_argument("vision_bridge: invalid make_2d_sincos dimensions");
  const int quarter = pos_dim / 4;
  std::vector<double> freqs(static_cast<size_t>(quarter));
  const double step = -std::log(100.0) / static_cast<double>(std::max(quarter - 1, 1));
  for (int i = 0; i < quarter; ++i) {
    freqs[static_cast<size_t>(i)] = static_cast<double>(std::exp(static_cast<float>(static_cast<double>(i) * step)));
  }
  std::vector<double> ys(static_cast<size_t>(ht));
  std::vector<double> xs(static_cast<size_t>(wt));
  for (int r = 0; r < ht; ++r) ys[static_cast<size_t>(r)] = (ht == 1) ? 0.0 : (static_cast<double>(r) / static_cast<double>(ht - 1));
  for (int c = 0; c < wt; ++c) xs[static_cast<size_t>(c)] = (wt == 1) ? 0.0 : (static_cast<double>(c) / static_cast<double>(wt - 1));

  constexpr double kTwoPi = 6.283185307179586476925286766559;
  out.resize(static_cast<size_t>(ht) * static_cast<size_t>(wt) * static_cast<size_t>(pos_dim));
  for (int r = 0; r < ht; ++r) {
    const double yv = ys[static_cast<size_t>(r)];
    for (int c = 0; c < wt; ++c) {
      const double xv = xs[static_cast<size_t>(c)];
      float *dst = out.data() + static_cast<size_t>(r * wt + c) * static_cast<size_t>(pos_dim);
      for (int i = 0; i < quarter; ++i) {
        const double ay = yv * freqs[static_cast<size_t>(i)] * kTwoPi;
        const double ax = xv * freqs[static_cast<size_t>(i)] * kTwoPi;
        dst[i] = static_cast<float>(std::sin(ay));
        dst[quarter + i] = static_cast<float>(std::cos(ay));
        dst[2 * quarter + i] = static_cast<float>(std::sin(ax));
        dst[3 * quarter + i] = static_cast<float>(std::cos(ax));
      }
    }
  }
}

Cascade3PostVisionGraft::Cascade3PostVisionGraft(const std::string &path, int threads)
    : threads_(std::max(1, threads)) {
  namespace fs = std::filesystem;
  const auto t0 = std::chrono::steady_clock::now();

  fs::path st_path(path);
  if (fs::is_directory(st_path)) {
    if (exists_regular(st_path / kDefaultBridgeFile)) st_path /= kDefaultBridgeFile;
    else if (exists_regular(st_path / kDory2BridgeFile)) st_path /= kDory2BridgeFile;
    else st_path /= kDefaultBridgeFile;
  }
  if (!exists_regular(st_path))
    throw std::runtime_error("vision_bridge: cannot open safetensors file: " + st_path.string());

  bool have_cfg_n_layers = false;
  bool have_cfg_vis_layers = false;
  bool have_cfg_vis_heads = false;
  bool have_cfg_n_heads = false;

  const fs::path cfg_path = st_path.parent_path() / "config.json";
  if (exists_regular(cfg_path)) {
    std::ifstream cf(cfg_path);
    std::stringstream ss;
    ss << cf.rdbuf();
    json::Value jv;
    if (!json::parse(ss.str(), jv) || !jv.is_object())
      throw std::runtime_error("vision_bridge: invalid config.json next to " + st_path.string());
    if (const auto *arch = jv.get("architecture")) {
      if (!arch->is_string() ||
          (arch->str != "Cascade3PostVisionGraft" && arch->str != "Dory2PostVisionGraft")) {
        throw std::runtime_error("vision_bridge: unsupported architecture '" +
                                 (arch->is_string() ? arch->str : std::string("<non-string>")) +
                                 "' (expected 'Cascade3PostVisionGraft' or 'Dory2PostVisionGraft')");
      }
    }
    auto get_int = [&](const char *k, int &dst, bool *seen = nullptr) {
      if (const auto *f = jv.get(k); f && f->is_number()) {
        dst = static_cast<int>(f->num);
        if (seen) *seen = true;
      }
    };
    get_int("n_layers", cfg_.n_layers, &have_cfg_n_layers);
    get_int("vis_layers", cfg_.vis_layers, &have_cfg_vis_layers);
    get_int("in_dim", cfg_.in_dim);
    get_int("d_vis", cfg_.d_vis);
    get_int("vis_heads", cfg_.vis_heads, &have_cfg_vis_heads);
    get_int("vis_ff", cfg_.vis_ff);
    get_int("d_model", cfg_.d_model);
    get_int("d_ca", cfg_.d_ca);
    get_int("d_dec", cfg_.d_dec);
    get_int("n_heads", cfg_.n_heads, &have_cfg_n_heads);
    get_int("d_ff", cfg_.d_ff);
    get_int("pos_dim", cfg_.pos_dim);
    get_int("prompt_ctx_tokens", cfg_.prompt_ctx_tokens);
    if (cfg_.prompt_ctx_tokens < 1) cfg_.prompt_ctx_tokens = 1;
    get_int("vit_downsample_r", cfg_.vit_downsample_r);
    if (cfg_.vit_downsample_r < 1) cfg_.vit_downsample_r = 1;
    if (const auto *f = jv.get("eps"); f && f->is_number()) cfg_.eps = static_cast<float>(f->num);
    if (const auto *f = jv.get("image_token_id"); f && f->is_number())
      cfg_.image_token_id = static_cast<int32_t>(f->num);
  }

  std::ifstream in(st_path, std::ios::binary);
  if (!in) throw std::runtime_error("vision_bridge: failed opening " + st_path.string());
  const uint64_t file_size = fs::file_size(st_path);
  uint64_t data_off = 0;
  std::unordered_map<std::string, TensorRec> hdr;
  parse_safetensors_header(in, file_size, data_off, hdr);

  const bool is_v3 =
      hdr.find("h_in_proj.weight") != hdr.end() &&
      hdr.find("blocks.0.sa_qkv.weight") != hdr.end() &&
      hdr.find("blocks.0.ca_q.weight") != hdr.end();
  const bool is_v12 = hdr.find("blocks.0.q_proj.weight") != hdr.end();
  if (hdr.find("vis_in_proj.weight") == hdr.end() || (!is_v3 && !is_v12)) {
    throw std::runtime_error("vision_bridge: checkpoint is not Cascade3PostVisionGraft "
                             "(missing vis_in_proj.weight or V1/V2 blocks.0.q_proj.weight / "
                             "V3 h_in_proj.weight + blocks.0.{sa_qkv,ca_q}.weight)");
  }
  cfg_.causal_self_attn = is_v3;

  const auto &vin = hdr.at("vis_in_proj.weight");
  if (vin.shape.size() != 2) throw std::runtime_error("vision_bridge: vis_in_proj.weight must be 2D");
  cfg_.d_vis = static_cast<int>(vin.shape[0]);
  cfg_.in_dim = static_cast<int>(vin.shape[1]);

  if (auto it = hdr.find("pos_proj.weight"); it != hdr.end() && it->second.shape.size() == 2) {
    cfg_.pos_dim = static_cast<int>(it->second.shape[1]);
  }
  if (is_v3) {
    const auto &hin = hdr.at("h_in_proj.weight");
    if (hin.shape.size() != 2) throw std::runtime_error("vision_bridge: h_in_proj.weight must be 2D");
    cfg_.d_dec = static_cast<int>(hin.shape[0]);
    cfg_.d_ca = cfg_.d_dec;
    cfg_.d_model = static_cast<int>(hin.shape[1]);
  } else {
    const auto &bq0 = hdr.at("blocks.0.q_proj.weight");
    if (bq0.shape.size() != 2) throw std::runtime_error("vision_bridge: blocks.0.q_proj.weight must be 2D");
    cfg_.d_ca = static_cast<int>(bq0.shape[0]);
    cfg_.d_dec = cfg_.d_ca;
    cfg_.d_model = static_cast<int>(bq0.shape[1]);
  }

  if (auto it = hdr.find("blocks.0.ff_gate.weight"); it != hdr.end() && it->second.shape.size() == 2) {
    cfg_.d_ff = static_cast<int>(it->second.shape[0]);
  }
  if (auto it = hdr.find("vis_mixer.0.gate_proj.weight"); it != hdr.end() && it->second.shape.size() == 2) {
    cfg_.vis_ff = static_cast<int>(it->second.shape[0]);
  }

  int detected_vis_layers = 0;
  while (hdr.find("vis_mixer." + std::to_string(detected_vis_layers) + ".qkv.weight") != hdr.end()) {
    ++detected_vis_layers;
  }
  int detected_n_layers = 0;
  const char *blk_probe = is_v3 ? ".ca_q.weight" : ".q_proj.weight";
  while (hdr.find("blocks." + std::to_string(detected_n_layers) + blk_probe) != hdr.end()) {
    ++detected_n_layers;
  }
  if (have_cfg_vis_layers && cfg_.vis_layers != detected_vis_layers)
    throw std::runtime_error("vision_bridge: config.json vis_layers does not match safetensors tensors");
  if (have_cfg_n_layers && cfg_.n_layers != detected_n_layers)
    throw std::runtime_error("vision_bridge: config.json n_layers does not match safetensors tensors");
  cfg_.vis_layers = detected_vis_layers;
  cfg_.n_layers = detected_n_layers;

  if (!have_cfg_vis_heads && (cfg_.d_vis % cfg_.vis_heads) != 0) cfg_.vis_heads = 1;
  if (!have_cfg_n_heads && (cfg_.d_ca % cfg_.n_heads) != 0) cfg_.n_heads = 1;

  if (cfg_.in_dim <= 0 || cfg_.d_vis <= 0 || cfg_.d_model <= 0 || cfg_.d_ca <= 0 ||
      cfg_.d_dec <= 0 || cfg_.d_ff <= 0 || cfg_.pos_dim <= 0 || (cfg_.pos_dim % 4) != 0 ||
      cfg_.vis_layers < 0 || cfg_.n_layers <= 0 ||
      cfg_.vis_heads <= 0 || (cfg_.d_vis % cfg_.vis_heads) != 0 ||
      cfg_.n_heads <= 0 || (cfg_.d_ca % cfg_.n_heads) != 0 ||
      (cfg_.vis_layers > 0 && cfg_.vis_ff <= 0) || cfg_.eps <= 0.0f) {
    throw std::runtime_error("vision_bridge: invalid Cascade3PostVisionGraft config dimensions");
  }

  int64_t n_params = 0;
  auto load = [&](const std::string &name, const std::vector<int64_t> &sh, std::vector<float> &dst) {
    read_tensor_f32(in, data_off, hdr, name, sh, dst);
    n_params += static_cast<int64_t>(dst.size());
  };

  load("vis_mean", {cfg_.in_dim}, vis_mean_);
  load("vis_in_ln.weight", {cfg_.in_dim}, vis_in_ln_w_);
  load("vis_in_ln.bias", {cfg_.in_dim}, vis_in_ln_b_);
  load("vis_in_proj.weight", {cfg_.d_vis, cfg_.in_dim}, vis_in_proj_);
  load("pos_proj.weight", {cfg_.d_vis, cfg_.pos_dim}, pos_proj_);

  vis_mixer_.resize(static_cast<size_t>(cfg_.vis_layers));
  for (int ml = 0; ml < cfg_.vis_layers; ++ml) {
    const std::string p = "vis_mixer." + std::to_string(ml) + ".";
    auto &L = vis_mixer_[static_cast<size_t>(ml)];
    load(p + "norm1.weight", {cfg_.d_vis}, L.norm1);
    load(p + "qkv.weight", {3 * cfg_.d_vis, cfg_.d_vis}, L.qkv);
    load(p + "proj.weight", {cfg_.d_vis, cfg_.d_vis}, L.proj);
    load(p + "norm2.weight", {cfg_.d_vis}, L.norm2);
    load(p + "gate_proj.weight", {cfg_.vis_ff, cfg_.d_vis}, L.gate_proj);
    load(p + "up_proj.weight", {cfg_.vis_ff, cfg_.d_vis}, L.up_proj);
    load(p + "down_proj.weight", {cfg_.d_vis, cfg_.vis_ff}, L.down_proj);
  }

  if (is_v3) {
    load("h_in_norm.weight", {cfg_.d_model}, h_in_norm_);
    load("h_in_proj.weight", {cfg_.d_dec, cfg_.d_model}, h_in_proj_);
    dec_blocks_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int b = 0; b < cfg_.n_layers; ++b) {
      const std::string p = "blocks." + std::to_string(b) + ".";
      auto &B = dec_blocks_[static_cast<size_t>(b)];
      load(p + "sa_norm.weight", {cfg_.d_dec}, B.sa_norm);
      load(p + "sa_qkv.weight", {3 * cfg_.d_dec, cfg_.d_dec}, B.sa_qkv);
      load(p + "sa_proj.weight", {cfg_.d_dec, cfg_.d_dec}, B.sa_proj);
      load(p + "ca_q_norm.weight", {cfg_.d_dec}, B.ca_q_norm);
      load(p + "ca_kv_norm.weight", {cfg_.d_vis}, B.ca_kv_norm);
      load(p + "ca_q.weight", {cfg_.d_dec, cfg_.d_dec}, B.ca_q);
      load(p + "ca_k.weight", {cfg_.d_dec, cfg_.d_vis}, B.ca_k);
      load(p + "ca_v.weight", {cfg_.d_dec, cfg_.d_vis}, B.ca_v);
      load(p + "ca_o.weight", {cfg_.d_dec, cfg_.d_dec}, B.ca_o);
      load(p + "ff_norm.weight", {cfg_.d_dec}, B.ff_norm);
      load(p + "ff_gate.weight", {cfg_.d_ff, cfg_.d_dec}, B.ff_gate);
      load(p + "ff_up.weight", {cfg_.d_ff, cfg_.d_dec}, B.ff_up);
      load(p + "ff_down.weight", {cfg_.d_dec, cfg_.d_ff}, B.ff_down);
    }
    load("h_out_norm.weight", {cfg_.d_dec}, h_out_norm_);
    load("h_out_proj.weight", {cfg_.d_model, cfg_.d_dec}, h_out_proj_);
  } else {
    blocks_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int b = 0; b < cfg_.n_layers; ++b) {
      const std::string p = "blocks." + std::to_string(b) + ".";
      auto &B = blocks_[static_cast<size_t>(b)];
      load(p + "q_norm.weight", {cfg_.d_model}, B.q_norm);
      load(p + "kv_norm.weight", {cfg_.d_vis}, B.kv_norm);
      load(p + "q_proj.weight", {cfg_.d_ca, cfg_.d_model}, B.q_proj);
      load(p + "k_proj.weight", {cfg_.d_ca, cfg_.d_vis}, B.k_proj);
      load(p + "v_proj.weight", {cfg_.d_ca, cfg_.d_vis}, B.v_proj);
      load(p + "o_proj.weight", {cfg_.d_model, cfg_.d_ca}, B.o_proj);
      load(p + "ff_norm.weight", {cfg_.d_model}, B.ff_norm);
      load(p + "ff_gate.weight", {cfg_.d_ff, cfg_.d_model}, B.ff_gate);
      load(p + "ff_up.weight", {cfg_.d_ff, cfg_.d_model}, B.ff_up);
      load(p + "ff_down.weight", {cfg_.d_model, cfg_.d_ff}, B.ff_down);
    }
  }

  if (threads_ > 1) pool_ = std::make_unique<PostVisionThreadPool>(threads_);
  stats_.num_parameters = n_params;
  stats_.host_bytes = static_cast<size_t>(n_params) * sizeof(float);
  stats_.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Cascade3PostVisionGraft::~Cascade3PostVisionGraft() = default;

void Cascade3PostVisionGraft::encode_visual_kv(const uint16_t *vis_feats_bf16, int ht, int wt,
                                               CachedVisualKV &out_kv) const {
  if (!vis_feats_bf16 || ht <= 0 || wt <= 0)
    throw std::invalid_argument("vision_bridge: invalid encode_visual_kv inputs");

  const int nv = ht * wt;
  const int I = cfg_.in_dim;
  const int Dv = cfg_.d_vis;
  const int P = cfg_.pos_dim;
  const int Vh = cfg_.vis_heads;
  const int Vhd = Dv / Vh;
  const float v_scale = 1.0f / std::sqrt(static_cast<float>(Vhd));
  PostVisionThreadPool *pool = pool_.get();

  // 1. Centering by vis_mean (FP32 -> BF16) + LayerNorm(eps=1e-6)
  std::vector<float> ln_out(static_cast<size_t>(nv) * I);
  auto ln_work = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const uint16_t *src = vis_feats_bf16 + static_cast<size_t>(r) * I;
      float *dst = ln_out.data() + static_cast<size_t>(r) * I;
      double mean = 0.0;
      for (int i = 0; i < I; ++i) {
        const float c = round_bf16(bf16_to_f32(src[i]) - vis_mean_[static_cast<size_t>(i)]);
        dst[i] = c;
        mean += static_cast<double>(c);
      }
      mean /= static_cast<double>(I);
      double var = 0.0;
      for (int i = 0; i < I; ++i) {
        const double d = static_cast<double>(dst[i]) - mean;
        var += d * d;
      }
      var /= static_cast<double>(I);
      const float inv_std = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(cfg_.eps)));
      for (int i = 0; i < I; ++i) {
        const float norm = static_cast<float>((static_cast<double>(dst[i]) - mean) * static_cast<double>(inv_std));
        dst[i] = round_bf16(norm * vis_in_ln_w_[static_cast<size_t>(i)] + vis_in_ln_b_[static_cast<size_t>(i)]);
      }
    }
  };
  if (pool && nv >= 8) pool->parallel_for(nv, ln_work);
  else ln_work(0, nv);

  // 2. vh = vis_in_proj(ln_out) + pos_proj(make_2d_sincos(ht, wt, pos_dim))
  std::vector<float> vh(static_cast<size_t>(nv) * Dv);
  linear_rows_bf16(ln_out.data(), vis_in_proj_.data(), nv, Dv, I, vh.data(), pool);

  std::vector<float> pos2d;
  make_2d_sincos(ht, wt, P, pos2d);
  for (float &v : pos2d) v = round_bf16(v);
  std::vector<float> pos_emb(static_cast<size_t>(nv) * Dv);
  linear_rows_bf16(pos2d.data(), pos_proj_.data(), nv, Dv, P, pos_emb.data(), pool);
  for (size_t i = 0; i < vh.size(); ++i) vh[i] = round_bf16(vh[i] + pos_emb[i]);

  // 3. vis_layers Visual Self-Attention spatial mixer
  std::vector<float> xn(static_cast<size_t>(nv) * Dv);
  std::vector<float> qkv(static_cast<size_t>(nv) * 3 * Dv);
  std::vector<float> ctx(static_cast<size_t>(nv) * Dv);
  std::vector<float> proj_out(static_cast<size_t>(nv) * Dv);
  std::vector<float> sw(static_cast<size_t>(nv) * static_cast<size_t>(std::max(cfg_.vis_ff, 1)));

  for (int ml = 0; ml < cfg_.vis_layers; ++ml) {
    const auto &L = vis_mixer_[static_cast<size_t>(ml)];
    rmsnorm_rows_bf16(vh.data(), L.norm1.data(), nv, Dv, cfg_.eps, xn.data(), pool);
    linear_rows_bf16(xn.data(), L.qkv.data(), nv, 3 * Dv, Dv, qkv.data(), pool);

    auto sa_work = [&](int hi0, int hi1) {
      std::vector<float> sc(static_cast<size_t>(nv));
      std::vector<float> acc(static_cast<size_t>(Vhd));
      for (int hi = hi0; hi < hi1; ++hi) {
        const int h = hi / nv;
        const int i = hi % nv;
        const float *qi = qkv.data() + static_cast<size_t>(i) * 3 * Dv + static_cast<size_t>(h) * Vhd;
        float smax = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < nv; ++j) {
          const float *kj = qkv.data() + static_cast<size_t>(j) * 3 * Dv + static_cast<size_t>(Dv + h * Vhd);
          const float s = dot_f32(qi, kj, Vhd) * v_scale;
          sc[static_cast<size_t>(j)] = s;
          if (s > smax) smax = s;
        }
        float ssum = 0.0f;
        for (int j = 0; j < nv; ++j) {
          const float e = std::exp(sc[static_cast<size_t>(j)] - smax);
          sc[static_cast<size_t>(j)] = e;
          ssum += e;
        }
        const float inv_sum = 1.0f / std::max(ssum, 1e-12f);
        std::fill(acc.begin(), acc.end(), 0.0f);
        for (int j = 0; j < nv; ++j) {
          const float pr = sc[static_cast<size_t>(j)] * inv_sum;
          const float *vj = qkv.data() + static_cast<size_t>(j) * 3 * Dv + static_cast<size_t>(2 * Dv + h * Vhd);
          for (int d = 0; d < Vhd; ++d) acc[static_cast<size_t>(d)] += pr * vj[d];
        }
        float *dst = ctx.data() + static_cast<size_t>(i) * Dv + static_cast<size_t>(h) * Vhd;
        for (int d = 0; d < Vhd; ++d) dst[d] = round_bf16(acc[static_cast<size_t>(d)]);
      }
    };
    if (pool && Vh * nv >= 8) pool->parallel_for(Vh * nv, sa_work);
    else sa_work(0, Vh * nv);

    linear_rows_bf16(ctx.data(), L.proj.data(), nv, Dv, Dv, proj_out.data(), pool);
    for (size_t i = 0; i < vh.size(); ++i) vh[i] = round_bf16(vh[i] + proj_out[i]);

    rmsnorm_rows_bf16(vh.data(), L.norm2.data(), nv, Dv, cfg_.eps, xn.data(), pool);
    swiglu_gate_up_bf16(xn.data(), L.gate_proj.data(), L.up_proj.data(), nv, cfg_.vis_ff, Dv, sw.data(), pool);
    linear_rows_bf16(sw.data(), L.down_proj.data(), nv, Dv, cfg_.vis_ff, proj_out.data(), pool);
    for (size_t i = 0; i < vh.size(); ++i) vh[i] = round_bf16(vh[i] + proj_out[i]);
  }

  // 4. Precompute per-block cross-attention K/V [n_heads, nv, head_dim]
  const int Hca = cfg_.n_heads;
  const int Hd = cfg_.d_ca / Hca;
  out_kv.ht = ht;
  out_kv.wt = wt;
  out_kv.nv = nv;
  out_kv.n_layers = cfg_.n_layers;
  out_kv.n_heads = Hca;
  out_kv.head_dim = Hd;
  out_kv.layer_k.resize(static_cast<size_t>(cfg_.n_layers));
  out_kv.layer_v.resize(static_cast<size_t>(cfg_.n_layers));

  std::vector<float> k_raw(static_cast<size_t>(nv) * cfg_.d_ca);
  std::vector<float> v_raw(static_cast<size_t>(nv) * cfg_.d_ca);
  for (int b = 0; b < cfg_.n_layers; ++b) {
    if (cfg_.causal_self_attn) {
      const auto &B = dec_blocks_[static_cast<size_t>(b)];
      rmsnorm_rows_bf16(vh.data(), B.ca_kv_norm.data(), nv, Dv, cfg_.eps, xn.data(), pool);
      linear_rows_bf16(xn.data(), B.ca_k.data(), nv, cfg_.d_ca, Dv, k_raw.data(), pool);
      linear_rows_bf16(xn.data(), B.ca_v.data(), nv, cfg_.d_ca, Dv, v_raw.data(), pool);
    } else {
      const auto &B = blocks_[static_cast<size_t>(b)];
      rmsnorm_rows_bf16(vh.data(), B.kv_norm.data(), nv, Dv, cfg_.eps, xn.data(), pool);
      linear_rows_bf16(xn.data(), B.k_proj.data(), nv, cfg_.d_ca, Dv, k_raw.data(), pool);
      linear_rows_bf16(xn.data(), B.v_proj.data(), nv, cfg_.d_ca, Dv, v_raw.data(), pool);
    }

    auto &kb = out_kv.layer_k[static_cast<size_t>(b)];
    auto &vb = out_kv.layer_v[static_cast<size_t>(b)];
    kb.resize(static_cast<size_t>(Hca) * nv * Hd);
    vb.resize(static_cast<size_t>(Hca) * nv * Hd);
    for (int h = 0; h < Hca; ++h) {
      for (int i = 0; i < nv; ++i) {
        const float *ks = k_raw.data() + static_cast<size_t>(i) * cfg_.d_ca + static_cast<size_t>(h) * Hd;
        const float *vs = v_raw.data() + static_cast<size_t>(i) * cfg_.d_ca + static_cast<size_t>(h) * Hd;
        float *kd = kb.data() + (static_cast<size_t>(h) * nv + i) * Hd;
        float *vd = vb.data() + (static_cast<size_t>(h) * nv + i) * Hd;
        std::memcpy(kd, ks, static_cast<size_t>(Hd) * sizeof(float));
        std::memcpy(vd, vs, static_cast<size_t>(Hd) * sizeof(float));
      }
    }
  }
}

void Cascade3PostVisionGraft::forward_from_kv(const uint16_t *h_norm_bf16, int rows,
                                              const std::vector<const CachedVisualKV *> &kv_list,
                                              uint16_t *out_bf16,
                                              PostVisionSaCache *sa_cache) const {
  if (rows <= 0) return;
  if (!h_norm_bf16 || !out_bf16)
    throw std::invalid_argument("vision_bridge: null pointer in forward_from_kv");

  const int D = cfg_.d_model;
  if (kv_list.empty()) {
    if (out_bf16 != h_norm_bf16)
      std::memcpy(out_bf16, h_norm_bf16, static_cast<size_t>(rows) * D * sizeof(uint16_t));
    return;
  }

  const int Hca = cfg_.n_heads;
  const int Hd = cfg_.d_ca / Hca;
  const float scale = 1.0f / std::sqrt(static_cast<float>(Hd));
  PostVisionThreadPool *pool = pool_.get();

  int nv_tot = 0;
  for (const CachedVisualKV *kv : kv_list) {
    if (!kv || kv->nv <= 0 || kv->n_layers != cfg_.n_layers || kv->n_heads != Hca || kv->head_dim != Hd ||
        static_cast<int>(kv->layer_k.size()) != cfg_.n_layers ||
        static_cast<int>(kv->layer_v.size()) != cfg_.n_layers) {
      throw std::invalid_argument("vision_bridge: invalid or mismatched CachedVisualKV in forward_from_kv");
    }
    nv_tot += kv->nv;
  }

  if (cfg_.causal_self_attn) {
    const int Dc = cfg_.d_dec;
    int past_len = 0;
    if (sa_cache != nullptr) {
      if (sa_cache->layer_k.empty()) {
        sa_cache->n_layers = cfg_.n_layers;
        sa_cache->n_heads = Hca;
        sa_cache->head_dim = Hd;
        sa_cache->len = 0;
        sa_cache->layer_k.assign(static_cast<size_t>(cfg_.n_layers), {});
        sa_cache->layer_v.assign(static_cast<size_t>(cfg_.n_layers), {});
      } else {
        const size_t expected_elems = static_cast<size_t>(sa_cache->len) * static_cast<size_t>(Dc);
        if (sa_cache->n_layers != cfg_.n_layers || sa_cache->n_heads != Hca ||
            sa_cache->head_dim != Hd || sa_cache->len < 0 ||
            static_cast<int>(sa_cache->layer_k.size()) != cfg_.n_layers ||
            static_cast<int>(sa_cache->layer_v.size()) != cfg_.n_layers) {
          throw std::invalid_argument("vision_bridge: mismatched PostVisionSaCache metadata");
        }
        for (int b = 0; b < cfg_.n_layers; ++b) {
          if (sa_cache->layer_k[static_cast<size_t>(b)].size() != expected_elems ||
              sa_cache->layer_v[static_cast<size_t>(b)].size() != expected_elems) {
            throw std::invalid_argument("vision_bridge: corrupted PostVisionSaCache buffer length");
          }
        }
        past_len = sa_cache->len;
      }
    }

    const int total_sa = past_len + rows;
    struct SaCacheRollbackGuard {
      PostVisionSaCache *c = nullptr;
      int orig_len = 0;
      bool armed = false;
      ~SaCacheRollbackGuard() {
        if (armed && c) {
          const size_t keep = static_cast<size_t>(orig_len) *
                              static_cast<size_t>(c->n_heads) * static_cast<size_t>(c->head_dim);
          c->len = orig_len;
          for (auto &k : c->layer_k) if (k.size() > keep) k.resize(keep);
          for (auto &v : c->layer_v) if (v.size() > keep) v.resize(keep);
        }
      }
    } cache_guard{sa_cache, past_len, sa_cache != nullptr};

    // 1. Bottleneck input projection: h_norm (BF16) -> RMSNorm -> Linear(2688->d_dec) -> FP32 z
    std::vector<float> h_in(static_cast<size_t>(rows) * D);
    for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = bf16_to_f32(h_norm_bf16[i]);

    std::vector<float> hn(static_cast<size_t>(rows) * D);
    rmsnorm_rows_bf16(h_in.data(), h_in_norm_.data(), rows, D, cfg_.eps, hn.data(), pool);
    std::vector<float> z(static_cast<size_t>(rows) * Dc);
    linear_rows_bf16(hn.data(), h_in_proj_.data(), rows, Dc, D, z.data(), pool);

    std::vector<float> z_bf16(static_cast<size_t>(rows) * Dc);
    std::vector<float> zn(static_cast<size_t>(rows) * Dc);
    std::vector<float> qkv(static_cast<size_t>(rows) * 3 * Dc);
    std::vector<float> sa_ctx(static_cast<size_t>(rows) * Dc);
    std::vector<float> q_ca(static_cast<size_t>(rows) * Dc);
    std::vector<float> ca_ctx(static_cast<size_t>(rows) * Dc);
    std::vector<float> step_delta(static_cast<size_t>(rows) * Dc);
    std::vector<float> sw(static_cast<size_t>(rows) * cfg_.d_ff);
    std::vector<float> local_k;
    std::vector<float> local_v;
    if (sa_cache == nullptr) {
      local_k.resize(static_cast<size_t>(rows) * Dc);
      local_v.resize(static_cast<size_t>(rows) * Dc);
    }

    for (int b = 0; b < cfg_.n_layers; ++b) {
      const auto &B = dec_blocks_[static_cast<size_t>(b)];

      // 2a. Causal Self-Attention over answer sequence (w/ optional per-slot KV cache)
      for (size_t i = 0; i < z.size(); ++i) z_bf16[i] = round_bf16(z[i]);
      rmsnorm_rows_bf16(z_bf16.data(), B.sa_norm.data(), rows, Dc, cfg_.eps, zn.data(), pool);
      linear_rows_bf16(zn.data(), B.sa_qkv.data(), rows, 3 * Dc, Dc, qkv.data(), pool);

      float *k_buf = nullptr;
      float *v_buf = nullptr;
      if (sa_cache != nullptr) {
        auto &kb = sa_cache->layer_k[static_cast<size_t>(b)];
        auto &vb = sa_cache->layer_v[static_cast<size_t>(b)];
        kb.resize(static_cast<size_t>(total_sa) * Dc);
        vb.resize(static_cast<size_t>(total_sa) * Dc);
        k_buf = kb.data();
        v_buf = vb.data();
      } else {
        k_buf = local_k.data();
        v_buf = local_v.data();
      }
      for (int r = 0; r < rows; ++r) {
        const float *row_qkv = qkv.data() + static_cast<size_t>(r) * 3 * Dc;
        std::memcpy(k_buf + static_cast<size_t>(past_len + r) * Dc, row_qkv + Dc, static_cast<size_t>(Dc) * sizeof(float));
        std::memcpy(v_buf + static_cast<size_t>(past_len + r) * Dc, row_qkv + 2 * Dc, static_cast<size_t>(Dc) * sizeof(float));
      }

      auto sa_work = [&](int rh0, int rh1) {
        std::vector<float> sc(static_cast<size_t>(total_sa));
        std::vector<float> acc(static_cast<size_t>(Hd));
        for (int rh = rh0; rh < rh1; ++rh) {
          const int r = rh / Hca;
          const int h = rh % Hca;
          const int attend_len = past_len + r + 1;
          const float *qr = qkv.data() + static_cast<size_t>(r) * 3 * Dc + static_cast<size_t>(h) * Hd;
          float smax = -std::numeric_limits<float>::infinity();
          for (int j = 0; j < attend_len; ++j) {
            const float *kj = k_buf + static_cast<size_t>(j) * Dc + static_cast<size_t>(h) * Hd;
            const float s = dot_f32(qr, kj, Hd) * scale;
            sc[static_cast<size_t>(j)] = s;
            if (s > smax) smax = s;
          }
          float ssum = 0.0f;
          for (int j = 0; j < attend_len; ++j) {
            const float e = std::exp(sc[static_cast<size_t>(j)] - smax);
            sc[static_cast<size_t>(j)] = e;
            ssum += e;
          }
          const float inv_sum = 1.0f / std::max(ssum, 1e-12f);
          std::fill(acc.begin(), acc.end(), 0.0f);
          for (int j = 0; j < attend_len; ++j) {
            const float pr = sc[static_cast<size_t>(j)] * inv_sum;
            const float *vj = v_buf + static_cast<size_t>(j) * Dc + static_cast<size_t>(h) * Hd;
            for (int d = 0; d < Hd; ++d) acc[static_cast<size_t>(d)] += pr * vj[d];
          }
          float *dst = sa_ctx.data() + static_cast<size_t>(r) * Dc + static_cast<size_t>(h) * Hd;
          for (int d = 0; d < Hd; ++d) dst[d] = round_bf16(acc[static_cast<size_t>(d)]);
        }
      };
      if (pool && rows * Hca >= 4) pool->parallel_for(rows * Hca, sa_work);
      else sa_work(0, rows * Hca);

      linear_rows_bf16(sa_ctx.data(), B.sa_proj.data(), rows, Dc, Dc, step_delta.data(), pool);
      for (size_t i = 0; i < z.size(); ++i) z[i] += step_delta[i];

      // 2b. Visual Cross-Attention to precomputed 2D spatial patch K/V
      for (size_t i = 0; i < z.size(); ++i) z_bf16[i] = round_bf16(z[i]);
      rmsnorm_rows_bf16(z_bf16.data(), B.ca_q_norm.data(), rows, Dc, cfg_.eps, zn.data(), pool);
      linear_rows_bf16(zn.data(), B.ca_q.data(), rows, Dc, Dc, q_ca.data(), pool);

      auto ca_work = [&](int rh0, int rh1) {
        std::vector<float> sc(static_cast<size_t>(nv_tot));
        std::vector<float> acc(static_cast<size_t>(Hd));
        for (int rh = rh0; rh < rh1; ++rh) {
          const int r = rh / Hca;
          const int h = rh % Hca;
          const float *qr = q_ca.data() + static_cast<size_t>(r) * Dc + static_cast<size_t>(h) * Hd;
          float smax = -std::numeric_limits<float>::infinity();
          int off = 0;
          for (const CachedVisualKV *kv : kv_list) {
            const float *kh = kv->layer_k[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kv->nv * Hd;
            for (int j = 0; j < kv->nv; ++j) {
              const float *kj = kh + static_cast<size_t>(j) * Hd;
              const float s = dot_f32(qr, kj, Hd) * scale;
              sc[static_cast<size_t>(off + j)] = s;
              if (s > smax) smax = s;
            }
            off += kv->nv;
          }
          float ssum = 0.0f;
          for (int j = 0; j < nv_tot; ++j) {
            const float e = std::exp(sc[static_cast<size_t>(j)] - smax);
            sc[static_cast<size_t>(j)] = e;
            ssum += e;
          }
          const float inv_sum = 1.0f / std::max(ssum, 1e-12f);
          std::fill(acc.begin(), acc.end(), 0.0f);
          off = 0;
          for (const CachedVisualKV *kv : kv_list) {
            const float *vh_ptr = kv->layer_v[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kv->nv * Hd;
            for (int j = 0; j < kv->nv; ++j) {
              const float pr = sc[static_cast<size_t>(off + j)] * inv_sum;
              const float *vj = vh_ptr + static_cast<size_t>(j) * Hd;
              for (int d = 0; d < Hd; ++d) acc[static_cast<size_t>(d)] += pr * vj[d];
            }
            off += kv->nv;
          }
          float *dst = ca_ctx.data() + static_cast<size_t>(r) * Dc + static_cast<size_t>(h) * Hd;
          for (int d = 0; d < Hd; ++d) dst[d] = round_bf16(acc[static_cast<size_t>(d)]);
        }
      };
      if (pool && rows * Hca >= 4) pool->parallel_for(rows * Hca, ca_work);
      else ca_work(0, rows * Hca);

      linear_rows_bf16(ca_ctx.data(), B.ca_o.data(), rows, Dc, Dc, step_delta.data(), pool);
      for (size_t i = 0; i < z.size(); ++i) z[i] += step_delta[i];

      // 2c. SwiGLU FFN in bottleneck d_dec
      for (size_t i = 0; i < z.size(); ++i) z_bf16[i] = round_bf16(z[i]);
      rmsnorm_rows_bf16(z_bf16.data(), B.ff_norm.data(), rows, Dc, cfg_.eps, zn.data(), pool);
      swiglu_gate_up_bf16(zn.data(), B.ff_gate.data(), B.ff_up.data(), rows, cfg_.d_ff, Dc, sw.data(), pool);
      linear_rows_bf16(sw.data(), B.ff_down.data(), rows, Dc, cfg_.d_ff, step_delta.data(), pool);
      for (size_t i = 0; i < z.size(); ++i) z[i] += step_delta[i];
    }

    // 3. Output residual projection: h_norm_f32 + h_out_proj(h_out_norm(z_bf16))
    for (size_t i = 0; i < z.size(); ++i) z_bf16[i] = round_bf16(z[i]);
    rmsnorm_rows_bf16(z_bf16.data(), h_out_norm_.data(), rows, Dc, cfg_.eps, zn.data(), pool);
    std::vector<float> out_delta(static_cast<size_t>(rows) * D);
    linear_rows_bf16(zn.data(), h_out_proj_.data(), rows, D, Dc, out_delta.data(), pool);
    for (size_t i = 0; i < h_in.size(); ++i) {
      out_bf16[i] = f32_to_bf16_rne(h_in[i] + out_delta[i]);
    }
    if (sa_cache != nullptr) {
      sa_cache->len = total_sa;
      cache_guard.armed = false;
    }
    return;
  }

  std::vector<float> x(static_cast<size_t>(rows) * D);
  for (size_t i = 0; i < x.size(); ++i) x[i] = bf16_to_f32(h_norm_bf16[i]);

  std::vector<float> x_bf16(static_cast<size_t>(rows) * D);
  std::vector<float> qn(static_cast<size_t>(rows) * D);
  std::vector<float> q(static_cast<size_t>(rows) * cfg_.d_ca);
  std::vector<float> ctx(static_cast<size_t>(rows) * cfg_.d_ca);
  std::vector<float> delta(static_cast<size_t>(rows) * D);
  std::vector<float> sw(static_cast<size_t>(rows) * cfg_.d_ff);

  for (int b = 0; b < cfg_.n_layers; ++b) {
    const auto &B = blocks_[static_cast<size_t>(b)];

    for (size_t i = 0; i < x.size(); ++i) x_bf16[i] = round_bf16(x[i]);
    rmsnorm_rows_bf16(x_bf16.data(), B.q_norm.data(), rows, D, cfg_.eps, qn.data(), pool);
    linear_rows_bf16(qn.data(), B.q_proj.data(), rows, cfg_.d_ca, D, q.data(), pool);

    auto ca_work = [&](int rh0, int rh1) {
      std::vector<float> sc(static_cast<size_t>(nv_tot));
      std::vector<float> acc(static_cast<size_t>(Hd));
      for (int rh = rh0; rh < rh1; ++rh) {
        const int r = rh / Hca;
        const int h = rh % Hca;
        const float *qr = q.data() + static_cast<size_t>(r) * cfg_.d_ca + static_cast<size_t>(h) * Hd;
        float smax = -std::numeric_limits<float>::infinity();
        int off = 0;
        for (const CachedVisualKV *kv : kv_list) {
          const float *kh = kv->layer_k[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kv->nv * Hd;
          for (int j = 0; j < kv->nv; ++j) {
            const float *kj = kh + static_cast<size_t>(j) * Hd;
            const float s = dot_f32(qr, kj, Hd) * scale;
            sc[static_cast<size_t>(off + j)] = s;
            if (s > smax) smax = s;
          }
          off += kv->nv;
        }
        float ssum = 0.0f;
        for (int j = 0; j < nv_tot; ++j) {
          const float e = std::exp(sc[static_cast<size_t>(j)] - smax);
          sc[static_cast<size_t>(j)] = e;
          ssum += e;
        }
        const float inv_sum = 1.0f / std::max(ssum, 1e-12f);
        std::fill(acc.begin(), acc.end(), 0.0f);
        off = 0;
        for (const CachedVisualKV *kv : kv_list) {
          const float *vh_ptr = kv->layer_v[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kv->nv * Hd;
          for (int j = 0; j < kv->nv; ++j) {
            const float pr = sc[static_cast<size_t>(off + j)] * inv_sum;
            const float *vj = vh_ptr + static_cast<size_t>(j) * Hd;
            for (int d = 0; d < Hd; ++d) acc[static_cast<size_t>(d)] += pr * vj[d];
          }
          off += kv->nv;
        }
        float *dst = ctx.data() + static_cast<size_t>(r) * cfg_.d_ca + static_cast<size_t>(h) * Hd;
        for (int d = 0; d < Hd; ++d) dst[d] = round_bf16(acc[static_cast<size_t>(d)]);
      }
    };
    if (pool && rows * Hca >= 4) pool->parallel_for(rows * Hca, ca_work);
    else ca_work(0, rows * Hca);

    linear_rows_bf16(ctx.data(), B.o_proj.data(), rows, D, cfg_.d_ca, delta.data(), pool);
    for (size_t i = 0; i < x.size(); ++i) x[i] += delta[i];

    for (size_t i = 0; i < x.size(); ++i) x_bf16[i] = round_bf16(x[i]);
    rmsnorm_rows_bf16(x_bf16.data(), B.ff_norm.data(), rows, D, cfg_.eps, qn.data(), pool);
    swiglu_gate_up_bf16(qn.data(), B.ff_gate.data(), B.ff_up.data(), rows, cfg_.d_ff, D, sw.data(), pool);
    linear_rows_bf16(sw.data(), B.ff_down.data(), rows, D, cfg_.d_ff, delta.data(), pool);
    for (size_t i = 0; i < x.size(); ++i) x[i] += delta[i];
  }

  for (size_t i = 0; i < x.size(); ++i) out_bf16[i] = f32_to_bf16_rne(x[i]);
}

struct Cascade3VisionStore::AllocState {
  std::mutex mu;
  std::condition_variable cv;
  int max_images = 16;
  std::vector<std::shared_ptr<const CachedVisualKV>> slots;
  std::vector<bool> used;
  std::vector<uint64_t> owners;

  explicit AllocState(int cap)
      : max_images(cap),
        slots(static_cast<size_t>(cap)),
        used(static_cast<size_t>(cap), false),
        owners(static_cast<size_t>(cap), 0) {}

  int try_acquire_locked(uint64_t owner) {
    for (int i = 0; i < max_images; ++i) {
      if (!used[static_cast<size_t>(i)]) {
        used[static_cast<size_t>(i)] = true;
        owners[static_cast<size_t>(i)] = owner;
        return i;
      }
    }
    return -1;
  }

  bool any_other_owner_locked(uint64_t owner) const {
    if (owner == 0) return true;
    for (int i = 0; i < max_images; ++i) {
      if (used[static_cast<size_t>(i)] && owners[static_cast<size_t>(i)] != owner) return true;
    }
    return false;
  }
};

Cascade3VisionStore::Cascade3VisionStore(EncodeFn encode_fn, std::unique_ptr<Cascade3PostVisionGraft> graft,
                                         int64_t vocab, int64_t max_pixels, int max_images)
    : encode_fn_(std::move(encode_fn)),
      graft_(std::move(graft)),
      vocab_(vocab),
      max_pixels_(max_pixels > 0 ? max_pixels : (int64_t(720) * 720)),
      max_images_(std::max(1, max_images)) {
  if (!encode_fn_ || !graft_) throw std::invalid_argument("Cascade3VisionStore: null encoder or graft");
  alloc_ = std::make_shared<AllocState>(max_images_);
}

Cascade3VisionStore::~Cascade3VisionStore() = default;

bool Cascade3VisionStore::add_image(const util::Image &img, server::MediaHook::Tokens &out,
                                    int &status, std::string &err, uint64_t owner) {
  std::vector<uint16_t> vis_2304;
  int ht = 0, wt = 0;
  double enc_ms = 0.0;
  if (!encode_fn_(img, max_pixels_, vis_2304, ht, wt, enc_ms, err)) {
    status = 400;
    return false;
  }
  if (ht <= 0 || wt <= 0 || static_cast<int64_t>(vis_2304.size()) !=
                                static_cast<int64_t>(ht) * wt * graft_->config().in_dim) {
    status = 500;
    err = "vision encoder returned unexpected embedding shape";
    return false;
  }

  auto kv = std::make_shared<CachedVisualKV>();
  try {
    graft_->encode_visual_kv(vis_2304.data(), ht, wt, *kv);
  } catch (const std::exception &e) {
    status = 500;
    err = e.what();
    return false;
  }

  int img_slot = -1;
  {
    std::unique_lock<std::mutex> lk(alloc_->mu);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (;;) {
      img_slot = alloc_->try_acquire_locked(owner);
      if (img_slot >= 0) break;
      if (owner != 0 && !alloc_->any_other_owner_locked(owner)) {
        status = 400;
        err = "request contains more images than the Cascade 3 vision pool holds (" +
              std::to_string(max_images_) + " images; raise --vision-images)";
        return false;
      }
      if (alloc_->cv.wait_until(lk, deadline) == std::cv_status::timeout) {
        status = 503;
        err = "Cascade 3 vision pool is busy; retry";
        return false;
      }
    }
    alloc_->slots[static_cast<size_t>(img_slot)] = std::move(kv);
  }

  const int32_t handle_tok = static_cast<int32_t>(vocab_ + img_slot);
  out.base = vocab_ + img_slot;
  out.count = 1;
  out.explicit_ids.clear();
  const auto &markers = graft_->config().marker_tokens;
  if (markers.size() >= 2) {
    for (size_t i = 0; i + 1 < markers.size(); ++i) out.explicit_ids.push_back(markers[i]);
  }
  out.explicit_ids.push_back(handle_tok);

  std::shared_ptr<AllocState> a = alloc_;
  out.lease = std::shared_ptr<void>(static_cast<void *>(a.get()), [a, img_slot](void *) {
    std::lock_guard<std::mutex> lk(a->mu);
    a->slots[static_cast<size_t>(img_slot)].reset();
    a->used[static_cast<size_t>(img_slot)] = false;
    a->owners[static_cast<size_t>(img_slot)] = 0;
    a->cv.notify_all();
  });
  status = 200;
  return true;
}

std::shared_ptr<const CachedVisualKV> Cascade3VisionStore::get_visual_kv(int64_t img_slot) const {
  if (img_slot < 0 || img_slot >= max_images_)
    throw std::out_of_range("Cascade3VisionStore::get_visual_kv out of range");
  std::lock_guard<std::mutex> lk(alloc_->mu);
  auto kv = alloc_->slots[static_cast<size_t>(img_slot)];
  if (!kv) throw std::runtime_error("Cascade3VisionStore::get_visual_kv slot is empty/released");
  return kv;
}

}  // namespace xenithium::arch::nemotron_h
