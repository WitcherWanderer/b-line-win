// SPDX-License-Identifier: Apache-2.0
#include "xenithium/arch/nemotron_h/vision_bridge.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "xenithium/util/json.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace xenithium::arch::nemotron_h {
namespace {

constexpr const char *kDefaultBridgeFile = "cascade3_inkling_vision_graft_v1.safetensors";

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
    // NaN / Inf: preserve NaN payload non-zero
    uint16_t h = static_cast<uint16_t>(u >> 16);
    if ((u & 0x007FFFFFu) != 0u && (h & 0x007Fu) == 0u) h |= 1u;
    return h;
  }
  // Round-to-nearest-even matching PyTorch / IEEE BF16
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16_rne(f)); }

struct TensorRec {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t off0 = 0;
  uint64_t off1 = 0;
};

void parse_safetensors_header(std::ifstream &in, uint64_t file_size, uint64_t &data_off,
                              std::unordered_map<std::string, TensorRec> &out) {
  if (file_size < 8) throw std::runtime_error("vision_bridge: safetensors file truncated (< 8 bytes)");
  uint64_t hdr_len = 0;
  in.read(reinterpret_cast<char *>(&hdr_len), 8);
  if (!in || hdr_len == 0 || hdr_len > (64ULL << 20) || 8ULL + hdr_len > file_size)
    throw std::runtime_error("vision_bridge: invalid safetensors header length");
  std::string hdr_str(static_cast<size_t>(hdr_len), '\0');
  in.read(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
  if (!in) throw std::runtime_error("vision_bridge: failed reading safetensors header");

  json::Value root;
  if (!json::parse(hdr_str, root) || !root.is_object())
    throw std::runtime_error("vision_bridge: invalid JSON in safetensors header");

  data_off = 8ULL + hdr_len;
  const uint64_t payload_sz = file_size - data_off;
  for (const auto &[k, v] : root.obj) {
    if (k == "__metadata__") continue;
    if (!v.is_object()) throw std::runtime_error("vision_bridge: invalid tensor entry: " + k);
    TensorRec rec;
    const std::string *dt = v.get_string("dtype");
    const json::Value *sh = v.get("shape");
    const json::Value *offs = v.get("data_offsets");
    if (!dt || !sh || !sh->is_array() || !offs || !offs->is_array() || offs->arr.size() != 2)
      throw std::runtime_error("vision_bridge: malformed tensor metadata: " + k);
    rec.dtype = *dt;
    for (const auto &dim : sh->arr) {
      if (!dim.is_number() || dim.num < 0)
        throw std::runtime_error("vision_bridge: invalid shape dim for " + k);
      rec.shape.push_back(static_cast<int64_t>(dim.num));
    }
    if (!offs->arr[0].is_number() || !offs->arr[1].is_number())
      throw std::runtime_error("vision_bridge: non-numeric data_offsets for " + k);
    const double s0 = offs->arr[0].num;
    const double s1 = offs->arr[1].num;
    if (s0 < 0 || s1 < s0 || static_cast<uint64_t>(s1) > payload_sz)
      throw std::runtime_error("vision_bridge: out-of-bounds data_offsets for " + k);
    rec.off0 = static_cast<uint64_t>(s0);
    rec.off1 = static_cast<uint64_t>(s1);
    out.emplace(k, std::move(rec));
  }
}

void read_tensor_f32_and_bf16(std::ifstream &in, uint64_t data_off,
                              const std::unordered_map<std::string, TensorRec> &hdr,
                              const std::string &name, const std::vector<int64_t> &expect_shape,
                              std::vector<float> *dst_f32, std::vector<uint16_t> *dst_bf16) {
  auto it = hdr.find(name);
  if (it == hdr.end()) throw std::runtime_error("vision_bridge: missing required tensor: " + name);
  const TensorRec &r = it->second;
  if (r.shape != expect_shape) {
    throw std::runtime_error("vision_bridge: shape mismatch for " + name);
  }
  int64_t nelems = 1;
  for (int64_t d : expect_shape) nelems *= d;
  const uint64_t nbytes = r.off1 - r.off0;

  in.seekg(static_cast<std::streamoff>(data_off + r.off0), std::ios::beg);
  if (!in) throw std::runtime_error("vision_bridge: seek failed for " + name);

  if (r.dtype == "BF16") {
    if (nbytes != static_cast<uint64_t>(nelems) * 2ULL)
      throw std::runtime_error("vision_bridge: byte size mismatch (BF16) for " + name);
    std::vector<uint16_t> raw(static_cast<size_t>(nelems));
    in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(nbytes));
    if (!in) throw std::runtime_error("vision_bridge: read failed for " + name);
    for (int64_t i = 0; i < nelems; ++i) {
      const float fv = bf16_to_f32(raw[static_cast<size_t>(i)]);
      if (!std::isfinite(fv)) throw std::runtime_error("vision_bridge: non-finite weight in " + name);
    }
    if (dst_f32) {
      dst_f32->resize(static_cast<size_t>(nelems));
      for (int64_t i = 0; i < nelems; ++i) (*dst_f32)[static_cast<size_t>(i)] = bf16_to_f32(raw[static_cast<size_t>(i)]);
    }
    if (dst_bf16) *dst_bf16 = std::move(raw);
  } else if (r.dtype == "F32") {
    if (nbytes != static_cast<uint64_t>(nelems) * 4ULL)
      throw std::runtime_error("vision_bridge: byte size mismatch (F32) for " + name);
    std::vector<float> raw(static_cast<size_t>(nelems));
    in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(nbytes));
    if (!in) throw std::runtime_error("vision_bridge: read failed for " + name);
    for (int64_t i = 0; i < nelems; ++i) {
      if (!std::isfinite(raw[static_cast<size_t>(i)]))
        throw std::runtime_error("vision_bridge: non-finite weight in " + name);
    }
    if (dst_bf16) {
      dst_bf16->resize(static_cast<size_t>(nelems));
      for (int64_t i = 0; i < nelems; ++i) (*dst_bf16)[static_cast<size_t>(i)] = f32_to_bf16_rne(raw[static_cast<size_t>(i)]);
    }
    if (dst_f32) *dst_f32 = std::move(raw);
  } else {
    throw std::runtime_error("vision_bridge: unsupported dtype " + r.dtype + " for " + name + " (expected BF16 or F32)");
  }
}

void rmsnorm_rows_bf16_f32(const float *in, const float *weight, float *out,
                           int rows, int dim, float eps, int threads) {
  (void)threads;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (rows >= 4)
#endif
  for (int r = 0; r < rows; ++r) {
    const float *xr = in + static_cast<size_t>(r) * dim;
    float *yr = out + static_cast<size_t>(r) * dim;
    double ss = 0.0;
    for (int d = 0; d < dim; ++d) {
      const double v = static_cast<double>(xr[d]);
      ss += v * v;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps)));
    for (int d = 0; d < dim; ++d) {
      // Exact match to PyTorch RMSNorm.forward: (xf * rms).to(bf16) * weight.to(bf16)
      const float normed_b = round_bf16(xr[d] * inv);
      yr[d] = round_bf16(normed_b * weight[d]);
    }
  }
}

}  // namespace

std::string resolve_cascade3_vision_bridge_file(const std::string &model_dir, const std::string &bridge_opt) {
  namespace fs = std::filesystem;
  auto pick = [](const fs::path &p) -> std::string {
    std::error_code ec;
    if (fs::is_regular_file(p, ec)) return p.string();
    if (fs::is_directory(p, ec)) {
      const fs::path cand = p / kDefaultBridgeFile;
      if (fs::is_regular_file(cand, ec)) return cand.string();
    }
    return {};
  };

  if (!bridge_opt.empty()) {
    const std::string hit = pick(fs::path(bridge_opt));
    if (!hit.empty()) return hit;
    throw std::runtime_error("nemotron_h --vision-bridge not found: " + bridge_opt);
  }
  const fs::path md(model_dir);
  for (const fs::path &cand : {
           md / "vision-bridge" / kDefaultBridgeFile,
           md / kDefaultBridgeFile,
           md.parent_path() / "cascade3-vision-bridge" / kDefaultBridgeFile,
       }) {
    const std::string hit = pick(cand);
    if (!hit.empty()) return hit;
  }
  throw std::runtime_error(
      "nemotron_h --vision requires a Cascade3-InklingVision bridge checkpoint (pass --vision-bridge PATH or place " +
      std::string(kDefaultBridgeFile) + " under <model_dir>/vision-bridge/)");
}

Cascade3VisionBridge::Cascade3VisionBridge(const std::string &path, int threads)
    : threads_(std::max(1, threads)) {
  namespace fs = std::filesystem;
  const auto t0 = std::chrono::steady_clock::now();

  fs::path st_path(path);
  if (fs::is_directory(st_path)) st_path /= kDefaultBridgeFile;
  if (!fs::is_regular_file(st_path))
    throw std::runtime_error("vision_bridge: cannot open safetensors file: " + st_path.string());

  // Optional adjacent config.json overrides defaults cleanly
  const fs::path cfg_path = st_path.parent_path() / "config.json";
  if (fs::is_regular_file(cfg_path)) {
    std::ifstream cf(cfg_path);
    std::ostringstream ss;
    ss << cf.rdbuf();
    json::Value jv;
    if (json::parse(ss.str(), jv) && jv.is_object()) {
      if (const json::Value *v = jv.get("in_dim"); v && v->is_number()) cfg_.in_dim = static_cast<int>(v->num);
      if (const json::Value *v = jv.get("out_dim"); v && v->is_number()) cfg_.out_dim = static_cast<int>(v->num);
      if (const json::Value *v = jv.get("hidden_dim"); v && v->is_number()) cfg_.hidden_dim = static_cast<int>(v->num);
      if (const json::Value *v = jv.get("target_rms"); v && v->is_number()) cfg_.target_rms = static_cast<float>(v->num);
      if (const json::Value *v = jv.get("eps"); v && v->is_number()) cfg_.eps = static_cast<float>(v->num);
      if (const json::Value *v = jv.get("image_token_id"); v && v->is_number())
        cfg_.image_token_id = static_cast<int32_t>(v->num);
    }
  }
  if (cfg_.in_dim <= 0 || cfg_.out_dim <= 0 || cfg_.hidden_dim <= 0 || cfg_.eps <= 0.0f)
    throw std::runtime_error("vision_bridge: invalid config dimensions");

  const uint64_t fsz = fs::file_size(st_path);
  std::ifstream in(st_path, std::ios::binary);
  if (!in) throw std::runtime_error("vision_bridge: failed opening " + st_path.string());

  uint64_t data_off = 0;
  std::unordered_map<std::string, TensorRec> hdr;
  parse_safetensors_header(in, fsz, data_off, hdr);

  const int64_t I = cfg_.in_dim;
  const int64_t O = cfg_.out_dim;
  const int64_t M = cfg_.hidden_dim;
  read_tensor_f32_and_bf16(in, data_off, hdr, "pre_norm.weight", {I}, &pre_norm_, nullptr);
  read_tensor_f32_and_bf16(in, data_off, hdr, "res_proj.weight", {O, I}, &res_proj_, nullptr);
  read_tensor_f32_and_bf16(in, data_off, hdr, "gate_proj.weight", {M, I}, &gate_proj_, nullptr);
  read_tensor_f32_and_bf16(in, data_off, hdr, "up_proj.weight", {M, I}, &up_proj_, nullptr);
  read_tensor_f32_and_bf16(in, data_off, hdr, "down_proj.weight", {O, M}, &down_proj_, nullptr);
  read_tensor_f32_and_bf16(in, data_off, hdr, "post_norm.weight", {O}, &post_norm_, nullptr);
  read_tensor_f32_and_bf16(in, data_off, hdr, "vision_start_emb", {O}, nullptr, &start_emb_);
  read_tensor_f32_and_bf16(in, data_off, hdr, "vision_row_sep_emb", {O}, nullptr, &row_sep_emb_);
  read_tensor_f32_and_bf16(in, data_off, hdr, "vision_end_emb", {O}, nullptr, &end_emb_);

  stats_.num_parameters = I + O * I + 2 * M * I + O * M + O + 3 * O;
  stats_.host_bytes = (pre_norm_.size() + res_proj_.size() + gate_proj_.size() +
                       up_proj_.size() + down_proj_.size() + post_norm_.size()) * sizeof(float) +
                      (start_emb_.size() + row_sep_emb_.size() + end_emb_.size()) * sizeof(uint16_t);
  stats_.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

Cascade3VisionBridge::~Cascade3VisionBridge() = default;

void Cascade3VisionBridge::project(const uint16_t *vis_feats_bf16, int ht, int wt,
                                   std::vector<uint16_t> &out_bf16) const {
  if (!vis_feats_bf16 || ht <= 0 || wt <= 0)
    throw std::invalid_argument("vision_bridge::project: invalid vis_feats or grid");
  const int64_t n_vis_64 = static_cast<int64_t>(ht) * static_cast<int64_t>(wt);
  if (n_vis_64 <= 0 || n_vis_64 > (1LL << 20))
    throw std::invalid_argument("vision_bridge::project: grid exceeds maximum visual token count");
  const int n_vis = static_cast<int>(n_vis_64);
  const int I = cfg_.in_dim;
  const int O = cfg_.out_dim;
  const int M = cfg_.hidden_dim;

  // 1. Convert input BF16 -> FP32 and apply pre_norm (matching PyTorch RMSNorm BF16 rounding)
  std::vector<float> x_raw(static_cast<size_t>(n_vis) * I);
  for (size_t k = 0; k < x_raw.size(); ++k) x_raw[k] = bf16_to_f32(vis_feats_bf16[k]);
  std::vector<float> x_norm(static_cast<size_t>(n_vis) * I);
  rmsnorm_rows_bf16_f32(x_raw.data(), pre_norm_.data(), x_norm.data(), n_vis, I, cfg_.eps, threads_);

  // 2. Parallel per-token SwiGLU + residual linear projection:
  //    y_pre[r, o] = res_proj[o] . x[r] + down_proj[o] . (silu(gate_proj . x[r]) * (up_proj . x[r]))
  std::vector<float> y_pre(static_cast<size_t>(n_vis) * O);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_)
#endif
  {
    std::vector<float> h_buf(static_cast<size_t>(M));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int r = 0; r < n_vis; ++r) {
      const float *xr = x_norm.data() + static_cast<size_t>(r) * I;
      for (int m = 0; m < M; ++m) {
        const float *wg = gate_proj_.data() + static_cast<size_t>(m) * I;
        const float *wu = up_proj_.data() + static_cast<size_t>(m) * I;
        float sg = 0.0f;
        float su = 0.0f;
        for (int i = 0; i < I; ++i) {
          const float xv = xr[i];
          sg += wg[i] * xv;
          su += wu[i] * xv;
        }
        const float g_b = round_bf16(sg);
        const float u_b = round_bf16(su);
        const float silu_g = round_bf16(g_b / (1.0f + std::exp(-g_b)));
        h_buf[static_cast<size_t>(m)] = round_bf16(silu_g * u_b);
      }

      float *yr = y_pre.data() + static_cast<size_t>(r) * O;
      for (int o = 0; o < O; ++o) {
        const float *wr = res_proj_.data() + static_cast<size_t>(o) * I;
        const float *wd = down_proj_.data() + static_cast<size_t>(o) * M;
        float sr = 0.0f;
        for (int i = 0; i < I; ++i) sr += wr[i] * xr[i];
        float sd = 0.0f;
        for (int m = 0; m < M; ++m) sd += wd[m] * h_buf[static_cast<size_t>(m)];
        yr[o] = round_bf16(round_bf16(sr) + round_bf16(sd));
      }
    }
  }

  // 3. post_norm
  std::vector<float> y_norm(static_cast<size_t>(n_vis) * O);
  rmsnorm_rows_bf16_f32(y_pre.data(), post_norm_.data(), y_norm.data(), n_vis, O, cfg_.eps, threads_);

  // 4. Interleave 2D layout tokens: [start, row_0, row_sep, row_1, ..., row_{ht-1}, end]
  const int64_t n_out = output_tokens(ht, wt);
  out_bf16.resize(static_cast<size_t>(n_out) * O);
  uint16_t *dst = out_bf16.data();
  std::memcpy(dst, start_emb_.data(), static_cast<size_t>(O) * sizeof(uint16_t));
  dst += O;
  for (int row = 0; row < ht; ++row) {
    const float *src_row = y_norm.data() + static_cast<size_t>(row) * wt * O;
    const size_t cnt = static_cast<size_t>(wt) * O;
    for (size_t k = 0; k < cnt; ++k) dst[k] = f32_to_bf16_rne(src_row[k]);
    dst += cnt;
    if (row + 1 < ht) {
      std::memcpy(dst, row_sep_emb_.data(), static_cast<size_t>(O) * sizeof(uint16_t));
      dst += O;
    }
  }
  std::memcpy(dst, end_emb_.data(), static_cast<size_t>(O) * sizeof(uint16_t));
}

// ---- Cascade3VisionStore (Host-RAM lease-managed ring buffer, 0.000 GiB GPU VRAM) ----

struct Cascade3VisionStore::AllocState {
  std::mutex mu;
  std::condition_variable cv;
  int64_t cap = 0;
  std::vector<std::pair<int64_t, int64_t>> free_spans;
  std::unordered_map<uint64_t, int64_t> owner_rows;

  explicit AllocState(int64_t c) : cap(c) { free_spans.push_back({0, c}); }

  int64_t try_alloc(int64_t need, uint64_t owner) {
    for (size_t i = 0; i < free_spans.size(); ++i) {
      if (free_spans[i].second >= need) {
        const int64_t base = free_spans[i].first;
        if (free_spans[i].second == need)
          free_spans.erase(free_spans.begin() + static_cast<ptrdiff_t>(i));
        else {
          free_spans[i].first += need;
          free_spans[i].second -= need;
        }
        if (owner != 0) owner_rows[owner] += need;
        return base;
      }
    }
    return -1;
  }

  void release(int64_t base, int64_t n, uint64_t owner) {
    std::lock_guard<std::mutex> lk(mu);
    if (owner != 0) {
      auto it = owner_rows.find(owner);
      if (it != owner_rows.end()) {
        it->second -= n;
        if (it->second <= 0) owner_rows.erase(it);
      }
    }
    free_spans.push_back({base, n});
    std::sort(free_spans.begin(), free_spans.end());
    std::vector<std::pair<int64_t, int64_t>> merged;
    merged.reserve(free_spans.size());
    for (auto &s : free_spans) {
      if (!merged.empty() && merged.back().first + merged.back().second == s.first)
        merged.back().second += s.second;
      else
        merged.push_back(s);
    }
    free_spans.swap(merged);
    cv.notify_all();
  }
};

Cascade3VisionStore::Cascade3VisionStore(EncodeFn encode_fn, std::unique_ptr<Cascade3VisionBridge> bridge,
                                         int64_t vocab, int64_t max_pixels, int max_images, int tile_size)
    : encode_fn_(std::move(encode_fn)),
      bridge_(std::move(bridge)),
      vocab_(vocab),
      max_pixels_(max_pixels) {
  if (!encode_fn_ || !bridge_)
    throw std::invalid_argument("Cascade3VisionStore: encoder callback and bridge must be non-null");
  out_dim_ = bridge_->config().out_dim;
  const int64_t tile = std::max(1, tile_size);
  const int64_t max_tiles = (max_pixels + tile * tile - 1) / (tile * tile);
  // Worst-case 2D layout overhead (1xN or Nx1 strip): ht*(wt+1)+1 <= 2*max_tiles + 1
  const int64_t max_rows_per_img = std::max<int64_t>(128, max_tiles * 2 + 64);
  cap_rows_ = std::max<int64_t>(max_rows_per_img, max_rows_per_img * std::max(1, max_images));
  pool_.resize(static_cast<size_t>(cap_rows_) * out_dim_, 0);
  alloc_ = std::make_shared<AllocState>(cap_rows_);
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
  const int64_t n_vis = static_cast<int64_t>(ht) * wt;
  if (n_vis <= 0 || static_cast<int64_t>(vis_2304.size()) != n_vis * bridge_->config().in_dim) {
    status = 500;
    err = "vision_bridge: vision encoder output shape mismatch";
    return false;
  }

  std::vector<uint16_t> proj_2688;
  bridge_->project(vis_2304.data(), ht, wt, proj_2688);
  const int64_t n_tokens = Cascade3VisionBridge::output_tokens(ht, wt);
  if (n_tokens <= 0 || n_tokens > cap_rows_) {
    status = 400;
    err = "image produces " + std::to_string(n_tokens) + " visual tokens, exceeding vision store capacity " +
          std::to_string(cap_rows_);
    return false;
  }

  int64_t base = -1;
  std::shared_ptr<void> lease;
  {
    std::unique_lock<std::mutex> lk(alloc_->mu);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((base = alloc_->try_alloc(n_tokens, owner)) < 0) {
      const int64_t held_by_owner = (owner != 0 && alloc_->owner_rows.count(owner)) ? alloc_->owner_rows[owner] : 0;
      if (held_by_owner + n_tokens > cap_rows_) {
        status = 400;
        err = "request's images exceed vision store capacity (" + std::to_string(cap_rows_) + " rows)";
        return false;
      }
      if (alloc_->cv.wait_until(lk, deadline) == std::cv_status::timeout) {
        status = 503;
        err = "vision store busy (all image slots in use)";
        return false;
      }
    }
    // Write exclusively owned disjoint span under mutex before publishing lease (memory-visibility + exception-safe).
    std::memcpy(pool_.data() + static_cast<size_t>(base) * out_dim_, proj_2688.data(),
                static_cast<size_t>(n_tokens) * out_dim_ * sizeof(uint16_t));
  }
  lease = std::shared_ptr<void>(
      reinterpret_cast<void *>(1),
      [st = alloc_, base, n_tokens, owner](void *) { st->release(base, n_tokens, owner); });

  out.base = static_cast<int32_t>(vocab_ + base);
  out.count = static_cast<int>(n_tokens);
  out.lease = std::move(lease);
  return true;
}

const uint16_t *Cascade3VisionStore::row_ptr(int64_t row) const {
  if (row < 0 || row >= cap_rows_)
    throw std::out_of_range("Cascade3VisionStore::row_ptr out of range");
  return pool_.data() + static_cast<size_t>(row) * out_dim_;
}

}  // namespace xenithium::arch::nemotron_h
