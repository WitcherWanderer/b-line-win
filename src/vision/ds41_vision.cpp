// SPDX-License-Identifier: Apache-2.0
// B-Line universal native C++20/SYCL/oneDNN DeepSeek-V4.1 Vision Tower (MIT-licensed weights).
// Supports BOTH --vision 1 (GPU Q8-g128, ~406 MiB ViT-only / ~478 MiB Full) AND --vision-cpu 1 (0.000 GiB VRAM).
#include "xenithium/vision/ds41_vision.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/model/vision.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::vision {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace fs = std::filesystem;

[[noreturn]] void vfail(const std::string &msg) { throw std::runtime_error("ds41 vision: " + msg); }

Ds41VisionConfig load_ds41_vision_config(const std::string &path) {
  std::ifstream ifs(path);
  if (!ifs) vfail("cannot open " + path);
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  std::string jerr;
  json::Value root;
  if (!json::parse(raw, root, &jerr) || !root.is_object()) vfail("bad JSON in " + path + ": " + jerr);

  auto gi = [&](const char *k, int def) {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<int>(std::llround(v->num)) : def;
  };
  auto gi64 = [&](const char *k, int64_t def) {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<int64_t>(std::llround(v->num)) : def;
  };
  auto gf = [&](const char *k, float def) {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<float>(v->num) : def;
  };
  auto gb = [&](const char *k, bool def) {
    const json::Value *v = root.get(k);
    return (v && v->is_bool()) ? v->b : def;
  };

  Ds41VisionConfig c;
  c.layers = gi("num_hidden_layers", 32);
  c.hidden = gi("hidden_size", 1024);
  c.heads = gi("num_attention_heads", 16);
  c.intermediate = gi("intermediate_size", 2816);
  c.patch_size = gi("patch_size", 14);
  c.downsample_ratio = gi("downsample_ratio", 3);
  c.max_image_tokens = gi("max_image_tokens", 1024);
  c.min_pixels = gi64("min_pixels", 295936);
  c.max_wh_ratio = gf("max_wh_ratio", 0.0f);
  c.rope_theta = gf("rope_theta", 10000.0f);
  c.rms_norm_eps = gf("rms_norm_eps", 1e-6f);
  c.has_aligner = gb("has_aligner", false);
  c.aligner_dim = gi("aligner_dim", c.has_aligner ? 5120 : 0);
  c.group = gi("group", 128);

  if (c.layers <= 0 || c.hidden <= 0 || c.heads <= 0 || (c.hidden % c.heads) != 0 || (c.head_dim() % 4) != 0)
    vfail("invalid layers/hidden/heads in " + path);
  if (c.patch_size <= 0 || c.downsample_ratio <= 0) vfail("invalid patch_size/downsample_ratio in " + path);
  if (c.group != 128 && c.group != 64 && c.group != 32) vfail("unsupported Q8 group size " + std::to_string(c.group));
  if ((c.hidden % c.group) != 0 || (c.intermediate % c.group) != 0)
    vfail("hidden and intermediate must be divisible by Q8 group size");
  if (c.has_aligner) {
    if (c.aligner_dim <= 0 || (c.aligner_dim % c.group) != 0 || (c.aligner_in_dim() % c.group) != 0)
      vfail("aligner_dim and aligner_in_dim must be divisible by Q8 group size");
  }
  return c;
}

inline uint16_t f32_to_bf16_bits(float v) { return kernels::bf16_bits(v); }
inline float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// ---- GPU Kernels (100% strict power-of-2 work-groups!) --------------------------------------------------------------

class Ds41VisDequantS8K;
class Ds41VisRmsNormK;
class Ds41VisSwiGluK;
class Ds41VisUnfold3x3K;
class Ds41VisF32ToBf16K;
class Ds41VisBf16ToF32K;
class Ds41VisAddResK;

void gpu_bf16_to_f32(sycl::queue &q, size_t n, const bf16 *src, float *dst) {
  constexpr size_t kWg = 256;
  const size_t gsz = ((n + kWg - 1) / kWg) * kWg;
  q.parallel_for<Ds41VisBf16ToF32K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t idx = it.get_global_id(0);
    if (idx < n) dst[idx] = static_cast<float>(src[idx]);
  });
}

void gpu_add_bf16_to_f32(sycl::queue &q, size_t n, float *res, const bf16 *delta) {
  constexpr size_t kWg = 256;
  const size_t gsz = ((n + kWg - 1) / kWg) * kWg;
  q.parallel_for<Ds41VisAddResK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t idx = it.get_global_id(0);
    if (idx < n) res[idx] += static_cast<float>(delta[idx]);
  });
}

void gpu_dequant_s8_to_bf16(sycl::queue &q, int n, int k, int group, const int8_t *w_s8, const float *scales,
                            bf16 *out) {
  const int ng = k / group;
  const size_t total = static_cast<size_t>(n) * static_cast<size_t>(k);
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<Ds41VisDequantS8K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t idx = it.get_global_id(0);
    if (idx >= total) return;
    const size_t row = idx / static_cast<size_t>(k);
    const size_t col = idx - row * static_cast<size_t>(k);
    const float sc = scales[row * static_cast<size_t>(ng) + col / static_cast<size_t>(group)];
    out[idx] = bf16(static_cast<float>(w_s8[idx]) * sc);
  });
}

void gpu_rmsnorm_f32_to_bf16(sycl::queue &q, int rows, int hidden, const float *x, const bf16 *w, float eps, bf16 *y) {
  constexpr size_t kWg = 256;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWg), h);
    h.parallel_for<Ds41VisRmsNormK>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg),
        [=](sycl::nd_item<1> it) {
          const int r = static_cast<int>(it.get_group(0));
          const int tid = static_cast<int>(it.get_local_id(0));
          const float *xr = x + static_cast<size_t>(r) * hidden;
          bf16 *yr = y + static_cast<size_t>(r) * hidden;
          float s2 = 0.0f;
          for (int c = tid; c < hidden; c += static_cast<int>(kWg)) {
            const float v = xr[c];
            s2 += v * v;
          }
          sm[tid] = s2;
          sycl::group_barrier(it.get_group());
          for (int s = static_cast<int>(kWg) / 2; s > 0; s >>= 1) {
            if (tid < s) sm[tid] += sm[tid + s];
            sycl::group_barrier(it.get_group());
          }
          const float inv = sycl::rsqrt(sm[0] / static_cast<float>(hidden) + eps);
          for (int c = tid; c < hidden; c += static_cast<int>(kWg)) {
            yr[c] = bf16(xr[c] * inv * static_cast<float>(w[c]));
          }
        });
  });
}

// SwiGLU over [rows, 2 * inter] BF16 -> [rows, inter] BF16: silu(gate) * up
void gpu_swiglu_bf16(sycl::queue &q, int rows, int inter, const bf16 *in_2i, bf16 *out_i) {
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(inter);
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<Ds41VisSwiGluK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t gid = it.get_global_id(0);
    if (gid >= total) return;
    const size_t r = gid / static_cast<size_t>(inter);
    const size_t c = gid - r * static_cast<size_t>(inter);
    const bf16 *row = in_2i + r * (2u * static_cast<size_t>(inter));
    const float g = static_cast<float>(row[c]);
    const float u = static_cast<float>(row[c + static_cast<size_t>(inter)]);
    const float silu_g = g / (1.0f + sycl::exp(-g));
    out_i[gid] = bf16(silu_g * u);
  });
}

// 3x3 channel-major zero-padded unfold:
// in_vit: [n_vit_h * n_vit_w, hidden] -> out: [n_llm_h * n_llm_w, hidden * r * r]
// Matches PyTorch: x.view(n_h, n_w, C).permute(2, 0, 1) -> F.pad(0, -n_w%r, 0, -n_h%r) -> F.unfold(r, stride=r).transpose(0,1)
void gpu_unfold_3x3_bf16(sycl::queue &q, const bf16 *in_vit, int n_vit_h, int n_vit_w, int hidden, int r,
                         bf16 *out, int n_llm_h, int n_llm_w) {
  const int rr = r * r;
  const int out_dim = hidden * rr;
  const size_t n_tok = static_cast<size_t>(n_llm_h) * static_cast<size_t>(n_llm_w);
  const size_t total = n_tok * static_cast<size_t>(out_dim);
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<Ds41VisUnfold3x3K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t gid = it.get_global_id(0);
    if (gid >= total) return;
    const size_t tok = gid / static_cast<size_t>(out_dim);
    const int col = static_cast<int>(gid - tok * static_cast<size_t>(out_dim));
    const int oh = static_cast<int>(tok) / n_llm_w;
    const int ow = static_cast<int>(tok) - oh * n_llm_w;
    const int ch = col / rr;
    const int rem = col - ch * rr;
    const int dr = rem / r;
    const int dc = rem - dr * r;
    const int ih = oh * r + dr;
    const int iw = ow * r + dc;
    if (ih < n_vit_h && iw < n_vit_w) {
      out[gid] = in_vit[(static_cast<size_t>(ih) * n_vit_w + iw) * hidden + ch];
    } else {
      out[gid] = bf16(0.0f);
    }
  });
}

void gpu_f32_to_bf16(sycl::queue &q, size_t n, const float *src, bf16 *dst) {
  constexpr size_t kWg = 256;
  const size_t gsz = ((n + kWg - 1) / kWg) * kWg;
  q.parallel_for<Ds41VisF32ToBf16K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_id(0);
    if (i < n) dst[i] = bf16(src[i]);
  });
}

// ---- CPU Helpers (0.000 GiB GPU VRAM!) ------------------------------------------------------------------------------

void cpu_parallel_for(int n_items, int max_threads, const std::function<void(int, int)> &fn) {
  if (n_items <= 0) return;
  const int nt = std::max(1, std::min(max_threads, n_items));
  if (nt == 1) {
    fn(0, n_items);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt - 1));
  const int chunk = (n_items + nt - 1) / nt;
  for (int t = 1; t < nt; ++t) {
    const int b = t * chunk;
    const int e = std::min(n_items, b + chunk);
    if (b < e) pool.emplace_back([&, b, e] { fn(b, e); });
  }
  fn(0, std::min(n_items, chunk));
  for (auto &th : pool) th.join();
}

void cpu_dequant_s8_to_f32(int n, int k, int group, const int8_t *w_s8, const float *scales, float *out, int threads) {
  const int ng = k / group;
  cpu_parallel_for(n, threads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const int8_t *sr = w_s8 + static_cast<size_t>(r) * k;
      const float *scr = scales + static_cast<size_t>(r) * ng;
      float *dr = out + static_cast<size_t>(r) * k;
      for (int g = 0; g < ng; ++g) {
        const float sc = scr[g];
        const int base = g * group;
        for (int j = 0; j < group; ++j) {
          dr[base + j] = static_cast<float>(sr[base + j]) * sc;
        }
      }
    }
  });
}

void cpu_rmsnorm_f32(int rows, int hidden, const float *x, const float *w, float eps, float *y, int threads) {
  cpu_parallel_for(rows, threads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float *xr = x + static_cast<size_t>(r) * hidden;
      float *yr = y + static_cast<size_t>(r) * hidden;
      double s2 = 0.0;
      for (int c = 0; c < hidden; ++c) s2 += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
      const float inv = 1.0f / std::sqrt(static_cast<float>(s2 / static_cast<double>(hidden)) + eps);
      for (int c = 0; c < hidden; ++c) yr[c] = xr[c] * inv * w[c];
    }
  });
}

void cpu_rope_2d_qkv_f32(int seq, int heads, int hd, const float *cs, const float *sn, float *qkv, int threads) {
  const int half = hd / 2;
  const int stride = 3 * heads * hd;
  cpu_parallel_for(seq, threads, [&](int p0, int p1) {
    for (int p = p0; p < p1; ++p) {
      const float *cp = cs + static_cast<size_t>(p) * half;
      const float *sp = sn + static_cast<size_t>(p) * half;
      float *base = qkv + static_cast<size_t>(p) * stride;
      for (int h = 0; h < 2 * heads; ++h) {
        float *b = base + h * hd;
        for (int i = 0; i < half; ++i) {
          const float x1 = b[i], x2 = b[i + half];
          const float c = cp[i], s = sp[i];
          b[i] = x1 * c - x2 * s;
          b[i + half] = x2 * c + x1 * s;
        }
      }
    }
  });
}

void cpu_sdpa_f32(int seq, int heads, int hd, const float *qkv, float *out, int threads) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int stride = 3 * heads * hd;
  const int hdim = heads * hd;
  cpu_parallel_for(heads, threads, [&](int h0, int h1) {
    std::vector<float> scores(static_cast<size_t>(seq));
    for (int h = h0; h < h1; ++h) {
      const int q_off = h * hd;
      const int k_off = hdim + h * hd;
      const int v_off = 2 * hdim + h * hd;
      for (int qi = 0; qi < seq; ++qi) {
        const float *qp = qkv + static_cast<size_t>(qi) * stride + q_off;
        float mx = -1e30f;
        for (int ki = 0; ki < seq; ++ki) {
          const float *kp = qkv + static_cast<size_t>(ki) * stride + k_off;
          float dot = 0.0f;
          for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
          const float sc = dot * scale;
          scores[static_cast<size_t>(ki)] = sc;
          if (sc > mx) mx = sc;
        }
        float sum = 0.0f;
        for (int ki = 0; ki < seq; ++ki) {
          const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
          scores[static_cast<size_t>(ki)] = e;
          sum += e;
        }
        const float inv = 1.0f / sum;
        float *op = out + static_cast<size_t>(qi) * hdim + h * hd;
        std::memset(op, 0, static_cast<size_t>(hd) * sizeof(float));
        for (int ki = 0; ki < seq; ++ki) {
          const float p = scores[static_cast<size_t>(ki)] * inv;
          const float *vp = qkv + static_cast<size_t>(ki) * stride + v_off;
          for (int d = 0; d < hd; ++d) op[d] += p * vp[d];
        }
      }
    }
  });
}

void cpu_swiglu_f32(int rows, int inter, const float *in_2i, float *out_i, int threads) {
  cpu_parallel_for(rows, threads, [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float *sr = in_2i + static_cast<size_t>(r) * (2 * inter);
      float *dr = out_i + static_cast<size_t>(r) * inter;
      for (int c = 0; c < inter; ++c) {
        const float g = sr[c];
        const float u = sr[c + inter];
        dr[c] = (g / (1.0f + std::exp(-g))) * u;
      }
    }
  });
}

// ---- Weight Storage Structures --------------------------------------------------------------------------------------

struct Q8Linear {
  int n = 0, k = 0;
  // GPU buffers (when !cpu_offload)
  int8_t *d_q8 = nullptr;
  float *d_sc = nullptr;
  bf16 *d_bias = nullptr;
  // Host buffers (when cpu_offload)
  std::vector<int8_t> h_q8;
  std::vector<float> h_sc;
  std::vector<float> h_bias;
};

struct BlockWeights {
  bf16 *d_norm1 = nullptr;
  bf16 *d_norm2 = nullptr;
  std::vector<float> h_norm1;
  std::vector<float> h_norm2;
  Q8Linear wqkv;
  Q8Linear wo;
  Q8Linear mlp_w1;
  Q8Linear mlp_w2;
};

}  // namespace

// ---- Host-Testable Public Math Functions ----------------------------------------------------------------------------

Ds41GridPlan plan_ds41_image_grid(int width, int height, const Ds41VisionConfig &cfg) {
  if (width <= 0 || height <= 0) vfail("image dimensions must be positive");
  const int p = cfg.patch_size;
  const int r = cfg.downsample_ratio;
  const int max_tok = cfg.max_image_tokens;

  double w = static_cast<double>(width);
  double h = static_cast<double>(height);
  if (cfg.max_wh_ratio > 0.0f && w > h * static_cast<double>(cfg.max_wh_ratio)) {
    w = h * static_cast<double>(cfg.max_wh_ratio);
  }
  if (w * h > 0.0 && w * h < static_cast<double>(cfg.min_pixels)) {
    const double ratio = std::sqrt(static_cast<double>(cfg.min_pixels) / (w * h));
    w = static_cast<double>(static_cast<int>(w * ratio));
    h = static_cast<double>(static_cast<int>(h * ratio));
  }
  int best_w = static_cast<int>(std::ceil(w / p)) * p;
  int best_h = static_cast<int>(std::ceil(h / p)) * p;
  auto calc_llm = [&](int bh, int bw, int &lh, int &lw) {
    lh = ((bh / p) + r - 1) / r;
    lw = ((bw / p) + r - 1) / r;
  };
  int n_llm_h = 0, n_llm_w = 0;
  calc_llm(best_h, best_w, n_llm_h, n_llm_w);
  if (n_llm_h * (n_llm_w + 1) + 2 > max_tok) {
    const double aspect = h / w;
    const double max_w_f = std::sqrt(static_cast<double>(max_tok - 2) / aspect + 0.25) - 0.5;
    const double max_h_f = max_w_f * aspect;
    const int cell = p * r;
    if (max_w_f < 1.0) {
      best_h = ((max_tok - 2) / 2) * cell;
      best_w = cell;
    } else if (max_h_f < 1.0) {
      best_h = cell;
      best_w = (max_tok - 3) * cell;
    } else {
      const double beta = std::min(std::floor(max_w_f) * cell / w, std::floor(max_h_f) * cell / h);
      best_h = static_cast<int>(std::floor(h * beta / p)) * p;
      best_w = static_cast<int>(std::floor(w * beta / p)) * p;
    }
    calc_llm(best_h, best_w, n_llm_h, n_llm_w);
  }
  Ds41GridPlan plan;
  plan.best_height = best_h;
  plan.best_width = best_w;
  plan.n_vit_h = best_h / p;
  plan.n_vit_w = best_w / p;
  plan.n_llm_h = n_llm_h;
  plan.n_llm_w = n_llm_w;
  return plan;
}

void preprocess_ds41_image(const util::Image &img, const Ds41VisionConfig &cfg,
                           std::vector<float> &patches_f32, Ds41GridPlan &plan) {
  if (img.w <= 0 || img.h <= 0 || img.rgb.size() < static_cast<size_t>(img.w) * img.h * 3)
    vfail("invalid input image");
  plan = plan_ds41_image_grid(img.w, img.h, cfg);
  const int p = cfg.patch_size;
  const int bw = plan.best_width;
  const int bh = plan.best_height;

  util::Image canvas;
  canvas.w = bw;
  canvas.h = bh;
  if (cfg.max_wh_ratio > 0.0f && static_cast<double>(img.w) >= static_cast<double>(cfg.max_wh_ratio) * img.h) {
    model::resize_bicubic_u8(img, bw, bh, canvas);
  } else {
    // Exact PIL ImageOps.pad(image, (bw, bh), color=(127, 127, 127))
    const double scale = std::min(static_cast<double>(bw) / img.w, static_cast<double>(bh) / img.h);
    const int nw = std::max(1, std::min(bw, static_cast<int>(std::llround(img.w * scale))));
    const int nh = std::max(1, std::min(bh, static_cast<int>(std::llround(img.h * scale))));
    util::Image resized;
    if (nw == img.w && nh == img.h) {
      resized = img;
    } else {
      model::resize_bicubic_u8(img, nw, nh, resized);
    }
    canvas.rgb.assign(static_cast<size_t>(bw) * bh * 3, uint8_t(127));
    const int x0 = (bw - nw) / 2;
    const int y0 = (bh - nh) / 2;
    for (int y = 0; y < nh; ++y) {
      std::memcpy(canvas.rgb.data() + (static_cast<size_t>(y0 + y) * bw + x0) * 3,
                  resized.rgb.data() + static_cast<size_t>(y) * nw * 3,
                  static_cast<size_t>(nw) * 3);
    }
  }

  // Normalize ((x / 255.0) - 0.5) / 0.5 -> patchify [n_vit_h * n_vit_w, 3, p, p]
  const int pd = 3 * p * p;
  patches_f32.resize(static_cast<size_t>(plan.vit_patches()) * pd);
  for (int ph = 0; ph < plan.n_vit_h; ++ph) {
    for (int pw = 0; pw < plan.n_vit_w; ++pw) {
      float *dst = patches_f32.data() + (static_cast<size_t>(ph) * plan.n_vit_w + pw) * pd;
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < p; ++dy) {
          const int y = ph * p + dy;
          for (int dx = 0; dx < p; ++dx) {
            const int x = pw * p + dx;
            const uint8_t px = canvas.rgb[(static_cast<size_t>(y) * bw + x) * 3 + c];
            const float norm = (static_cast<float>(px) / 255.0f - 0.5f) / 0.5f;
            dst[(c * p + dy) * p + dx] = norm;
          }
        }
      }
    }
  }
}

void build_ds41_rope_2d(int n_vit_h, int n_vit_w, int hd, float rope_theta,
                        std::vector<float> &cos_v, std::vector<float> &sin_v) {
  const int rope_dim = hd / 2;       // 32
  const int axis_freqs = rope_dim / 2;  // 16
  std::vector<double> inv_freq(static_cast<size_t>(axis_freqs));
  for (int i = 0; i < axis_freqs; ++i) {
    inv_freq[static_cast<size_t>(i)] = 1.0 / std::pow(static_cast<double>(rope_theta),
                                                      static_cast<double>(2 * i) / static_cast<double>(rope_dim));
  }
  const size_t n_patches = static_cast<size_t>(n_vit_h) * static_cast<size_t>(n_vit_w);
  cos_v.resize(n_patches * rope_dim);
  sin_v.resize(n_patches * rope_dim);
  for (int r = 0; r < n_vit_h; ++r) {
    for (int c = 0; c < n_vit_w; ++c) {
      const size_t idx = (static_cast<size_t>(r) * n_vit_w + c) * rope_dim;
      for (int i = 0; i < axis_freqs; ++i) {
        const double fh = static_cast<double>(r) * inv_freq[static_cast<size_t>(i)];
        const double fw = static_cast<double>(c) * inv_freq[static_cast<size_t>(i)];
        cos_v[idx + i] = static_cast<float>(std::cos(fh));
        sin_v[idx + i] = static_cast<float>(std::sin(fh));
        cos_v[idx + axis_freqs + i] = static_cast<float>(std::cos(fw));
        sin_v[idx + axis_freqs + i] = static_cast<float>(std::sin(fw));
      }
    }
  }
}

void unfold_ds41_3x3_f32(const float *in_vit, int n_vit_h, int n_vit_w, int hidden, int r,
                         std::vector<float> &out, int &n_llm_h, int &n_llm_w) {
  n_llm_h = (n_vit_h + r - 1) / r;
  n_llm_w = (n_vit_w + r - 1) / r;
  const int rr = r * r;
  const int out_dim = hidden * rr;
  out.assign(static_cast<size_t>(n_llm_h) * n_llm_w * out_dim, 0.0f);
  for (int oh = 0; oh < n_llm_h; ++oh) {
    for (int ow = 0; ow < n_llm_w; ++ow) {
      float *dst = out.data() + (static_cast<size_t>(oh) * n_llm_w + ow) * out_dim;
      for (int dr = 0; dr < r; ++dr) {
        const int ih = oh * r + dr;
        if (ih >= n_vit_h) continue;
        for (int dc = 0; dc < r; ++dc) {
          const int iw = ow * r + dc;
          if (iw >= n_vit_w) continue;
          const float *src = in_vit + (static_cast<size_t>(ih) * n_vit_w + iw) * hidden;
          const int sub = dr * r + dc;
          for (int c = 0; c < hidden; ++c) {
            dst[c * rr + sub] = src[c];
          }
        }
      }
    }
  }
}

// ---- DeepSeekV41VisionEncoder::Impl ---------------------------------------------------------------------------------

struct DeepSeekV41VisionEncoder::Impl {
  Ds41VisionConfig cfg;
  Ds41VisionStats stats;
  sycl::queue *gpu_q = nullptr;
  int threads = 16;
  std::mutex enc_mu;

  // Patch embed (kept BF16 on GPU / FP32 on CPU)
  bf16 *d_pe_w = nullptr;
  bf16 *d_pe_b = nullptr;
  std::vector<float> h_pe_w;
  std::vector<float> h_pe_b;

  // 32 ViT blocks
  std::vector<BlockWeights> blocks;

  // Final ViT RMSNorm
  bf16 *d_norm = nullptr;
  std::vector<float> h_norm;

  // Optional Aligner (w1: 9216 -> 5120, w2: 5120 -> 5120)
  Q8Linear aln_w1;
  Q8Linear aln_w2;
  std::vector<uint16_t> tok_start;
  std::vector<uint16_t> tok_newline;
  std::vector<uint16_t> tok_end;

  // Owned GPU allocations for clean RAII teardown
  std::vector<void *> gpu_ptrs;
  // Persistent reusable GPU scratch (resized on demand)
  float *d_scale = nullptr;
  bf16 *d_wtmp = nullptr;
  size_t wtmp_elems = 0;

  // Dynamic per-sequence GPU scratch
  size_t sc_seq_cap = 0;
  float *d_patches_f32 = nullptr;
  bf16 *d_patches_bf16 = nullptr;
  float *d_x_res = nullptr;  // FP32 residual stream (eliminates 64x BF16 residual rounding across 32 ViT blocks)
  bf16 *d_x = nullptr;
  bf16 *d_xn = nullptr;
  bf16 *d_qkv = nullptr;
  bf16 *d_attn_o = nullptr;
  bf16 *d_mlp_up = nullptr;
  bf16 *d_mlp_act = nullptr;
  float *d_cos = nullptr;
  float *d_sin = nullptr;
  std::vector<float> h_cos_buf;
  std::vector<float> h_sin_buf;
  // Aligner dynamic GPU scratch
  size_t sc_aln_cap = 0;
  bf16 *d_unfold = nullptr;
  bf16 *d_aln_h = nullptr;
  bf16 *d_aln_o = nullptr;

  template <typename T>
  T *alloc_gpu(size_t count) {
    T *p = sycl::malloc_device<T>(count, *gpu_q);
    if (!p) vfail("sycl::malloc_device failed (" + std::to_string(count * sizeof(T)) + " bytes)");
    gpu_ptrs.push_back(p);
    stats.gpu_bytes += count * sizeof(T);
    return p;
  }

  size_t dyn_seq_bytes = 0;
  size_t dyn_aln_bytes = 0;

  void free_seq_scratch() {
    auto fre = [&](auto *&p) {
      if (p) {
        sycl::free(p, *gpu_q);
        p = nullptr;
      }
    };
    fre(d_patches_f32);
    fre(d_patches_bf16);
    fre(d_x_res);
    fre(d_x);
    fre(d_xn);
    fre(d_qkv);
    fre(d_attn_o);
    fre(d_mlp_up);
    fre(d_mlp_act);
    fre(d_cos);
    fre(d_sin);
    if (stats.gpu_bytes >= dyn_seq_bytes) stats.gpu_bytes -= dyn_seq_bytes;
    dyn_seq_bytes = 0;
    sc_seq_cap = 0;
  }

  void free_aln_scratch() {
    auto fre = [&](auto *&p) {
      if (p) {
        sycl::free(p, *gpu_q);
        p = nullptr;
      }
    };
    fre(d_unfold);
    fre(d_aln_h);
    fre(d_aln_o);
    if (stats.gpu_bytes >= dyn_aln_bytes) stats.gpu_bytes -= dyn_aln_bytes;
    dyn_aln_bytes = 0;
    sc_aln_cap = 0;
  }

  void free_dyn_scratch() {
    free_seq_scratch();
    free_aln_scratch();
  }

  void ensure_seq_scratch(size_t seq) {
    if (seq <= sc_seq_cap) return;
    gpu_q->wait();
    free_seq_scratch();
    auto m_f = [&](size_t n) {
      float *p = sycl::malloc_device<float>(n, *gpu_q);
      if (!p) vfail("scratch malloc_device<float> failed");
      dyn_seq_bytes += n * sizeof(float);
      stats.gpu_bytes += n * sizeof(float);
      return p;
    };
    auto m_b = [&](size_t n) {
      bf16 *p = sycl::malloc_device<bf16>(n, *gpu_q);
      if (!p) vfail("scratch malloc_device<bf16> failed");
      dyn_seq_bytes += n * sizeof(bf16);
      stats.gpu_bytes += n * sizeof(bf16);
      return p;
    };
    const size_t H = static_cast<size_t>(cfg.hidden);
    const size_t I = static_cast<size_t>(cfg.intermediate);
    const size_t PD = static_cast<size_t>(cfg.patch_dim());
    const size_t RD = static_cast<size_t>(cfg.head_dim() / 2);
    try {
      d_patches_f32 = m_f(seq * PD);
      d_patches_bf16 = m_b(seq * PD);
      d_x_res = m_f(seq * H);
      d_x = m_b(seq * H);
      d_xn = m_b(seq * H);
      d_qkv = m_b(seq * 3 * H);
      d_attn_o = m_b(seq * H);
      d_mlp_up = m_b(seq * 2 * I);
      d_mlp_act = m_b(seq * I);
      d_cos = m_f(seq * RD);
      d_sin = m_f(seq * RD);
      sc_seq_cap = seq;
    } catch (...) {
      free_seq_scratch();
      throw;
    }
  }

  void ensure_aln_scratch(size_t n_tok) {
    if (n_tok <= sc_aln_cap) return;
    gpu_q->wait();
    free_aln_scratch();
    auto m_b = [&](size_t n) {
      bf16 *p = sycl::malloc_device<bf16>(n, *gpu_q);
      if (!p) vfail("aligner scratch malloc_device<bf16> failed");
      dyn_aln_bytes += n * sizeof(bf16);
      stats.gpu_bytes += n * sizeof(bf16);
      return p;
    };
    try {
      d_unfold = m_b(n_tok * static_cast<size_t>(cfg.aligner_in_dim()));
      d_aln_h = m_b(n_tok * static_cast<size_t>(cfg.aligner_dim));
      d_aln_o = m_b(n_tok * static_cast<size_t>(cfg.aligner_dim));
      sc_aln_cap = n_tok;
    } catch (...) {
      free_aln_scratch();
      throw;
    }
  }

  ~Impl() {
    if (gpu_q) {
      try {
        gpu_q->wait();
      } catch (...) {
      }
      free_dyn_scratch();
      for (void *p : gpu_ptrs) {
        if (p) sycl::free(p, *gpu_q);
      }
      gpu_ptrs.clear();
    }
  }

  static void read_tensor_bytes(const model::Checkpoint &ckpt, std::vector<std::ifstream> &shard_files,
                                const model::TensorInfo &ti, void *dst) {
    if (ti.shard >= shard_files.size()) vfail("bad shard index for " + ti.name);
    auto &ifs = shard_files[ti.shard];
    if (!ifs.is_open()) {
      ifs.open(ckpt.shards()[ti.shard].path, std::ios::binary);
      if (!ifs) vfail("failed to open shard " + ckpt.shards()[ti.shard].path);
    }
    ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
    ifs.read(static_cast<char *>(dst), static_cast<std::streamsize>(ti.bytes));
    if (!ifs) vfail("failed to read tensor " + ti.name);
  }

  void load_bf16_vec(const model::Checkpoint &ckpt, std::vector<std::ifstream> &shard_files,
                     const std::string &name, size_t expected_elems, bf16 *&d_dst,
                     std::vector<float> &h_dst, std::vector<uint16_t> *raw_u16 = nullptr) {
    const auto *ti = ckpt.find(name);
    if (!ti) vfail("missing tensor: " + name);
    std::vector<uint8_t> buf(ti->bytes);
    read_tensor_bytes(ckpt, shard_files, *ti, buf.data());
    if (ti->dtype == model::DType::bf16) {
      if (buf.size() != expected_elems * 2) vfail("bad byte size for BF16 tensor " + name);
      if (raw_u16) {
        raw_u16->resize(expected_elems);
        std::memcpy(raw_u16->data(), buf.data(), buf.size());
      }
      if (!stats.cpu_offload && gpu_q) {
        d_dst = alloc_gpu<bf16>(expected_elems);
        gpu_q->memcpy(d_dst, buf.data(), buf.size()).wait();
      } else if (!raw_u16) {
        h_dst.resize(expected_elems);
        const auto *u = reinterpret_cast<const uint16_t *>(buf.data());
        for (size_t i = 0; i < expected_elems; ++i) h_dst[i] = bf16_bits_to_f32(u[i]);
        stats.host_bytes += expected_elems * sizeof(float);
      }
    } else if (ti->dtype == model::DType::f32) {
      if (buf.size() != expected_elems * 4) vfail("bad byte size for F32 tensor " + name);
      const auto *f = reinterpret_cast<const float *>(buf.data());
      std::vector<uint16_t> b16(expected_elems);
      for (size_t i = 0; i < expected_elems; ++i) b16[i] = f32_to_bf16_bits(f[i]);
      if (raw_u16) *raw_u16 = b16;
      if (!stats.cpu_offload && gpu_q) {
        d_dst = alloc_gpu<bf16>(expected_elems);
        gpu_q->memcpy(d_dst, b16.data(), expected_elems * 2).wait();
      } else if (!raw_u16) {
        h_dst.assign(f, f + expected_elems);
        stats.host_bytes += expected_elems * sizeof(float);
      }
    } else {
      vfail("unexpected dtype for " + name);
    }
    ++stats.bf16_tensors;
  }

  void load_q8_linear(const model::Checkpoint &ckpt, std::vector<std::ifstream> &shard_files,
                      const std::string &prefix, int n, int k, bool with_bias, Q8Linear &out) {
    out.n = n;
    out.k = k;
    const std::string qname = prefix + ".weight.q8";
    const std::string sname = prefix + ".weight.scale";
    const auto *tq = ckpt.find(qname);
    const auto *ts = ckpt.find(sname);
    if (!tq || !ts) vfail("missing Q8 weight/scale: " + prefix);
    const size_t nq = static_cast<size_t>(n) * k;
    const size_t ns = static_cast<size_t>(n) * (k / cfg.group);
    if (tq->bytes != nq || ts->bytes != ns * sizeof(float))
      vfail("shape/size mismatch for " + prefix);

    std::vector<int8_t> hq(nq);
    std::vector<float> hs(ns);
    read_tensor_bytes(ckpt, shard_files, *tq, hq.data());
    read_tensor_bytes(ckpt, shard_files, *ts, hs.data());

    if (!stats.cpu_offload && gpu_q) {
      out.d_q8 = alloc_gpu<int8_t>(nq);
      out.d_sc = alloc_gpu<float>(ns);
      gpu_q->memcpy(out.d_q8, hq.data(), nq);
      gpu_q->memcpy(out.d_sc, hs.data(), ns * sizeof(float));
      gpu_q->wait();
    } else {
      out.h_q8 = std::move(hq);
      out.h_sc = std::move(hs);
      stats.host_bytes += nq + ns * sizeof(float);
    }
    ++stats.q8_modules;

    if (with_bias) {
      load_bf16_vec(ckpt, shard_files, prefix + ".bias", static_cast<size_t>(n), out.d_bias, out.h_bias);
    }
  }

  void load(const std::string &pack_dir) {
    const auto t0 = std::chrono::steady_clock::now();
    fs::path dir(pack_dir);
    if (fs::is_regular_file(dir)) dir = dir.parent_path();
    cfg = load_ds41_vision_config((dir / "config.json").string());
    stats.has_aligner = cfg.has_aligner;
    stats.layers = cfg.layers;

    model::Checkpoint ckpt = model::Checkpoint::open(dir.string());
    std::vector<std::ifstream> shard_files(ckpt.shards().size());

    // Patch embed
    load_bf16_vec(ckpt, shard_files, "vision.patch_embed.proj.weight",
                  static_cast<size_t>(cfg.hidden) * cfg.patch_dim(), d_pe_w, h_pe_w);
    load_bf16_vec(ckpt, shard_files, "vision.patch_embed.proj.bias",
                  static_cast<size_t>(cfg.hidden), d_pe_b, h_pe_b);

    // 32 ViT blocks
    blocks.resize(static_cast<size_t>(cfg.layers));
    for (int l = 0; l < cfg.layers; ++l) {
      const std::string bp = "vision.blocks." + std::to_string(l);
      auto &b = blocks[static_cast<size_t>(l)];
      load_bf16_vec(ckpt, shard_files, bp + ".norm1.weight", static_cast<size_t>(cfg.hidden), b.d_norm1, b.h_norm1);
      load_bf16_vec(ckpt, shard_files, bp + ".norm2.weight", static_cast<size_t>(cfg.hidden), b.d_norm2, b.h_norm2);
      load_q8_linear(ckpt, shard_files, bp + ".attn.wqkv", 3 * cfg.hidden, cfg.hidden, true, b.wqkv);
      load_q8_linear(ckpt, shard_files, bp + ".attn.wo", cfg.hidden, cfg.hidden, true, b.wo);
      load_q8_linear(ckpt, shard_files, bp + ".mlp.w1", 2 * cfg.intermediate, cfg.hidden, false, b.mlp_w1);
      load_q8_linear(ckpt, shard_files, bp + ".mlp.w2", cfg.hidden, cfg.intermediate, false, b.mlp_w2);
    }

    // Final ViT norm
    load_bf16_vec(ckpt, shard_files, "vision.norm.weight", static_cast<size_t>(cfg.hidden), d_norm, h_norm);

    // Optional Aligner + special embeddings
    if (cfg.has_aligner) {
      load_q8_linear(ckpt, shard_files, "aligner.w1", cfg.aligner_dim, cfg.aligner_in_dim(), true, aln_w1);
      load_q8_linear(ckpt, shard_files, "aligner.w2", cfg.aligner_dim, cfg.aligner_dim, true, aln_w2);
      auto load_tok = [&](const std::string &nm, std::vector<uint16_t> &dst) {
        const auto *ti = ckpt.find(nm);
        if (!ti) vfail("missing aligner special token: " + nm);
        const size_t expect = static_cast<size_t>(cfg.aligner_dim);
        std::vector<uint8_t> raw(ti->bytes);
        read_tensor_bytes(ckpt, shard_files, *ti, raw.data());
        dst.resize(expect);
        if (ti->dtype == model::DType::bf16) {
          if (raw.size() != expect * 2) vfail("bad byte size for BF16 token " + nm);
          std::memcpy(dst.data(), raw.data(), raw.size());
        } else if (ti->dtype == model::DType::f32) {
          if (raw.size() != expect * 4) vfail("bad byte size for F32 token " + nm);
          const auto *f = reinterpret_cast<const float *>(raw.data());
          for (size_t i = 0; i < expect; ++i) dst[i] = f32_to_bf16_bits(f[i]);
        } else {
          vfail("unexpected dtype for aligner special token " + nm);
        }
        stats.host_bytes += expect * sizeof(uint16_t);
        ++stats.bf16_tensors;
      };
      load_tok("image_start", tok_start);
      load_tok("image_newline", tok_newline);
      load_tok("image_end", tok_end);
    }

    if (!stats.cpu_offload && gpu_q) {
      d_scale = alloc_gpu<float>(1);
      const float sc = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim()));
      gpu_q->memcpy(d_scale, &sc, sizeof(float));
      wtmp_elems = static_cast<size_t>(2 * cfg.intermediate) * cfg.hidden;  // 5632 * 1024
      if (cfg.has_aligner) {
        wtmp_elems = std::max(wtmp_elems, static_cast<size_t>(cfg.aligner_dim) * cfg.aligner_in_dim());
      }
      d_wtmp = alloc_gpu<bf16>(wtmp_elems);
      gpu_q->wait();
    }

    stats.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  void run_vit_gpu(const float *patches_f32, int n_vit_h, int n_vit_w) {
    const int seq = n_vit_h * n_vit_w;
    // Pad GEMM row counts to multiples of 16 (optimal Xe2 XMX tiles + avoids odd-row oneDNN/NEO crashes).
    // Row-wise matmuls are independent across rows; RMSNorm, RoPE, SDPA, SwiGLU, residual adds, and readback use exact seq.
    const int seq_pad = (seq + 15) & ~15;
    const int H = cfg.hidden;
    const int I = cfg.intermediate;
    const int PD = cfg.patch_dim();
    ensure_seq_scratch(static_cast<size_t>(seq_pad));

    build_ds41_rope_2d(n_vit_h, n_vit_w, cfg.head_dim(), cfg.rope_theta, h_cos_buf, h_sin_buf);

    gpu_q->memcpy(d_patches_f32, patches_f32, static_cast<size_t>(seq) * PD * sizeof(float));
    gpu_q->memcpy(d_cos, h_cos_buf.data(), h_cos_buf.size() * sizeof(float));
    gpu_q->memcpy(d_sin, h_sin_buf.data(), h_sin_buf.size() * sizeof(float));
    gpu_f32_to_bf16(*gpu_q, static_cast<size_t>(seq) * PD, d_patches_f32, d_patches_bf16);
    if (seq_pad > seq) {
      const size_t pad = static_cast<size_t>(seq_pad - seq);
      gpu_q->memset(d_patches_bf16 + static_cast<size_t>(seq) * PD, 0, pad * PD * sizeof(bf16));
      gpu_q->memset(d_x_res + static_cast<size_t>(seq) * H, 0, pad * H * sizeof(float));
      gpu_q->memset(d_xn + static_cast<size_t>(seq) * H, 0, pad * H * sizeof(bf16));
      gpu_q->memset(d_attn_o + static_cast<size_t>(seq) * H, 0, pad * H * sizeof(bf16));
      gpu_q->memset(d_mlp_act + static_cast<size_t>(seq) * I, 0, pad * I * sizeof(bf16));
    }

    // Patch embed: [seq_pad, 588] -> [seq_pad, 1024] BF16 -> promote to FP32 residual stream d_x_res
    kernels::vit_linear(*gpu_q, seq_pad, H, PD, d_patches_bf16, PD, d_pe_w, d_pe_b,
                        kernels::VitAct::none, nullptr, d_x, H);
    gpu_bf16_to_f32(*gpu_q, static_cast<size_t>(seq) * H, d_x, d_x_res);

    // 32 transformer blocks (FP32 residual stream d_x_res; BF16 XMX sublayers)
    for (int l = 0; l < cfg.layers; ++l) {
      const auto &b = blocks[static_cast<size_t>(l)];
      // 1. Attention sublayer
      gpu_rmsnorm_f32_to_bf16(*gpu_q, seq, H, d_x_res, b.d_norm1, cfg.rms_norm_eps, d_xn);
      gpu_dequant_s8_to_bf16(*gpu_q, 3 * H, H, cfg.group, b.wqkv.d_q8, b.wqkv.d_sc, d_wtmp);
      kernels::vit_linear(*gpu_q, seq_pad, 3 * H, H, d_xn, H, d_wtmp, b.wqkv.d_bias,
                          kernels::VitAct::none, nullptr, d_qkv, 3 * H);
      kernels::vit_rope(*gpu_q, seq, cfg.heads, cfg.head_dim(), d_cos, d_sin, d_qkv);
      kernels::vit_attention(*gpu_q, seq, cfg.heads, cfg.head_dim(), d_qkv, d_scale, d_attn_o);
      gpu_dequant_s8_to_bf16(*gpu_q, H, H, cfg.group, b.wo.d_q8, b.wo.d_sc, d_wtmp);
      kernels::vit_linear(*gpu_q, seq_pad, H, H, d_attn_o, H, d_wtmp, b.wo.d_bias,
                          kernels::VitAct::none, nullptr, d_x, H);
      gpu_add_bf16_to_f32(*gpu_q, static_cast<size_t>(seq) * H, d_x_res, d_x);

      // 2. SwiGLU MLP sublayer
      gpu_rmsnorm_f32_to_bf16(*gpu_q, seq, H, d_x_res, b.d_norm2, cfg.rms_norm_eps, d_xn);
      gpu_dequant_s8_to_bf16(*gpu_q, 2 * I, H, cfg.group, b.mlp_w1.d_q8, b.mlp_w1.d_sc, d_wtmp);
      kernels::vit_linear(*gpu_q, seq_pad, 2 * I, H, d_xn, H, d_wtmp, nullptr,
                          kernels::VitAct::none, nullptr, d_mlp_up, 2 * I);
      gpu_swiglu_bf16(*gpu_q, seq, I, d_mlp_up, d_mlp_act);
      gpu_dequant_s8_to_bf16(*gpu_q, H, I, cfg.group, b.mlp_w2.d_q8, b.mlp_w2.d_sc, d_wtmp);
      kernels::vit_linear(*gpu_q, seq_pad, H, I, d_mlp_act, I, d_wtmp, nullptr,
                          kernels::VitAct::none, nullptr, d_x, H);
      gpu_add_bf16_to_f32(*gpu_q, static_cast<size_t>(seq) * H, d_x_res, d_x);
    }

    // Final ViT RMSNorm: FP32 d_x_res -> BF16 d_xn
    gpu_rmsnorm_f32_to_bf16(*gpu_q, seq, H, d_x_res, d_norm, cfg.rms_norm_eps, d_xn);
  }

  void run_vit_cpu(const float *patches_f32, int n_vit_h, int n_vit_w, std::vector<float> &out_f32) {
    const int seq = n_vit_h * n_vit_w;
    const int H = cfg.hidden;
    const int I = cfg.intermediate;
    const int PD = cfg.patch_dim();

    std::vector<float> h_cos, h_sin;
    build_ds41_rope_2d(n_vit_h, n_vit_w, cfg.head_dim(), cfg.rope_theta, h_cos, h_sin);

    std::vector<float> x(static_cast<size_t>(seq) * H);
    std::vector<float> xn(static_cast<size_t>(seq) * H);
    std::vector<float> qkv(static_cast<size_t>(seq) * 3 * H);
    std::vector<float> attn_o(static_cast<size_t>(seq) * H);
    std::vector<float> mlp_up(static_cast<size_t>(seq) * 2 * I);
    std::vector<float> mlp_act(static_cast<size_t>(seq) * I);
    const size_t max_w = std::max(static_cast<size_t>(2 * I) * H,
                                  cfg.has_aligner ? static_cast<size_t>(cfg.aligner_dim) * cfg.aligner_in_dim() : 0u);
    std::vector<float> wtmp(max_w);

    // Patch embed
    kernels::vit_linear_cpu(seq, H, PD, patches_f32, PD, h_pe_w.data(), h_pe_b.data(),
                            kernels::VitAct::none, nullptr, x.data(), H);

    for (int l = 0; l < cfg.layers; ++l) {
      const auto &b = blocks[static_cast<size_t>(l)];
      // 1. Attention
      cpu_rmsnorm_f32(seq, H, x.data(), b.h_norm1.data(), cfg.rms_norm_eps, xn.data(), threads);
      cpu_dequant_s8_to_f32(3 * H, H, cfg.group, b.wqkv.h_q8.data(), b.wqkv.h_sc.data(), wtmp.data(), threads);
      kernels::vit_linear_cpu(seq, 3 * H, H, xn.data(), H, wtmp.data(), b.wqkv.h_bias.data(),
                              kernels::VitAct::none, nullptr, qkv.data(), 3 * H);
      cpu_rope_2d_qkv_f32(seq, cfg.heads, cfg.head_dim(), h_cos.data(), h_sin.data(), qkv.data(), threads);
      cpu_sdpa_f32(seq, cfg.heads, cfg.head_dim(), qkv.data(), attn_o.data(), threads);
      cpu_dequant_s8_to_f32(H, H, cfg.group, b.wo.h_q8.data(), b.wo.h_sc.data(), wtmp.data(), threads);
      kernels::vit_linear_cpu(seq, H, H, attn_o.data(), H, wtmp.data(), b.wo.h_bias.data(),
                              kernels::VitAct::none, x.data(), x.data(), H);

      // 2. SwiGLU MLP
      cpu_rmsnorm_f32(seq, H, x.data(), b.h_norm2.data(), cfg.rms_norm_eps, xn.data(), threads);
      cpu_dequant_s8_to_f32(2 * I, H, cfg.group, b.mlp_w1.h_q8.data(), b.mlp_w1.h_sc.data(), wtmp.data(), threads);
      kernels::vit_linear_cpu(seq, 2 * I, H, xn.data(), H, wtmp.data(), nullptr,
                              kernels::VitAct::none, nullptr, mlp_up.data(), 2 * I);
      cpu_swiglu_f32(seq, I, mlp_up.data(), mlp_act.data(), threads);
      cpu_dequant_s8_to_f32(H, I, cfg.group, b.mlp_w2.h_q8.data(), b.mlp_w2.h_sc.data(), wtmp.data(), threads);
      kernels::vit_linear_cpu(seq, H, I, mlp_act.data(), I, wtmp.data(), nullptr,
                              kernels::VitAct::none, x.data(), x.data(), H);
    }

    out_f32.resize(static_cast<size_t>(seq) * H);
    cpu_rmsnorm_f32(seq, H, x.data(), h_norm.data(), cfg.rms_norm_eps, out_f32.data(), threads);
  }
};

// ---- Public DeepSeekV41VisionEncoder Methods ------------------------------------------------------------------------

DeepSeekV41VisionEncoder::DeepSeekV41VisionEncoder(sycl::queue *gpu_q, const std::string &pack_dir,
                                                   bool cpu_offload, int threads)
    : impl_(std::make_unique<Impl>()) {
  impl_->stats.cpu_offload = cpu_offload || (gpu_q == nullptr);
  impl_->gpu_q = impl_->stats.cpu_offload ? nullptr : gpu_q;
  impl_->threads = std::max(1, threads);
  impl_->load(pack_dir);
}

DeepSeekV41VisionEncoder::~DeepSeekV41VisionEncoder() = default;

const Ds41VisionConfig &DeepSeekV41VisionEncoder::config() const { return impl_->cfg; }
const Ds41VisionStats &DeepSeekV41VisionEncoder::stats() const { return impl_->stats; }
const std::vector<uint16_t> &DeepSeekV41VisionEncoder::image_start() const { return impl_->tok_start; }
const std::vector<uint16_t> &DeepSeekV41VisionEncoder::image_newline() const { return impl_->tok_newline; }
const std::vector<uint16_t> &DeepSeekV41VisionEncoder::image_end() const { return impl_->tok_end; }

bool DeepSeekV41VisionEncoder::encode_vit_patches(const float *patches_f32, int n_vit_h, int n_vit_w,
                                                  std::vector<uint16_t> &out_bf16, double &encode_ms,
                                                  std::string &err) {
  std::lock_guard<std::mutex> lk(impl_->enc_mu);
  try {
    if (!patches_f32 || n_vit_h <= 0 || n_vit_w <= 0) {
      err = "invalid patch dimensions";
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const size_t n_elems = static_cast<size_t>(n_vit_h) * n_vit_w * impl_->cfg.hidden;
    out_bf16.resize(n_elems);
    if (!impl_->stats.cpu_offload && impl_->gpu_q) {
      impl_->run_vit_gpu(patches_f32, n_vit_h, n_vit_w);
      impl_->gpu_q->memcpy(out_bf16.data(), impl_->d_xn, n_elems * sizeof(uint16_t)).wait();
    } else {
      std::vector<float> f_out;
      impl_->run_vit_cpu(patches_f32, n_vit_h, n_vit_w, f_out);
      for (size_t i = 0; i < n_elems; ++i) out_bf16[i] = f32_to_bf16_bits(f_out[i]);
    }
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

bool DeepSeekV41VisionEncoder::encode_vit(const util::Image &img, std::vector<uint16_t> &out_bf16,
                                          int &n_vit_h, int &n_vit_w, double &encode_ms, std::string &err) {
  try {
    std::vector<float> patches;
    Ds41GridPlan plan;
    preprocess_ds41_image(img, impl_->cfg, patches, plan);
    n_vit_h = plan.n_vit_h;
    n_vit_w = plan.n_vit_w;
    return encode_vit_patches(patches.data(), n_vit_h, n_vit_w, out_bf16, encode_ms, err);
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

bool DeepSeekV41VisionEncoder::encode_aligned_patches(const float *patches_f32, int n_vit_h, int n_vit_w,
                                                      std::vector<uint16_t> &out_bf16, int &n_llm_h, int &n_llm_w,
                                                      double &encode_ms, std::string &err) {
  std::lock_guard<std::mutex> lk(impl_->enc_mu);
  try {
    if (!impl_->cfg.has_aligner) {
      err = "aligner weights not present in this vit-only pack";
      return false;
    }
    if (!patches_f32 || n_vit_h <= 0 || n_vit_w <= 0) {
      err = "invalid patch dimensions";
      return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int r = impl_->cfg.downsample_ratio;
    n_llm_h = (n_vit_h + r - 1) / r;
    n_llm_w = (n_vit_w + r - 1) / r;
    const int n_tok = n_llm_h * n_llm_w;
    const int in_d = impl_->cfg.aligner_in_dim();
    const int out_d = impl_->cfg.aligner_dim;
    const size_t out_elems = static_cast<size_t>(n_tok) * out_d;
    out_bf16.resize(out_elems);

    if (!impl_->stats.cpu_offload && impl_->gpu_q) {
      const int n_tok_pad = (n_tok + 15) & ~15;
      impl_->run_vit_gpu(patches_f32, n_vit_h, n_vit_w);
      impl_->ensure_aln_scratch(static_cast<size_t>(n_tok_pad));
      gpu_unfold_3x3_bf16(*impl_->gpu_q, impl_->d_xn, n_vit_h, n_vit_w, impl_->cfg.hidden, r,
                          impl_->d_unfold, n_llm_h, n_llm_w);
      if (n_tok_pad > n_tok) {
        impl_->gpu_q->memset(impl_->d_unfold + static_cast<size_t>(n_tok) * in_d, 0,
                             static_cast<size_t>(n_tok_pad - n_tok) * in_d * sizeof(bf16));
      }
      gpu_dequant_s8_to_bf16(*impl_->gpu_q, out_d, in_d, impl_->cfg.group,
                             impl_->aln_w1.d_q8, impl_->aln_w1.d_sc, impl_->d_wtmp);
      kernels::vit_linear(*impl_->gpu_q, n_tok_pad, out_d, in_d, impl_->d_unfold, in_d,
                          impl_->d_wtmp, impl_->aln_w1.d_bias, kernels::VitAct::gelu_erf,
                          nullptr, impl_->d_aln_h, out_d);
      gpu_dequant_s8_to_bf16(*impl_->gpu_q, out_d, out_d, impl_->cfg.group,
                             impl_->aln_w2.d_q8, impl_->aln_w2.d_sc, impl_->d_wtmp);
      kernels::vit_linear(*impl_->gpu_q, n_tok_pad, out_d, out_d, impl_->d_aln_h, out_d,
                          impl_->d_wtmp, impl_->aln_w2.d_bias, kernels::VitAct::none,
                          nullptr, impl_->d_aln_o, out_d);
      impl_->gpu_q->memcpy(out_bf16.data(), impl_->d_aln_o, out_elems * sizeof(uint16_t)).wait();
    } else {
      std::vector<float> vit_f;
      impl_->run_vit_cpu(patches_f32, n_vit_h, n_vit_w, vit_f);
      std::vector<float> unf;
      unfold_ds41_3x3_f32(vit_f.data(), n_vit_h, n_vit_w, impl_->cfg.hidden, r, unf, n_llm_h, n_llm_w);
      std::vector<float> wtmp(static_cast<size_t>(out_d) * in_d);
      std::vector<float> aln_h(static_cast<size_t>(n_tok) * out_d);
      std::vector<float> aln_o(static_cast<size_t>(n_tok) * out_d);
      cpu_dequant_s8_to_f32(out_d, in_d, impl_->cfg.group,
                            impl_->aln_w1.h_q8.data(), impl_->aln_w1.h_sc.data(), wtmp.data(), impl_->threads);
      kernels::vit_linear_cpu(n_tok, out_d, in_d, unf.data(), in_d,
                              wtmp.data(), impl_->aln_w1.h_bias.data(), kernels::VitAct::gelu_erf,
                              nullptr, aln_h.data(), out_d);
      cpu_dequant_s8_to_f32(out_d, out_d, impl_->cfg.group,
                            impl_->aln_w2.h_q8.data(), impl_->aln_w2.h_sc.data(), wtmp.data(), impl_->threads);
      kernels::vit_linear_cpu(n_tok, out_d, out_d, aln_h.data(), out_d,
                              wtmp.data(), impl_->aln_w2.h_bias.data(), kernels::VitAct::none,
                              nullptr, aln_o.data(), out_d);
      for (size_t i = 0; i < out_elems; ++i) out_bf16[i] = f32_to_bf16_bits(aln_o[i]);
    }
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

bool DeepSeekV41VisionEncoder::encode_aligned(const util::Image &img, std::vector<uint16_t> &out_bf16,
                                              int &n_llm_h, int &n_llm_w, double &encode_ms, std::string &err) {
  try {
    std::vector<float> patches;
    Ds41GridPlan plan;
    preprocess_ds41_image(img, impl_->cfg, patches, plan);
    return encode_aligned_patches(patches.data(), plan.n_vit_h, plan.n_vit_w, out_bf16, n_llm_h, n_llm_w, encode_ms, err);
  } catch (const std::exception &ex) {
    err = ex.what();
    return false;
  }
}

}  // namespace xenithium::vision
