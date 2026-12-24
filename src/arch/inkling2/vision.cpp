// SPDX-License-Identifier: Apache-2.0
// B-Line shared Inkling2 Vision Tower (23-layer ViT, 20x20 patch, 2x2 merger, 4096->2304 MLP).
// Supports --vision 1 (GPU Q8-g128, ~0.35 GiB VRAM) and --vision-cpu 1 (CPU offload, 0.000 GiB VRAM).
#include "xenithium/arch/inkling2/vision.hpp"
#include "xenithium/core/media_span.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "xenithium/kernels/encoder/vit.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/util/json.hpp"

namespace xenithium::arch::inkling2 {
namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
namespace fs = std::filesystem;

[[noreturn]] void vfail(const std::string &msg) { throw std::runtime_error("inkling2 vision: " + msg); }

Inkling2VisionConfig load_inkling2_vision_config(const std::string &path) {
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
  auto gf = [&](const char *k, float def) {
    const json::Value *v = root.get(k);
    return (v && v->is_number()) ? static_cast<float>(v->num) : def;
  };

  Inkling2VisionConfig c;
  c.hidden = gi("hidden_size", 1024);
  c.intermediate = gi("intermediate_size", 4096);
  c.heads = gi("num_attention_heads", 16);
  c.layers = gi("num_hidden_layers", 23);
  c.patch_size = gi("patch_size", 20);
  c.spatial_merge = gi("spatial_merge_size", 2);
  c.posemb_grid_size = gi("posemb_grid_size", 32);
  c.projection_hidden_dim = gi("projection_hidden_dim", 4096);
  c.text_hidden = gi("text_hidden_size", 2304);
  c.rope_theta = gf("rope_theta", 10000.0f);
  c.layer_norm_eps = gf("layer_norm_eps", 1e-5f);
  c.image_token_id = gi("image_token_id", 200054);
  c.group = gi("group", 128);

  if (c.hidden <= 0 || c.heads <= 0 || (c.hidden % c.heads) != 0 || (c.head_dim() % 4) != 0)
    vfail("invalid hidden/heads in " + path);
  if (c.spatial_merge != 2) vfail("only spatial_merge_size=2 is supported");
  if (c.group != 128 && c.group != 64 && c.group != 32) vfail("unsupported Q8 group size " + std::to_string(c.group));
  if ((c.hidden % c.group) != 0 || (c.intermediate % c.group) != 0 || (c.projection_hidden_dim % c.group) != 0)
    vfail("hidden/intermediate/projection_hidden_dim must be divisible by Q8 group size");
  return c;
}

// ---- GPU Kernels (ALL strictly power-of-2 workgroup sizes!) ---------------------------------------------------------

class InkVisDequantS8K;
class InkVisPrepClsPosK;
template <class In, class Out>
class InkVisLayerNormK;
class InkVisRopePairwiseK;
class InkVisAddScaledBf16K;
class InkVisF32ToBf16K;

void gpu_dequant_s8_to_bf16(sycl::queue &q, int n, int k, int group, const int8_t *w_s8, const float *scales,
                            bf16 *out) {
  const int ng = k / group;
  const size_t total = static_cast<size_t>(n) * k;
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<InkVisDequantS8K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t idx = it.get_global_id(0);
    if (idx >= total) return;
    const size_t row = idx / static_cast<size_t>(k);
    const size_t col = idx - row * static_cast<size_t>(k);
    const float sc = scales[row * static_cast<size_t>(ng) + col / static_cast<size_t>(group)];
    out[idx] = bf16(static_cast<float>(w_s8[idx]) * sc);
  });
}

// Builds sequence [S = P + 1, H]:
//   row 0      = bf16(class_emb + cls_pos_emb)
//   row p + 1  = bf16(patch_emb[p] + sum_{t=0..3} w4[p,t] * pos_table[idx4[p,t]])
void gpu_prep_cls_and_pos(sycl::queue &q, int P, int H, const bf16 *patch_emb, const bf16 *pos_table,
                          const int32_t *idx4, const float *w4, const float *cls_emb, const float *cls_pos,
                          bf16 *out_seq) {
  const int S = P + 1;
  const size_t total = static_cast<size_t>(S) * H;
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<InkVisPrepClsPosK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t gid = it.get_global_id(0);
    if (gid >= total) return;
    const int s = static_cast<int>(gid / static_cast<size_t>(H));
    const int d = static_cast<int>(gid - static_cast<size_t>(s) * H);
    if (s == 0) {
      out_seq[gid] = bf16(cls_emb[d] + cls_pos[d]);
      return;
    }
    const int p = s - 1;
    float pos_v = 0.0f;
    for (int t = 0; t < 4; ++t) {
      const int pi = idx4[p * 4 + t];
      pos_v += static_cast<float>(pos_table[static_cast<size_t>(pi) * H + d]) * w4[p * 4 + t];
    }
    out_seq[gid] = bf16(static_cast<float>(patch_emb[static_cast<size_t>(p) * H + d]) + pos_v);
  });
}

// Two-pass FP32 LayerNorm (power-of-2 WG 256)
template <class In, class Out>
void gpu_layernorm(sycl::queue &q, int m, int d, const In *x, const float *gamma, const float *beta, float eps,
                   Out *y) {
  constexpr int kWg = 256;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(kWg, h);
    h.parallel_for<InkVisLayerNormK<In, Out>>(
        sycl::nd_range<1>(static_cast<size_t>(m) * kWg, kWg), [=](sycl::nd_item<1> it) {
          const int row = static_cast<int>(it.get_group(0));
          const int lid = static_cast<int>(it.get_local_id(0));
          const In *xr = x + static_cast<size_t>(row) * d;
          Out *yr = y + static_cast<size_t>(row) * d;
          float sum = 0.0f;
          for (int i = lid; i < d; i += kWg) sum += static_cast<float>(xr[i]);
          sm[lid] = sum;
          sycl::group_barrier(it.get_group());
          for (int off = kWg / 2; off > 0; off >>= 1) {
            if (lid < off) sm[lid] += sm[lid + off];
            sycl::group_barrier(it.get_group());
          }
          const float mean = sm[0] / static_cast<float>(d);
          float vsum = 0.0f;
          for (int i = lid; i < d; i += kWg) {
            const float diff = static_cast<float>(xr[i]) - mean;
            vsum += diff * diff;
          }
          sm[lid] = vsum;
          sycl::group_barrier(it.get_group());
          for (int off = kWg / 2; off > 0; off >>= 1) {
            if (lid < off) sm[lid] += sm[lid + off];
            sycl::group_barrier(it.get_group());
          }
          const float rstd = sycl::rsqrt(sm[0] / static_cast<float>(d) + eps);
          for (int i = lid; i < d; i += kWg) {
            const float v = (static_cast<float>(xr[i]) - mean) * rstd * gamma[i] + beta[i];
            if constexpr (std::is_same_v<Out, float>)
              yr[i] = v;
            else
              yr[i] = bf16(v);
          }
        });
  });
}

// Pairwise interleaved 2D axial RoPE on Q and K of qkv [S, 3, heads, hd] (power-of-2 WG 128)
void gpu_inkling_rope_pairwise(sycl::queue &q, int S, int heads, int hd, const float *cos_v, const float *sin_v,
                               bf16 *qkv) {
  const int half = hd / 2;
  const int H = heads * hd;
  const size_t total = static_cast<size_t>(S) * 2 * heads * half;  // 2 for Q and K
  constexpr size_t kWg = 128;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<InkVisRopePairwiseK>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t idx = it.get_global_id(0);
    if (idx >= total) return;
    const int k = static_cast<int>(idx % static_cast<size_t>(half));
    const size_t rem0 = idx / static_cast<size_t>(half);
    const int h = static_cast<int>(rem0 % static_cast<size_t>(heads));
    const size_t rem1 = rem0 / static_cast<size_t>(heads);
    const int qk = static_cast<int>(rem1 & 1u);
    const int s = static_cast<int>(rem1 >> 1);
    const float c = cos_v[static_cast<size_t>(s) * half + k];
    const float sn = sin_v[static_cast<size_t>(s) * half + k];
    bf16 *p = qkv + (static_cast<size_t>(s) * 3 + qk) * H + h * hd + 2 * k;
    const float x0 = static_cast<float>(p[0]);
    const float x1 = static_cast<float>(p[1]);
    p[0] = bf16(x0 * c - x1 * sn);
    p[1] = bf16(x1 * c + x0 * sn);
  });
}

// Residual LayerScale update: x_res[s, d] += gamma[d] * float(upd[s, d]) (power-of-2 WG 256)
void gpu_add_scaled_bf16_to_f32(sycl::queue &q, int S, int H, float *x_res, const bf16 *upd, const float *gamma) {
  const size_t total = static_cast<size_t>(S) * H;
  constexpr size_t kWg = 256;
  const size_t gsz = ((total + kWg - 1) / kWg) * kWg;
  q.parallel_for<InkVisAddScaledBf16K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t idx = it.get_global_id(0);
    if (idx >= total) return;
    const int d = static_cast<int>(idx % static_cast<size_t>(H));
    x_res[idx] += gamma[d] * static_cast<float>(upd[idx]);
  });
}

void gpu_f32_to_bf16(sycl::queue &q, size_t n, const float *src, bf16 *dst) {
  constexpr size_t kWg = 256;
  const size_t gsz = ((n + kWg - 1) / kWg) * kWg;
  q.parallel_for<InkVisF32ToBf16K>(sycl::nd_range<1>(gsz, kWg), [=](sycl::nd_item<1> it) {
    const size_t i = it.get_global_id(0);
    if (i < n) dst[i] = bf16(src[i]);
  });
}

// ---- CPU Helpers (--vision-cpu 1, 0.000 GiB GPU VRAM) ---------------------------------------------------------------

template <class Fn>
void cpu_parallel_for(int count, int nthreads, Fn &&fn) {
  const int nt = std::max(1, std::min(nthreads, count));
  if (nt <= 1 || count <= 1) {
    for (int i = 0; i < count; ++i) fn(i);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  const int chunk = (count + nt - 1) / nt;
  for (int t = 0; t < nt; ++t) {
    const int b = t * chunk;
    const int e = std::min(count, b + chunk);
    if (b >= e) break;
    pool.emplace_back([b, e, &fn]() {
      for (int i = b; i < e; ++i) fn(i);
    });
  }
  for (auto &th : pool) th.join();
}

void cpu_dequant_s8_to_f32(int n, int k, int group, const int8_t *w_s8, const float *scales, float *out, int nt) {
  const int ng = k / group;
  cpu_parallel_for(n, nt, [&](int r) {
    const int8_t *wr = w_s8 + static_cast<size_t>(r) * k;
    const float *sr = scales + static_cast<size_t>(r) * ng;
    float *orow = out + static_cast<size_t>(r) * k;
    for (int g = 0; g < ng; ++g) {
      const float sc = sr[g];
      const int base = g * group;
      for (int j = 0; j < group; ++j) orow[base + j] = static_cast<float>(wr[base + j]) * sc;
    }
  });
}

void cpu_layernorm(int m, int d, const float *x, const float *gamma, const float *beta, float eps, float *y, int nt) {
  cpu_parallel_for(m, nt, [&](int r) {
    const float *xr = x + static_cast<size_t>(r) * d;
    float *yr = y + static_cast<size_t>(r) * d;
    double sum = 0.0;
    for (int i = 0; i < d; ++i) sum += static_cast<double>(xr[i]);
    const float mean = static_cast<float>(sum / static_cast<double>(d));
    double vsum = 0.0;
    for (int i = 0; i < d; ++i) {
      const float df = xr[i] - mean;
      vsum += static_cast<double>(df) * static_cast<double>(df);
    }
    const float rstd = 1.0f / std::sqrt(static_cast<float>(vsum / static_cast<double>(d)) + eps);
    for (int i = 0; i < d; ++i) yr[i] = (xr[i] - mean) * rstd * gamma[i] + beta[i];
  });
}

void cpu_inkling_rope_pairwise(int S, int heads, int hd, const float *cos_v, const float *sin_v, float *qkv, int nt) {
  const int half = hd / 2;
  const int H = heads * hd;
  cpu_parallel_for(S, nt, [&](int s) {
    const float *c = cos_v + static_cast<size_t>(s) * half;
    const float *sn = sin_v + static_cast<size_t>(s) * half;
    for (int qk = 0; qk < 2; ++qk) {
      float *base = qkv + (static_cast<size_t>(s) * 3 + qk) * H;
      for (int h = 0; h < heads; ++h) {
        float *p = base + h * hd;
        for (int k = 0; k < half; ++k) {
          const float x0 = p[2 * k], x1 = p[2 * k + 1];
          p[2 * k] = x0 * c[k] - x1 * sn[k];
          p[2 * k + 1] = x1 * c[k] + x0 * sn[k];
        }
      }
    }
  });
}

void cpu_attention_full(int seq, int heads, int hd, const float *qkv, float scale, float *o, int nt) {
  const int H = heads * hd;
  cpu_parallel_for(heads, nt, [&](int h) {
    std::vector<float> scores(static_cast<size_t>(seq));
    for (int qi = 0; qi < seq; ++qi) {
      const float *qp = qkv + static_cast<size_t>(qi) * 3 * H + h * hd;
      float mx = -std::numeric_limits<float>::infinity();
      for (int ki = 0; ki < seq; ++ki) {
        const float *kp = qkv + (static_cast<size_t>(ki) * 3 + 1) * H + h * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += qp[d] * kp[d];
        const float s = dot * scale;
        scores[static_cast<size_t>(ki)] = s;
        if (s > mx) mx = s;
      }
      float sum = 0.0f;
      for (int ki = 0; ki < seq; ++ki) {
        const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
        scores[static_cast<size_t>(ki)] = e;
        sum += e;
      }
      const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
      float *op = o + static_cast<size_t>(qi) * H + h * hd;
      for (int d = 0; d < hd; ++d) op[d] = 0.0f;
      for (int ki = 0; ki < seq; ++ki) {
        const float p = scores[static_cast<size_t>(ki)] * inv;
        const float *vp = qkv + (static_cast<size_t>(ki) * 3 + 2) * H + h * hd;
        for (int d = 0; d < hd; ++d) op[d] += p * vp[d];
      }
    }
  });
}

void cpu_add_scaled(int S, int H, float *x_res, const float *upd, const float *gamma, int nt) {
  cpu_parallel_for(S, nt, [&](int s) {
    float *xr = x_res + static_cast<size_t>(s) * H;
    const float *ur = upd + static_cast<size_t>(s) * H;
    for (int d = 0; d < H; ++d) xr[d] += gamma[d] * ur[d];
  });
}

// Bulletproof CPU linear layer: uses oneDNN vit_linear_cpu when available, and seamlessly falls back to a
// multi-threaded tiled FP32 GEMM when env-neo.sh sets OCL_ICD_FILENAMES=libigdrcl.so (which hides the CPU OpenCL ICD
// from SYCL-backed oneDNN CPU engines).
void cpu_linear(int m, int n, int k, const float *a, int lda, const float *w, const float *bias,
                kernels::VitAct act, float *out, int ldo, int nt) {
  static std::atomic<bool> onednn_cpu_unavailable{false};
  if (!onednn_cpu_unavailable.load(std::memory_order_relaxed)) {
    try {
      kernels::vit_linear_cpu(m, n, k, a, lda, w, bias, act, nullptr, out, ldo);
      return;
    } catch (...) {
      onednn_cpu_unavailable.store(true, std::memory_order_relaxed);
    }
  }
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  const int nblocks = (n + 7) / 8;
  cpu_parallel_for(m, nt, [&](int r) {
    const float *ar = a + static_cast<size_t>(r) * lda;
    float *orow = out + static_cast<size_t>(r) * ldo;
    for (int nb = 0; nb < nblocks; ++nb) {
      const int c0 = nb * 8;
      const int cmax = std::min(8, n - c0);
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      if (cmax == 8) {
        const float *w0 = w + static_cast<size_t>(c0 + 0) * k;
        const float *w1 = w + static_cast<size_t>(c0 + 1) * k;
        const float *w2 = w + static_cast<size_t>(c0 + 2) * k;
        const float *w3 = w + static_cast<size_t>(c0 + 3) * k;
        const float *w4 = w + static_cast<size_t>(c0 + 4) * k;
        const float *w5 = w + static_cast<size_t>(c0 + 5) * k;
        const float *w6 = w + static_cast<size_t>(c0 + 6) * k;
        const float *w7 = w + static_cast<size_t>(c0 + 7) * k;
        for (int j = 0; j < k; ++j) {
          const float av = ar[j];
          acc[0] += av * w0[j];
          acc[1] += av * w1[j];
          acc[2] += av * w2[j];
          acc[3] += av * w3[j];
          acc[4] += av * w4[j];
          acc[5] += av * w5[j];
          acc[6] += av * w6[j];
          acc[7] += av * w7[j];
        }
      } else {
        for (int c = 0; c < cmax; ++c) {
          const float *wc = w + static_cast<size_t>(c0 + c) * k;
          float s = 0.0f;
          for (int j = 0; j < k; ++j) s += ar[j] * wc[j];
          acc[c] = s;
        }
      }
      for (int c = 0; c < cmax; ++c) {
        float v = acc[c] + (bias ? bias[c0 + c] : 0.0f);
        if (act == kernels::VitAct::gelu_erf) v = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
        orow[c0 + c] = v;
      }
    }
  });
}

// Crisp bilinear downscale ONLY if image exceeds max_pixels
util::Image maybe_downscale(const util::Image &img, int64_t max_pixels) {
  if (max_pixels <= 0 || int64_t(img.w) * img.h <= max_pixels) return img;
  const double scale = std::sqrt(static_cast<double>(max_pixels) / static_cast<double>(int64_t(img.w) * img.h));
  const int nw = std::max(1, static_cast<int>(std::floor(img.w * scale)));
  const int nh = std::max(1, static_cast<int>(std::floor(img.h * scale)));
  util::Image out;
  out.w = nw;
  out.h = nh;
  out.rgb.resize(static_cast<size_t>(nh) * nw * 3);
  for (int y = 0; y < nh; ++y) {
    const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img.h) / static_cast<float>(nh) - 0.5f;
    const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, img.h - 1);
    const int y1 = std::min(y0 + 1, img.h - 1);
    const float wy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
    for (int x = 0; x < nw; ++x) {
      const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img.w) / static_cast<float>(nw) - 0.5f;
      const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, img.w - 1);
      const int x1 = std::min(x0 + 1, img.w - 1);
      const float wx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
      for (int c = 0; c < 3; ++c) {
        const float p00 = img.rgb[(static_cast<size_t>(y0) * img.w + x0) * 3 + c];
        const float p01 = img.rgb[(static_cast<size_t>(y0) * img.w + x1) * 3 + c];
        const float p10 = img.rgb[(static_cast<size_t>(y1) * img.w + x0) * 3 + c];
        const float p11 = img.rgb[(static_cast<size_t>(y1) * img.w + x1) * 3 + c];
        const float v = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) + wy * ((1.0f - wx) * p10 + wx * p11);
        out.rgb[(static_cast<size_t>(y) * nw + x) * 3 + c] = static_cast<uint8_t>(std::clamp(std::lrint(v), 0L, 255L));
      }
    }
  }
  return out;
}

}  // namespace

std::string resolve_inkling2_vision_dir(const std::string &model_dir, const std::string &vision_model) {
  auto has_pack = [](const fs::path &d) {
    std::error_code ec;
    return fs::is_regular_file(d / "vision.safetensors", ec) &&
           fs::is_regular_file(d / "vision_config.json", ec);
  };
  auto normalize_dir = [](const fs::path &p) -> fs::path {
    std::error_code ec;
    if (fs::is_regular_file(p, ec) || (!fs::is_directory(p, ec) && p.extension() == ".safetensors")) {
      const fs::path par = p.parent_path();
      return par.empty() ? fs::path(".") : par;
    }
    return p;
  };
  if (!vision_model.empty()) {
    const fs::path dir = normalize_dir(fs::path(vision_model));
    if (has_pack(dir)) return dir.string();
    vfail("vision pack not found at --vision-model " + vision_model + " (need vision.safetensors + vision_config.json)");
  }
  if (const char *e = std::getenv("XEN_INKLING2_VISION_MODEL"); e && e[0] != 0) {
    const fs::path dir = normalize_dir(fs::path(e));
    if (has_pack(dir)) return dir.string();
  }
  if (const char *e = std::getenv("XEN_VISION_MODEL"); e && e[0] != 0) {
    const fs::path dir = normalize_dir(fs::path(e));
    if (has_pack(dir)) return dir.string();
  }
  std::string md_clean = model_dir;
  while (md_clean.size() > 1 && (md_clean.back() == '/' || md_clean.back() == '\\')) md_clean.pop_back();
  fs::path md(md_clean);
  if (md.parent_path().empty()) {
    std::error_code ec;
    const fs::path abs_md = fs::absolute(md, ec);
    if (!ec && !abs_md.empty()) md = abs_md;
  }
  for (const fs::path &cand : {md / "vision", md / "Vision-Q8", md,
                               md.parent_path() / "Vision-Q8", md.parent_path() / "bline-mini-vision-q8"}) {
    if (has_pack(cand)) return cand.string();
  }
  vfail("no Inkling2 vision pack found (checked " + model_dir + "/vision, " + model_dir +
        "/Vision-Q8, " + model_dir + ", sibling Vision-Q8 & bline-mini-vision-q8; pass --vision-model <dir>)");
}

// Exact Inkling2ImageProcessor preprocessing:
//   1. No resize when w*h <= max_pixels (proportional downscale only if > max_pixels)
//   2. Pad right & bottom to multiple of 40 (tile_size) with fill_value = -1.0 on 0..255 scale
//   3. Normalize: (val / 255.0 - 0.5) / 0.5 = val * (2.0/255.0) - 1.0
//   4. Emit patches [4 * ht * wt, 1200] directly in spatial-merge-block order (by, bx, in_r, in_c)
void preprocess_inkling2(const util::Image &img_in, const Inkling2VisionConfig &cfg, int64_t max_pixels,
                         std::vector<float> &pv_f32, int &ht, int &wt) {
  if (img_in.w <= 0 || img_in.h <= 0 || img_in.rgb.size() < static_cast<size_t>(img_in.w) * img_in.h * 3)
    vfail("empty or malformed image");
  const util::Image img = maybe_downscale(img_in, max_pixels);
  const int tile = cfg.tile_size();     // 40
  const int ps = cfg.patch_size;        // 20
  const int mg = cfg.spatial_merge;     // 2
  const int pdim = cfg.patch_dim();     // 1200
  ht = (img.h + tile - 1) / tile;
  wt = (img.w + tile - 1) / tile;
  const int M = ht * wt;
  const int P = M * mg * mg;
  pv_f32.resize(static_cast<size_t>(P) * pdim);

  constexpr float kScale = 2.0f / 255.0f;
  constexpr float kPadVal = -1.0f * kScale - 1.0f;  // (-1.0/255.0 - 0.5)/0.5

  for (int by = 0; by < ht; ++by) {
    for (int bx = 0; bx < wt; ++bx) {
      for (int ir = 0; ir < mg; ++ir) {
        for (int ic = 0; ic < mg; ++ic) {
          const int p = ((by * wt + bx) * mg + ir) * mg + ic;
          float *dst = pv_f32.data() + static_cast<size_t>(p) * pdim;
          const int y_base = (by * mg + ir) * ps;
          const int x_base = (bx * mg + ic) * ps;
          int off = 0;
          for (int py = 0; py < ps; ++py) {
            const int y = y_base + py;
            for (int px = 0; px < ps; ++px) {
              const int x = x_base + px;
              if (y < img.h && x < img.w) {
                const uint8_t *src = img.rgb.data() + (static_cast<size_t>(y) * img.w + x) * 3;
                dst[off + 0] = static_cast<float>(src[0]) * kScale - 1.0f;
                dst[off + 1] = static_cast<float>(src[1]) * kScale - 1.0f;
                dst[off + 2] = static_cast<float>(src[2]) * kScale - 1.0f;
              } else {
                dst[off + 0] = kPadVal;
                dst[off + 1] = kPadVal;
                dst[off + 2] = kPadVal;
              }
              off += 3;
            }
          }
        }
      }
    }
  }
}

// Exact bilinear position embedding interpolation (align_corners=False, padding="border", spatial_merge_size=2)
void build_inkling2_posemb_interp(int ht, int wt, int grid_size, int spatial_merge,
                                  std::vector<int32_t> &idx4, std::vector<float> &w4) {
  const int gh = ht * spatial_merge;
  const int gw = wt * spatial_merge;
  const int P = gh * gw;
  idx4.resize(static_cast<size_t>(P) * 4);
  w4.resize(static_cast<size_t>(P) * 4);

  auto axis = [&](int idx, int size, int &t0, int &t1, float &w0, float &w1) {
    const float src = (static_cast<float>(idx) + 0.5f) * static_cast<float>(grid_size) / static_cast<float>(size) - 0.5f;
    const float fl = std::floor(src);
    const int i0 = static_cast<int>(fl);
    t0 = std::clamp(i0, 0, grid_size - 1);
    t1 = std::clamp(i0 + 1, 0, grid_size - 1);
    const float d0 = std::fabs(src - fl);
    const float d1 = std::fabs(src - (fl + 1.0f));
    w0 = std::max(0.0f, 1.0f - d0);
    w1 = std::max(0.0f, 1.0f - d1);
  };

  for (int by = 0; by < ht; ++by) {
    for (int bx = 0; bx < wt; ++bx) {
      for (int ir = 0; ir < spatial_merge; ++ir) {
        for (int ic = 0; ic < spatial_merge; ++ic) {
          const int p = ((by * wt + bx) * spatial_merge + ir) * spatial_merge + ic;
          const int row = by * spatial_merge + ir;
          const int col = bx * spatial_merge + ic;
          int h0, h1, c0, c1;
          float wh0, wh1, wc0, wc1;
          axis(row, gh, h0, h1, wh0, wh1);
          axis(col, gw, c0, c1, wc0, wc1);
          idx4[p * 4 + 0] = h0 * grid_size + c0;
          idx4[p * 4 + 1] = h0 * grid_size + c1;
          idx4[p * 4 + 2] = h1 * grid_size + c0;
          idx4[p * 4 + 3] = h1 * grid_size + c1;
          w4[p * 4 + 0] = wh0 * wc0;
          w4[p * 4 + 1] = wh0 * wc1;
          w4[p * 4 + 2] = wh1 * wc0;
          w4[p * 4 + 3] = wh1 * wc1;
        }
      }
    }
  }
}

// Exact 2D axial pairwise RoPE:
//   s = 0 (CLS): (h=0, w=0)
//   s = p + 1:   (h=row+1, w=col+1)
//   pairs [0 .. hd/4 - 1] = WIDTH freqs; pairs [hd/4 .. hd/2 - 1] = HEIGHT freqs (matching recomposition_frequencies!)
void build_inkling2_rope_2d(int ht, int wt, int spatial_merge, int hd, float rope_theta,
                            std::vector<float> &cos_v, std::vector<float> &sin_v) {
  const int gh = ht * spatial_merge;
  const int gw = wt * spatial_merge;
  const int P = gh * gw;
  const int S = P + 1;
  const int half = hd / 2;
  const int sp = hd / 4;
  std::vector<float> inv_freq(static_cast<size_t>(sp));
  for (int k = 0; k < sp; ++k) {
    inv_freq[static_cast<size_t>(k)] = 1.0f / std::pow(rope_theta, static_cast<float>(2 * k) / static_cast<float>(half));
  }
  cos_v.resize(static_cast<size_t>(S) * half);
  sin_v.resize(static_cast<size_t>(S) * half);

  auto fill_pos = [&](int s, float h_pos, float w_pos) {
    float *cp = cos_v.data() + static_cast<size_t>(s) * half;
    float *sp_out = sin_v.data() + static_cast<size_t>(s) * half;
    for (int k = 0; k < sp; ++k) {
      const float aw = w_pos * inv_freq[static_cast<size_t>(k)];
      cp[k] = std::cos(aw);
      sp_out[k] = std::sin(aw);
      const float ah = h_pos * inv_freq[static_cast<size_t>(k)];
      cp[sp + k] = std::cos(ah);
      sp_out[sp + k] = std::sin(ah);
    }
  };

  fill_pos(0, 0.0f, 0.0f);  // CLS at (0, 0)
  for (int by = 0; by < ht; ++by) {
    for (int bx = 0; bx < wt; ++bx) {
      for (int ir = 0; ir < spatial_merge; ++ir) {
        for (int ic = 0; ic < spatial_merge; ++ic) {
          const int p = ((by * wt + bx) * spatial_merge + ir) * spatial_merge + ic;
          const int row = by * spatial_merge + ir;
          const int col = bx * spatial_merge + ic;
          fill_pos(p + 1, static_cast<float>(row + 1), static_cast<float>(col + 1));
        }
      }
    }
  }
}

struct Inkling2VisionEncoder::Impl {
  std::optional<sycl::queue> own_q;
  sycl::queue *gpu_q = nullptr;
  bool cpu_offload = false;
  int threads = 16;
  Inkling2VisionConfig cfg;
  Inkling2VisionStats st;
  std::mutex encode_mu;

  struct GpuQ8Mat {
    int8_t *q = nullptr;
    float *s = nullptr;
  };
  struct GpuLayer {
    float *ln1_w = nullptr, *ln1_b = nullptr;
    float *ln2_w = nullptr, *ln2_b = nullptr;
    float *ls1_gamma = nullptr, *ls2_gamma = nullptr;
    GpuQ8Mat qkv, wo, fc1, fc2;
    bf16 *qkv_b = nullptr, *wo_b = nullptr, *fc1_b = nullptr, *fc2_b = nullptr;
  };
  std::vector<void *> gpu_weight_allocs;
  std::vector<void *> gpu_scratch_allocs;
  bf16 *g_patch_w = nullptr;
  bf16 *g_pos_table = nullptr;
  float *g_cls_emb = nullptr, *g_cls_pos = nullptr;
  float *g_ln_pre_w = nullptr, *g_ln_pre_b = nullptr;
  std::vector<GpuLayer> g_layers;
  GpuQ8Mat g_proj_in, g_proj_out;
  float *g_scale = nullptr;
  bf16 *g_w_tmp = nullptr;

  int g_scratch_cap_s = 0;
  int g_scratch_cap_m = 0;
  bf16 *g_pv = nullptr;
  int32_t *g_idx4 = nullptr;
  float *g_w4 = nullptr;
  float *g_cos = nullptr, *g_sin = nullptr;
  bf16 *g_x0 = nullptr, *g_x1 = nullptr, *g_xn = nullptr;
  float *g_x_res = nullptr;
  bf16 *g_qkv = nullptr, *g_o = nullptr, *g_mlp1 = nullptr;
  bf16 *g_merged = nullptr, *g_proj_h = nullptr, *g_out = nullptr;

  struct CpuQ8Mat {
    std::vector<int8_t> q;
    std::vector<float> s;
  };
  struct CpuLayer {
    std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b, ls1_gamma, ls2_gamma;
    CpuQ8Mat qkv, wo, fc1, fc2;
    std::vector<float> qkv_b, wo_b, fc1_b, fc2_b;
  };
  std::vector<float> h_patch_w, h_pos_table, h_cls_emb, h_cls_pos, h_ln_pre_w, h_ln_pre_b;
  std::vector<CpuLayer> h_layers;
  CpuQ8Mat h_proj_in, h_proj_out;
  std::vector<float> h_w_tmp;

  template <class T>
  T *gpu_alloc(size_t count, std::vector<void *> &track, bool count_vram = true) {
    const size_t bytes = count * sizeof(T);
    void *p = sycl::aligned_alloc_device(64, bytes, gpu_q->get_device(), gpu_q->get_context());
    if (!p) vfail("GPU allocation failed (" + std::to_string(bytes) + " B)");
    track.push_back(p);
    if (count_vram) st.gpu_bytes += bytes;
    return static_cast<T *>(p);
  }

  void free_gpu_scratch() {
    if (!gpu_q) return;
    for (void *p : gpu_scratch_allocs) sycl::free(p, gpu_q->get_context());
    gpu_scratch_allocs.clear();
    g_scratch_cap_s = 0;
    g_scratch_cap_m = 0;
  }

  ~Impl() {
    if (gpu_q) {
      try { gpu_q->wait(); } catch (...) {}
      free_gpu_scratch();
      for (void *p : gpu_weight_allocs) sycl::free(p, gpu_q->get_context());
      gpu_weight_allocs.clear();
    }
  }

  void ensure_gpu_scratch(int S, int M) {
    const int S_pad = (S + 15) & ~15;
    const int M_pad = (M + 15) & ~15;
    if (S_pad <= g_scratch_cap_s && M_pad <= g_scratch_cap_m) return;
    gpu_q->wait();
    free_gpu_scratch();
    const int P_pad = S_pad;  // P = S - 1 <= S_pad
    const int H = cfg.hidden, I = cfg.intermediate, Pdim = cfg.patch_dim();
    const int Ph = cfg.projection_hidden_dim, T = cfg.text_hidden, half = cfg.head_dim() / 2;
    g_pv = gpu_alloc<bf16>(static_cast<size_t>(P_pad) * Pdim, gpu_scratch_allocs, false);
    g_idx4 = gpu_alloc<int32_t>(static_cast<size_t>(P_pad) * 4, gpu_scratch_allocs, false);
    g_w4 = gpu_alloc<float>(static_cast<size_t>(P_pad) * 4, gpu_scratch_allocs, false);
    g_cos = gpu_alloc<float>(static_cast<size_t>(S_pad) * half, gpu_scratch_allocs, false);
    g_sin = gpu_alloc<float>(static_cast<size_t>(S_pad) * half, gpu_scratch_allocs, false);
    g_x0 = gpu_alloc<bf16>(static_cast<size_t>(S_pad) * H, gpu_scratch_allocs, false);
    g_x1 = gpu_alloc<bf16>(static_cast<size_t>(S_pad) * H, gpu_scratch_allocs, false);
    g_xn = gpu_alloc<bf16>(static_cast<size_t>(S_pad) * H, gpu_scratch_allocs, false);
    g_x_res = gpu_alloc<float>(static_cast<size_t>(S_pad) * H, gpu_scratch_allocs, false);
    g_qkv = gpu_alloc<bf16>(static_cast<size_t>(S_pad) * 3 * H, gpu_scratch_allocs, false);
    g_o = gpu_alloc<bf16>(static_cast<size_t>(S_pad) * H, gpu_scratch_allocs, false);
    g_mlp1 = gpu_alloc<bf16>(static_cast<size_t>(S_pad) * I, gpu_scratch_allocs, false);
    g_merged = gpu_alloc<bf16>(static_cast<size_t>(M_pad) * 4 * H, gpu_scratch_allocs, false);
    g_proj_h = gpu_alloc<bf16>(static_cast<size_t>(M_pad) * Ph, gpu_scratch_allocs, false);
    g_out = gpu_alloc<bf16>(static_cast<size_t>(M_pad) * T, gpu_scratch_allocs, false);
    g_scratch_cap_s = S_pad;
    g_scratch_cap_m = M_pad;
  }

  void load_pack(const std::string &pack_dir) {
    const auto t0 = std::chrono::steady_clock::now();
    cfg = load_inkling2_vision_config(pack_dir + "/vision_config.json");
    const std::string sf_path = pack_dir + "/vision.safetensors";
    auto tlist = model::read_safetensors_header(sf_path, nullptr);
    std::unordered_map<std::string, model::TensorInfo> tmap;
    tmap.reserve(tlist.size());
    for (auto &ti : tlist) tmap.emplace(ti.name, std::move(ti));

    std::ifstream ifs(sf_path, std::ios::binary);
    if (!ifs) vfail("cannot open " + sf_path);

    auto get_ti = [&](const std::string &name) -> const model::TensorInfo & {
      auto it = tmap.find(name);
      if (it == tmap.end()) vfail("missing tensor " + name + " in " + sf_path);
      return it->second;
    };

    auto read_f32 = [&](const std::string &name, size_t expect) -> std::vector<float> {
      const auto &ti = get_ti(name);
      std::vector<float> out(expect);
      ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
      if (ti.dtype == model::DType::f32) {
        if (ti.bytes != expect * sizeof(float)) vfail("size mismatch for " + name);
        ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(ti.bytes));
      } else if (ti.dtype == model::DType::bf16) {
        if (ti.bytes != expect * sizeof(uint16_t)) vfail("size mismatch for " + name);
        std::vector<uint16_t> tmp(expect);
        ifs.read(reinterpret_cast<char *>(tmp.data()), static_cast<std::streamsize>(ti.bytes));
        for (size_t i = 0; i < expect; ++i) {
          uint32_t u = static_cast<uint32_t>(tmp[i]) << 16;
          std::memcpy(&out[i], &u, sizeof(float));
        }
      } else {
        vfail("unsupported dtype for " + name);
      }
      if (!ifs) vfail("read failed for " + name);
      return out;
    };

    auto read_bf16 = [&](const std::string &name, size_t expect) -> std::vector<uint16_t> {
      const auto &ti = get_ti(name);
      std::vector<uint16_t> out(expect);
      ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
      if (ti.dtype == model::DType::bf16) {
        if (ti.bytes != expect * sizeof(uint16_t)) vfail("size mismatch for " + name);
        ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(ti.bytes));
      } else if (ti.dtype == model::DType::f32) {
        auto fv = read_f32(name, expect);
        for (size_t i = 0; i < expect; ++i) out[i] = kernels::bf16_bits(fv[i]);
      } else {
        vfail("unsupported dtype for " + name);
      }
      if (!ifs) vfail("read failed for " + name);
      return out;
    };

    auto read_i8 = [&](const std::string &name, size_t expect) -> std::vector<int8_t> {
      const auto &ti = get_ti(name);
      if (ti.dtype != model::DType::i8 || ti.bytes != expect) vfail("bad i8 tensor " + name);
      std::vector<int8_t> out(expect);
      ifs.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
      ifs.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(expect));
      if (!ifs) vfail("read failed for " + name);
      return out;
    };

    const int H = cfg.hidden, I = cfg.intermediate, Pdim = cfg.patch_dim();
    const int G2 = cfg.posemb_grid_size * cfg.posemb_grid_size;
    const int Ph = cfg.projection_hidden_dim, T = cfg.text_hidden, grp = cfg.group;
    const size_t max_w_elems = std::max<size_t>({
        static_cast<size_t>(3 * H) * H,
        static_cast<size_t>(I) * H,
        static_cast<size_t>(Ph) * (4 * H),
        static_cast<size_t>(T) * Ph,
    });

    st.cpu_offload = cpu_offload;
    st.layers = cfg.layers;
    st.bf16_modules = 2;
    st.q8_modules = 0;

    if (!cpu_offload) {
      if (!gpu_q) vfail("GPU queue required when cpu_offload == false");
      auto up_f32 = [&](const std::string &name, size_t n) -> float * {
        auto v = read_f32(name, n);
        float *p = gpu_alloc<float>(n, gpu_weight_allocs);
        gpu_q->memcpy(p, v.data(), n * sizeof(float)).wait();
        return p;
      };
      auto up_bf16 = [&](const std::string &name, size_t n) -> bf16 * {
        auto v = read_bf16(name, n);
        bf16 *p = gpu_alloc<bf16>(n, gpu_weight_allocs);
        gpu_q->memcpy(p, v.data(), n * sizeof(uint16_t)).wait();
        return p;
      };
      auto up_q8 = [&](const std::string &pfx, int n, int k) -> GpuQ8Mat {
        auto qv = read_i8(pfx + ".q", static_cast<size_t>(n) * k);
        auto sv = read_f32(pfx + ".s", static_cast<size_t>(n) * (k / grp));
        GpuQ8Mat m;
        m.q = gpu_alloc<int8_t>(qv.size(), gpu_weight_allocs);
        m.s = gpu_alloc<float>(sv.size(), gpu_weight_allocs);
        gpu_q->memcpy(m.q, qv.data(), qv.size()).wait();
        gpu_q->memcpy(m.s, sv.data(), sv.size() * sizeof(float)).wait();
        st.q8_modules += 1;
        return m;
      };

      g_patch_w = up_bf16("embeddings.patch_embedding.weight", static_cast<size_t>(H) * Pdim);
      g_pos_table = up_bf16("embeddings.position_embedding", static_cast<size_t>(G2) * H);
      g_cls_emb = up_f32("embeddings.class_embedding", static_cast<size_t>(H));
      g_cls_pos = up_f32("embeddings.cls_position_embedding", static_cast<size_t>(H));
      g_ln_pre_w = up_f32("ln_pre.weight", static_cast<size_t>(H));
      g_ln_pre_b = up_f32("ln_pre.bias", static_cast<size_t>(H));

      g_layers.resize(static_cast<size_t>(cfg.layers));
      for (int l = 0; l < cfg.layers; ++l) {
        const std::string dp = "layers." + std::to_string(l);
        auto &L = g_layers[static_cast<size_t>(l)];
        L.ln1_w = up_f32(dp + ".ln_1.weight", H);
        L.ln1_b = up_f32(dp + ".ln_1.bias", H);
        L.ln2_w = up_f32(dp + ".ln_2.weight", H);
        L.ln2_b = up_f32(dp + ".ln_2.bias", H);
        L.ls1_gamma = up_f32(dp + ".ls_1.gamma", H);
        L.ls2_gamma = up_f32(dp + ".ls_2.gamma", H);
        L.qkv = up_q8(dp + ".self_attn.qkv", 3 * H, H);
        L.qkv_b = up_bf16(dp + ".self_attn.qkv.bias", 3 * H);
        L.wo = up_q8(dp + ".self_attn.out_proj", H, H);
        L.wo_b = up_bf16(dp + ".self_attn.out_proj.bias", H);
        L.fc1 = up_q8(dp + ".mlp.c_fc", I, H);
        L.fc1_b = up_bf16(dp + ".mlp.c_fc.bias", I);
        L.fc2 = up_q8(dp + ".mlp.c_proj", H, I);
        L.fc2_b = up_bf16(dp + ".mlp.c_proj.bias", H);
      }
      g_proj_in = up_q8("proj_in", Ph, 4 * H);
      g_proj_out = up_q8("proj_out", T, Ph);
      g_scale = gpu_alloc<float>(1, gpu_weight_allocs);
      const float sc = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim()));
      gpu_q->memcpy(g_scale, &sc, sizeof(float)).wait();
      g_w_tmp = gpu_alloc<bf16>(max_w_elems, gpu_weight_allocs);
      gpu_q->wait();
    } else {
      auto load_q8 = [&](const std::string &pfx, int n, int k) -> CpuQ8Mat {
        CpuQ8Mat m;
        m.q = read_i8(pfx + ".q", static_cast<size_t>(n) * k);
        m.s = read_f32(pfx + ".s", static_cast<size_t>(n) * (k / grp));
        st.host_bytes += m.q.size() + m.s.size() * sizeof(float);
        st.q8_modules += 1;
        return m;
      };
      h_patch_w = read_f32("embeddings.patch_embedding.weight", static_cast<size_t>(H) * Pdim);
      h_pos_table = read_f32("embeddings.position_embedding", static_cast<size_t>(G2) * H);
      h_cls_emb = read_f32("embeddings.class_embedding", H);
      h_cls_pos = read_f32("embeddings.cls_position_embedding", H);
      h_ln_pre_w = read_f32("ln_pre.weight", H);
      h_ln_pre_b = read_f32("ln_pre.bias", H);
      st.host_bytes += (h_patch_w.size() + h_pos_table.size() + 4 * H) * sizeof(float);

      h_layers.resize(static_cast<size_t>(cfg.layers));
      for (int l = 0; l < cfg.layers; ++l) {
        const std::string dp = "layers." + std::to_string(l);
        auto &L = h_layers[static_cast<size_t>(l)];
        L.ln1_w = read_f32(dp + ".ln_1.weight", H);
        L.ln1_b = read_f32(dp + ".ln_1.bias", H);
        L.ln2_w = read_f32(dp + ".ln_2.weight", H);
        L.ln2_b = read_f32(dp + ".ln_2.bias", H);
        L.ls1_gamma = read_f32(dp + ".ls_1.gamma", H);
        L.ls2_gamma = read_f32(dp + ".ls_2.gamma", H);
        L.qkv = load_q8(dp + ".self_attn.qkv", 3 * H, H);
        L.qkv_b = read_f32(dp + ".self_attn.qkv.bias", 3 * H);
        L.wo = load_q8(dp + ".self_attn.out_proj", H, H);
        L.wo_b = read_f32(dp + ".self_attn.out_proj.bias", H);
        L.fc1 = load_q8(dp + ".mlp.c_fc", I, H);
        L.fc1_b = read_f32(dp + ".mlp.c_fc.bias", I);
        L.fc2 = load_q8(dp + ".mlp.c_proj", H, I);
        L.fc2_b = read_f32(dp + ".mlp.c_proj.bias", H);
      }
      h_proj_in = load_q8("proj_in", Ph, 4 * H);
      h_proj_out = load_q8("proj_out", T, Ph);
      h_w_tmp.resize(max_w_elems);
      st.host_bytes += h_w_tmp.size() * sizeof(float);
    }

    st.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  void run_gpu(const std::vector<float> &pv_f32, int ht, int wt,
               const std::vector<int32_t> &idx4, const std::vector<float> &w4,
               const std::vector<float> &cos_v, const std::vector<float> &sin_v,
               std::vector<uint16_t> &out_bf16) {
    sycl::queue &q = *gpu_q;
    const int M = ht * wt;
    const int P = M * 4;
    const int S = P + 1;
    // Pad GEMM row counts to multiples of 16 (optimal XMX tiles + avoids odd-row oneDNN/NEO edge cases on CLS S=4*M+1).
    // Row-wise matmuls are completely independent across rows; attention, LayerNorm, RoPE, and readback use exact S/M.
    const int P_pad = (P + 15) & ~15;
    const int S_pad = (S + 15) & ~15;
    const int M_pad = (M + 15) & ~15;
    const int H = cfg.hidden, I = cfg.intermediate, Pdim = cfg.patch_dim();
    const int Ph = cfg.projection_hidden_dim, T = cfg.text_hidden;
    const int heads = cfg.heads, hd = cfg.head_dim(), grp = cfg.group;
    ensure_gpu_scratch(S, M);

    std::vector<uint16_t> pv_bf16(pv_f32.size());
    for (size_t i = 0; i < pv_f32.size(); ++i) pv_bf16[i] = kernels::bf16_bits(pv_f32[i]);
    q.memcpy(g_pv, pv_bf16.data(), pv_bf16.size() * sizeof(uint16_t));
    if (P_pad > P) q.memset(g_pv + static_cast<size_t>(P) * Pdim, 0, static_cast<size_t>(P_pad - P) * Pdim * sizeof(bf16));
    if (S_pad > S) {
      q.memset(g_xn + static_cast<size_t>(S) * H, 0, static_cast<size_t>(S_pad - S) * H * sizeof(bf16));
      q.memset(g_o + static_cast<size_t>(S) * H, 0, static_cast<size_t>(S_pad - S) * H * sizeof(bf16));
    }
    q.memcpy(g_idx4, idx4.data(), idx4.size() * sizeof(int32_t));
    q.memcpy(g_w4, w4.data(), w4.size() * sizeof(float));
    q.memcpy(g_cos, cos_v.data(), cos_v.size() * sizeof(float));
    q.memcpy(g_sin, sin_v.data(), sin_v.size() * sizeof(float));

    // 1. Patch projection -> prepend CLS + add bilinear posemb -> ln_pre into FP32 residual stream g_x_res
    kernels::vit_linear(q, P_pad, H, Pdim, g_pv, Pdim, g_patch_w, nullptr, kernels::VitAct::none, nullptr, g_x1, H);
    gpu_prep_cls_and_pos(q, P, H, g_x1, g_pos_table, g_idx4, g_w4, g_cls_emb, g_cls_pos, g_x0);
    gpu_layernorm<bf16, float>(q, S, H, g_x0, g_ln_pre_w, g_ln_pre_b, cfg.layer_norm_eps, g_x_res);

    // 2. 23 ViT encoder layers (FP32 residual stream, pairwise axial 2D RoPE, full bidirectional SDPA, LayerScale, exact GELU)
    for (int l = 0; l < cfg.layers; ++l) {
      const auto &L = g_layers[static_cast<size_t>(l)];
      gpu_layernorm<float, bf16>(q, S, H, g_x_res, L.ln1_w, L.ln1_b, cfg.layer_norm_eps, g_xn);
      gpu_dequant_s8_to_bf16(q, 3 * H, H, grp, L.qkv.q, L.qkv.s, g_w_tmp);
      kernels::vit_linear(q, S_pad, 3 * H, H, g_xn, H, g_w_tmp, L.qkv_b, kernels::VitAct::none, nullptr, g_qkv, 3 * H);
      gpu_inkling_rope_pairwise(q, S, heads, hd, g_cos, g_sin, g_qkv);
      kernels::vit_attention(q, S, heads, hd, g_qkv, g_scale, g_o);
      gpu_dequant_s8_to_bf16(q, H, H, grp, L.wo.q, L.wo.s, g_w_tmp);
      kernels::vit_linear(q, S_pad, H, H, g_o, H, g_w_tmp, L.wo_b, kernels::VitAct::none, nullptr, g_x1, H);
      gpu_add_scaled_bf16_to_f32(q, S, H, g_x_res, g_x1, L.ls1_gamma);

      gpu_layernorm<float, bf16>(q, S, H, g_x_res, L.ln2_w, L.ln2_b, cfg.layer_norm_eps, g_xn);
      gpu_dequant_s8_to_bf16(q, I, H, grp, L.fc1.q, L.fc1.s, g_w_tmp);
      kernels::vit_linear(q, S_pad, I, H, g_xn, H, g_w_tmp, L.fc1_b, kernels::VitAct::gelu_erf, nullptr, g_mlp1, I);
      gpu_dequant_s8_to_bf16(q, H, I, grp, L.fc2.q, L.fc2.s, g_w_tmp);
      kernels::vit_linear(q, S_pad, H, I, g_mlp1, I, g_w_tmp, L.fc2_b, kernels::VitAct::none, nullptr, g_x1, H);
      gpu_add_scaled_bf16_to_f32(q, S, H, g_x_res, g_x1, L.ls2_gamma);
    }

    // 3. Drop CLS (row 0); patches 1..P are already in 2x2 merge-block order -> [M, 4*H] -> proj_in(GELU) -> proj_out
    gpu_f32_to_bf16(q, static_cast<size_t>(P) * H, g_x_res + H, g_merged);
    if (M_pad > M) q.memset(g_merged + static_cast<size_t>(M) * 4 * H, 0, static_cast<size_t>(M_pad - M) * 4 * H * sizeof(bf16));
    gpu_dequant_s8_to_bf16(q, Ph, 4 * H, grp, g_proj_in.q, g_proj_in.s, g_w_tmp);
    kernels::vit_linear(q, M_pad, Ph, 4 * H, g_merged, 4 * H, g_w_tmp, nullptr, kernels::VitAct::gelu_erf, nullptr, g_proj_h, Ph);
    gpu_dequant_s8_to_bf16(q, T, Ph, grp, g_proj_out.q, g_proj_out.s, g_w_tmp);
    kernels::vit_linear(q, M_pad, T, Ph, g_proj_h, Ph, g_w_tmp, nullptr, kernels::VitAct::none, nullptr, g_out, T);

    out_bf16.resize(static_cast<size_t>(M) * T);
    q.memcpy(out_bf16.data(), g_out, out_bf16.size() * sizeof(uint16_t)).wait();
  }

  void run_cpu(const std::vector<float> &pv_f32, int ht, int wt,
               const std::vector<int32_t> &idx4, const std::vector<float> &w4,
               const std::vector<float> &cos_v, const std::vector<float> &sin_v,
               std::vector<uint16_t> &out_bf16) {
    const int M = ht * wt;
    const int P = M * 4;
    const int S = P + 1;
    const int H = cfg.hidden, I = cfg.intermediate, Pdim = cfg.patch_dim();
    const int Ph = cfg.projection_hidden_dim, T = cfg.text_hidden;
    const int heads = cfg.heads, hd = cfg.head_dim(), grp = cfg.group;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int nt = std::max(1, threads);

    std::vector<float> patch_emb(static_cast<size_t>(P) * H);
    std::vector<float> x0(static_cast<size_t>(S) * H);
    std::vector<float> x_res(static_cast<size_t>(S) * H);
    std::vector<float> xn(static_cast<size_t>(S) * H);
    std::vector<float> qkv(static_cast<size_t>(S) * 3 * H);
    std::vector<float> o(static_cast<size_t>(S) * H);
    std::vector<float> x1(static_cast<size_t>(S) * H);
    std::vector<float> mlp1(static_cast<size_t>(S) * I);

    // 1. Patch embed + CLS + bilinear posemb + ln_pre
    cpu_linear(P, H, Pdim, pv_f32.data(), Pdim, h_patch_w.data(), nullptr, kernels::VitAct::none,
               patch_emb.data(), H, nt);
    for (int d = 0; d < H; ++d) x0[d] = h_cls_emb[d] + h_cls_pos[d];
    cpu_parallel_for(P, nt, [&](int p) {
      float *dst = x0.data() + static_cast<size_t>(p + 1) * H;
      const float *pe = patch_emb.data() + static_cast<size_t>(p) * H;
      const int i0 = idx4[p * 4 + 0], i1 = idx4[p * 4 + 1], i2 = idx4[p * 4 + 2], i3 = idx4[p * 4 + 3];
      const float ww0 = w4[p * 4 + 0], ww1 = w4[p * 4 + 1], ww2 = w4[p * 4 + 2], ww3 = w4[p * 4 + 3];
      const float *p0 = h_pos_table.data() + static_cast<size_t>(i0) * H;
      const float *p1 = h_pos_table.data() + static_cast<size_t>(i1) * H;
      const float *p2 = h_pos_table.data() + static_cast<size_t>(i2) * H;
      const float *p3 = h_pos_table.data() + static_cast<size_t>(i3) * H;
      for (int d = 0; d < H; ++d) dst[d] = pe[d] + (p0[d] * ww0 + p1[d] * ww1 + p2[d] * ww2 + p3[d] * ww3);
    });
    cpu_layernorm(S, H, x0.data(), h_ln_pre_w.data(), h_ln_pre_b.data(), cfg.layer_norm_eps, x_res.data(), nt);

    // 2. 23 ViT encoder layers
    for (int l = 0; l < cfg.layers; ++l) {
      const auto &L = h_layers[static_cast<size_t>(l)];
      cpu_layernorm(S, H, x_res.data(), L.ln1_w.data(), L.ln1_b.data(), cfg.layer_norm_eps, xn.data(), nt);
      cpu_dequant_s8_to_f32(3 * H, H, grp, L.qkv.q.data(), L.qkv.s.data(), h_w_tmp.data(), nt);
      cpu_linear(S, 3 * H, H, xn.data(), H, h_w_tmp.data(), L.qkv_b.data(), kernels::VitAct::none,
                 qkv.data(), 3 * H, nt);
      cpu_inkling_rope_pairwise(S, heads, hd, cos_v.data(), sin_v.data(), qkv.data(), nt);
      cpu_attention_full(S, heads, hd, qkv.data(), scale, o.data(), nt);
      cpu_dequant_s8_to_f32(H, H, grp, L.wo.q.data(), L.wo.s.data(), h_w_tmp.data(), nt);
      cpu_linear(S, H, H, o.data(), H, h_w_tmp.data(), L.wo_b.data(), kernels::VitAct::none,
                 x1.data(), H, nt);
      cpu_add_scaled(S, H, x_res.data(), x1.data(), L.ls1_gamma.data(), nt);

      cpu_layernorm(S, H, x_res.data(), L.ln2_w.data(), L.ln2_b.data(), cfg.layer_norm_eps, xn.data(), nt);
      cpu_dequant_s8_to_f32(I, H, grp, L.fc1.q.data(), L.fc1.s.data(), h_w_tmp.data(), nt);
      cpu_linear(S, I, H, xn.data(), H, h_w_tmp.data(), L.fc1_b.data(), kernels::VitAct::gelu_erf,
                 mlp1.data(), I, nt);
      cpu_dequant_s8_to_f32(H, I, grp, L.fc2.q.data(), L.fc2.s.data(), h_w_tmp.data(), nt);
      cpu_linear(S, H, I, mlp1.data(), I, h_w_tmp.data(), L.fc2_b.data(), kernels::VitAct::none,
                 x1.data(), H, nt);
      cpu_add_scaled(S, H, x_res.data(), x1.data(), L.ls2_gamma.data(), nt);
    }

    // 3. Drop CLS -> [M, 4*H] -> proj_in(GELU) -> proj_out
    std::vector<float> proj_h(static_cast<size_t>(M) * Ph);
    std::vector<float> out_f32(static_cast<size_t>(M) * T);
    cpu_dequant_s8_to_f32(Ph, 4 * H, grp, h_proj_in.q.data(), h_proj_in.s.data(), h_w_tmp.data(), nt);
    cpu_linear(M, Ph, 4 * H, x_res.data() + H, 4 * H, h_w_tmp.data(), nullptr, kernels::VitAct::gelu_erf,
               proj_h.data(), Ph, nt);
    cpu_dequant_s8_to_f32(T, Ph, grp, h_proj_out.q.data(), h_proj_out.s.data(), h_w_tmp.data(), nt);
    cpu_linear(M, T, Ph, proj_h.data(), Ph, h_w_tmp.data(), nullptr, kernels::VitAct::none,
               out_f32.data(), T, nt);

    out_bf16.resize(out_f32.size());
    for (size_t i = 0; i < out_f32.size(); ++i) out_bf16[i] = kernels::bf16_bits(out_f32[i]);
  }
};

Inkling2VisionEncoder::Inkling2VisionEncoder(sycl::queue *gpu_q, const std::string &pack_dir, bool cpu_offload,
                                             int threads)
    : impl_(std::make_unique<Impl>()) {
  if (!cpu_offload && gpu_q) {
    // Dedicated in-order queue with enable_profiling(): isolates HTTP-thread vision work from Model::queue()
    // AND satisfies oneDNN v3.13.2 + NEO 26.44 sycl_interop::execute() queue-property requirements.
    impl_->own_q.emplace(
        gpu_q->get_context(), gpu_q->get_device(),
        sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()});
    impl_->gpu_q = &*impl_->own_q;
  }
  impl_->cpu_offload = cpu_offload;
  impl_->threads = std::max(1, threads);
  impl_->load_pack(pack_dir);
}

Inkling2VisionEncoder::~Inkling2VisionEncoder() = default;
const Inkling2VisionConfig &Inkling2VisionEncoder::config() const { return impl_->cfg; }
const Inkling2VisionStats &Inkling2VisionEncoder::stats() const { return impl_->st; }

bool Inkling2VisionEncoder::encode_embeddings(const util::Image &img, int64_t max_pixels,
                                              std::vector<uint16_t> &out_bf16, int &out_ht, int &out_wt,
                                              double &encode_ms, std::string &err) {
  try {
    std::lock_guard<std::mutex> lk(impl_->encode_mu);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> pv;
    preprocess_inkling2(img, impl_->cfg, max_pixels, pv, out_ht, out_wt);
    std::vector<int32_t> idx4;
    std::vector<float> w4;
    build_inkling2_posemb_interp(out_ht, out_wt, impl_->cfg.posemb_grid_size, impl_->cfg.spatial_merge, idx4, w4);
    std::vector<float> cos_v, sin_v;
    build_inkling2_rope_2d(out_ht, out_wt, impl_->cfg.spatial_merge, impl_->cfg.head_dim(), impl_->cfg.rope_theta,
                           cos_v, sin_v);
    if (impl_->cpu_offload) {
      impl_->run_cpu(pv, out_ht, out_wt, idx4, w4, cos_v, sin_v, out_bf16);
    } else {
      impl_->run_gpu(pv, out_ht, out_wt, idx4, w4, cos_v, sin_v, out_bf16);
    }
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
  } catch (const std::exception &e) {
    err = e.what();
    return false;
  }
}

// ---- Host-RAM Embedding Ring Store (0.000 GiB GPU VRAM) -------------------------------------------------------------

struct Inkling2VisionStore::AllocState {
  struct CachedEmb {
    std::vector<uint16_t> emb;
    int ht = 0;
    int wt = 0;
  };
  core::MediaEmbLruCache<CachedEmb> emb_cache;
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

Inkling2VisionStore::Inkling2VisionStore(std::unique_ptr<Inkling2VisionEncoder> enc, int64_t vocab,
                                         int64_t max_pixels, int max_images)
    : enc_(std::move(enc)), vocab_(vocab), max_pixels_(max_pixels) {
  text_hidden_ = enc_->config().text_hidden;
  const int tile = enc_->config().tile_size();
  const int64_t max_rows_per_img =
      std::max<int64_t>(64, (max_pixels + int64_t(tile) * tile - 1) / (int64_t(tile) * tile) + 64);
  cap_rows_ = std::max<int64_t>(max_rows_per_img, max_rows_per_img * std::max(1, max_images));
  pool_.resize(static_cast<size_t>(cap_rows_) * text_hidden_, 0);
  alloc_ = std::make_shared<AllocState>(cap_rows_);
}

Inkling2VisionStore::~Inkling2VisionStore() = default;

bool Inkling2VisionStore::add_image(const util::Image &img, server::MediaHook::Tokens &out, int &status,
                                    std::string &err, uint64_t owner) {
  const core::MediaHash128 h = core::media_image_hash_128(
      img.rgb.data(), img.rgb.size(), img.w, img.h, "inkling2-emb-v1", max_pixels_);
  std::shared_ptr<const AllocState::CachedEmb> cached = alloc_->emb_cache.get(h);
  const bool cache_hit = (cached != nullptr);
  double enc_ms = 0.0;
  if (!cached) {
    auto fresh = std::make_shared<AllocState::CachedEmb>();
    if (!enc_->encode_embeddings(img, max_pixels_, fresh->emb, fresh->ht, fresh->wt, enc_ms, err)) {
      status = 400;
      return false;
    }
    const int64_t nt = static_cast<int64_t>(fresh->ht) * fresh->wt;
    if (nt <= 0 || nt > cap_rows_) {
      status = 400;
      err = "image requires " + std::to_string(nt) + " visual tokens, exceeding vision pool capacity " +
            std::to_string(cap_rows_);
      return false;
    }
    alloc_->emb_cache.put(h, fresh, fresh->emb.size() * sizeof(uint16_t));
    cached = std::move(fresh);
  }
  const int ht = cached->ht, wt = cached->wt;
  const int64_t n_tokens = static_cast<int64_t>(ht) * wt;
  if (n_tokens <= 0 || n_tokens > cap_rows_) {
    status = 400;
    err = "image requires " + std::to_string(n_tokens) + " visual tokens, exceeding vision pool capacity " +
          std::to_string(cap_rows_);
    return false;
  }

  int64_t base_row = -1;
  {
    std::unique_lock<std::mutex> lk(alloc_->mu);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while ((base_row = alloc_->try_alloc(n_tokens, owner)) < 0) {
      if (alloc_->cv.wait_until(lk, deadline) == std::cv_status::timeout) break;
    }
  }
  if (base_row < 0) {
    status = 503;
    err = "vision embedding pool busy; retry shortly";
    return false;
  }

  std::memcpy(pool_.data() + static_cast<size_t>(base_row) * text_hidden_, cached->emb.data(),
              cached->emb.size() * sizeof(uint16_t));

  out.base = vocab_ + base_row;
  out.count = static_cast<int>(n_tokens);
  out.explicit_ids.clear();
  auto st = alloc_;
  out.lease = std::shared_ptr<void>(static_cast<void *>(st.get()), [st, base_row, n_tokens, owner](void *) {
    st->release(base_row, n_tokens, owner);
  });

  if (cache_hit) {
    std::fprintf(stderr, "inkling2 vision: cache hit %dx%d -> %dx%d (%lld tokens, 0.0 ms, ViT skipped)\n",
                 img.w, img.h, wt, ht, static_cast<long long>(n_tokens));
  } else {
    std::fprintf(stderr, "inkling2 vision: encoded %dx%d -> %dx%d (%lld tokens) in %.1f ms (%s)\n",
                 img.w, img.h, wt, ht, static_cast<long long>(n_tokens), enc_ms,
                 enc_->stats().cpu_offload ? "CPU" : "GPU");
  }
  return true;
}

const uint16_t *Inkling2VisionStore::row_ptr(int64_t row) const {
  if (row < 0 || row >= cap_rows_) vfail("vision row out of range: " + std::to_string(row));
  return pool_.data() + static_cast<size_t>(row) * text_hidden_;
}

}  // namespace xenithium::arch::inkling2
