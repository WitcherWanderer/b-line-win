// SPDX-License-Identifier: Apache-2.0
// B-Line universal native C++20/SYCL/oneDNN DeepSeek-V4.1 Vision Tower (MIT-licensed weights).
// Architecture: 32L ViT (hidden=1024, heads=16, head_dim=64, SwiGLU inter=2816, 14x14 patch,
// 2D NeoX RoPE, RMSNorm eps=1e-6) + optional 3x3 channel-major Aligner (9216 -> 5120 -> 5120, GELU).
// Supports BOTH:
//   - Standalone ViT-only packs (~406 MiB Q8-g128, for universal grafting onto any model)
//   - Full ViT+Aligner packs (~478 MiB Q8-g128, for native DeepSeek-V4.1 V2 serving)
//   - --vision 1 (GPU Q8-g128 via Battlemage oneDNN/SYCL) AND --vision-cpu 1 (0.000 GiB GPU VRAM)
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/util/image.hpp"

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace xenithium::vision {

struct Ds41VisionConfig {
  int layers = 32;
  int hidden = 1024;
  int heads = 16;
  int intermediate = 2816;
  int patch_size = 14;
  int downsample_ratio = 3;
  int max_image_tokens = 1024;
  int64_t min_pixels = 295936;
  float max_wh_ratio = 0.0f;  // <= 0 means null / disabled
  float rope_theta = 10000.0f;
  float rms_norm_eps = 1e-6f;
  bool has_aligner = false;
  int aligner_dim = 0;  // 5120 when has_aligner == true
  int group = 128;

  int head_dim() const { return hidden / heads; }
  int patch_dim() const { return 3 * patch_size * patch_size; }  // 588
  int aligner_in_dim() const { return hidden * downsample_ratio * downsample_ratio; }  // 9216
};

struct Ds41VisionStats {
  bool cpu_offload = false;
  bool has_aligner = false;
  double load_seconds = 0.0;
  size_t gpu_bytes = 0;  // 0 in --vision-cpu 1 mode
  size_t host_bytes = 0;
  int layers = 0;
  int q8_modules = 0;
  int bf16_tensors = 0;
};

struct Ds41GridPlan {
  int n_vit_h = 0;
  int n_vit_w = 0;
  int n_llm_h = 0;
  int n_llm_w = 0;
  int best_height = 0;
  int best_width = 0;
  int vit_patches() const { return n_vit_h * n_vit_w; }
  int llm_image_tokens() const { return n_llm_h * n_llm_w; }
  int total_span_tokens() const { return n_llm_h * (n_llm_w + 1) + 2; }
};

// Host-testable math helpers (exact port of DeepSeek-V4.1 MIT vision.py & image_processor.py):
Ds41GridPlan plan_ds41_image_grid(int width, int height, const Ds41VisionConfig &cfg);

// Centered antialiased bicubic fit + (127, 127, 127) pad + (x/255 - 0.5)/0.5 + [P, 3*14*14] channel-first patchify.
void preprocess_ds41_image(const util::Image &img, const Ds41VisionConfig &cfg,
                           std::vector<float> &patches_f32, Ds41GridPlan &plan);

// Exact 2D NeoX RoPE tables: cos_v, sin_v of shape [n_vit_h * n_vit_w, hd / 2]
// (first hd/4 = row frequencies, second hd/4 = col frequencies; matches kernels::vit_rope).
void build_ds41_rope_2d(int n_vit_h, int n_vit_w, int hd, float rope_theta,
                        std::vector<float> &cos_v, std::vector<float> &sin_v);

// Exact 3x3 channel-major zero-padded unfold (F.pad(0, -n_w%r, 0, -n_h%r) + F.unfold(r, stride=r)):
// in_vit: [n_vit_h * n_vit_w, hidden] -> out: [n_llm_h * n_llm_w, hidden * r * r] where col = c*r*r + dr*r + dc.
void unfold_ds41_3x3_f32(const float *in_vit, int n_vit_h, int n_vit_w, int hidden, int r,
                         std::vector<float> &out, int &n_llm_h, int &n_llm_w);

class DeepSeekV41VisionEncoder {
 public:
  // gpu_q may be nullptr when cpu_offload == true (0.000 GiB GPU VRAM).
  DeepSeekV41VisionEncoder(sycl::queue *gpu_q, const std::string &pack_dir, bool cpu_offload, int threads = 16);
  ~DeepSeekV41VisionEncoder();
  DeepSeekV41VisionEncoder(const DeepSeekV41VisionEncoder &) = delete;
  DeepSeekV41VisionEncoder &operator=(const DeepSeekV41VisionEncoder &) = delete;

  const Ds41VisionConfig &config() const;
  const Ds41VisionStats &stats() const;

  // Universal ViT-only output: [n_vit_h * n_vit_w, hidden(1024)] BF16 embeddings (works on BOTH vit-only & full packs).
  bool encode_vit(const util::Image &img, std::vector<uint16_t> &out_bf16,
                  int &n_vit_h, int &n_vit_w, double &encode_ms, std::string &err);

  // Direct patch input [n_vit_h * n_vit_w, 588] FP32 (for exact golden parity testing independent of resize).
  bool encode_vit_patches(const float *patches_f32, int n_vit_h, int n_vit_w,
                          std::vector<uint16_t> &out_bf16, double &encode_ms, std::string &err);

  // Native DeepSeek-V4.1 ViT+Aligner output: [n_llm_h * n_llm_w, aligner_dim(5120)] BF16 (requires has_aligner == true).
  bool encode_aligned(const util::Image &img, std::vector<uint16_t> &out_bf16,
                      int &n_llm_h, int &n_llm_w, double &encode_ms, std::string &err);

  bool encode_aligned_patches(const float *patches_f32, int n_vit_h, int n_vit_w,
                              std::vector<uint16_t> &out_bf16, int &n_llm_h, int &n_llm_w,
                              double &encode_ms, std::string &err);

  // Special token embeddings [aligner_dim] BF16 (empty when has_aligner == false).
  const std::vector<uint16_t> &image_start() const;
  const std::vector<uint16_t> &image_newline() const;
  const std::vector<uint16_t> &image_end() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace xenithium::vision
