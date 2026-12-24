// SPDX-License-Identifier: Apache-2.0
// B-Line shared Inkling2 Vision Tower (23-layer ViT, 20x20 patch, 2x2 merger, 4096->2304 MLP).
// Reusable across BOTH B-Line Mini (inkling2) and B-Line Cascade 3 (nemotron_h + 2304->2688 bridge).
// Supports --vision 1 (GPU Q8-g128, ~0.35 GiB VRAM) and --vision-cpu 1 (CPU offload, 0.000 GiB VRAM).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/server/server.hpp"
#include "xenithium/util/image.hpp"
#include "xenithium/util/video.hpp"

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace xenithium::arch::inkling2 {

struct Inkling2VisionConfig {
  int hidden = 1024;
  int intermediate = 4096;
  int heads = 16;
  int layers = 23;
  int patch_size = 20;
  int spatial_merge = 2;
  int posemb_grid_size = 32;
  int projection_hidden_dim = 4096;
  int text_hidden = 2304;
  float rope_theta = 10000.0f;
  float layer_norm_eps = 1e-5f;
  int32_t image_token_id = 200054;
  int group = 128;

  int head_dim() const { return hidden / heads; }
  int patch_dim() const { return 3 * patch_size * patch_size; }
  int tile_size() const { return patch_size * spatial_merge; }
  int64_t scratch_bytes(int64_t max_pixels) const {
    const int64_t tiles = (max_pixels + int64_t(tile_size()) * tile_size() - 1) / (int64_t(tile_size()) * tile_size());
    const int64_t seq = tiles * int64_t(spatial_merge) * spatial_merge + 1;
    // Dequant staging (max 4096x4096 bf16 = 32 MiB) + activation buffers for seq tokens
    const int64_t w_tmp = int64_t(projection_hidden_dim) * int64_t(spatial_merge * spatial_merge * hidden) * 2;
    const int64_t act = seq * (int64_t(patch_dim()) * 2 + int64_t(hidden) * (4 + 2 * 6 + 6) +
                               int64_t(intermediate) * 2 + int64_t(head_dim()) * 4) +
                        tiles * (int64_t(projection_hidden_dim) * 2 + int64_t(text_hidden) * 2);
    return w_tmp + act;
  }
};

struct Inkling2VisionStats {
  bool cpu_offload = false;
  double load_seconds = 0.0;
  size_t gpu_bytes = 0;   // 0 in --vision-cpu 1 mode
  size_t host_bytes = 0;
  int layers = 0;
  int bf16_modules = 0;
  int q8_modules = 0;
};

// Auto-discover vision pack directory: explicit -> <model_dir>/vision -> <model_dir> -> sibling bline-mini-vision-q8
std::string resolve_inkling2_vision_dir(const std::string &model_dir, const std::string &vision_model);

// Host-testable math helpers (exact Inkling2ImageProcessor + Inkling2VisionEmbeddings + 2D Axial Pairwise RoPE)
void preprocess_inkling2(const util::Image &img, const Inkling2VisionConfig &cfg, int64_t max_pixels,
                         std::vector<float> &pv_f32, int &ht, int &wt);
void build_inkling2_posemb_interp(int ht, int wt, int grid_size, int spatial_merge,
                                  std::vector<int32_t> &idx4, std::vector<float> &w4);
void build_inkling2_rope_2d(int ht, int wt, int spatial_merge, int hd, float rope_theta,
                            std::vector<float> &cos_v, std::vector<float> &sin_v);

class Inkling2VisionEncoder {
 public:
  // gpu_q may be nullptr when cpu_offload == true (0.000 GiB GPU VRAM).
  Inkling2VisionEncoder(sycl::queue *gpu_q, const std::string &pack_dir, bool cpu_offload, int threads = 16);
  ~Inkling2VisionEncoder();
  Inkling2VisionEncoder(const Inkling2VisionEncoder &) = delete;
  Inkling2VisionEncoder &operator=(const Inkling2VisionEncoder &) = delete;

  const Inkling2VisionConfig &config() const;
  const Inkling2VisionStats &stats() const;

  // Primary reusable API (used directly by both B-Line Mini and B-Line Cascade 3):
  // Encodes an RGB image into [out_ht * out_wt, text_hidden(2304)] BF16 embeddings.
  bool encode_embeddings(const util::Image &img, int64_t max_pixels, std::vector<uint16_t> &out_bf16,
                         int &out_ht, int &out_wt, double &encode_ms, std::string &err);

  // Alias matching PixtralVisionEncoder::encode_image()
  bool encode_image(const util::Image &img, int64_t max_pixels, std::vector<uint16_t> &out_bf16,
                    int &out_ht, int &out_wt, double &encode_ms, std::string &err) {
    return encode_embeddings(img, max_pixels, out_bf16, out_ht, out_wt, encode_ms, err);
  }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Host-RAM image embedding ring store (0.000 GiB GPU VRAM).
class Inkling2VisionStore {
 public:
  Inkling2VisionStore(std::unique_ptr<Inkling2VisionEncoder> enc, int64_t vocab, int64_t max_pixels, int max_images);
  ~Inkling2VisionStore();
  Inkling2VisionStore(const Inkling2VisionStore &) = delete;
  Inkling2VisionStore &operator=(const Inkling2VisionStore &) = delete;

  int64_t vocab() const { return vocab_; }
  int64_t capacity_rows() const { return cap_rows_; }
  int text_hidden() const { return text_hidden_; }
  int64_t max_pixels() const { return max_pixels_; }
  const Inkling2VisionConfig &config() const { return enc_->config(); }
  const Inkling2VisionStats &stats() const { return enc_->stats(); }
  Inkling2VisionEncoder &encoder() { return *enc_; }

  bool add_image(const util::Image &img, server::MediaHook::Tokens &out, int &status, std::string &err,
                 uint64_t owner = 0);

  const uint16_t *row_ptr(int64_t row) const;

 private:
  struct AllocState;
  std::unique_ptr<Inkling2VisionEncoder> enc_;
  int64_t vocab_ = 0;
  int64_t max_pixels_ = 1600LL * 1600LL;
  int64_t cap_rows_ = 0;
  int text_hidden_ = 2304;
  std::vector<uint16_t> pool_;  // [cap_rows_][text_hidden_] BF16 on host
  std::shared_ptr<AllocState> alloc_;
};

class Inkling2MediaHook final : public server::MediaHook {
 public:
  explicit Inkling2MediaHook(Inkling2VisionStore &store, const std::string &vision_ffmpeg = {}) : store_(store) {
    if (!vision_ffmpeg.empty()) {
      std::string why;
      (void)util::find_video_tools(vision_ffmpeg, tools_, why);
    }
  }
  bool add_image(const util::Image &img, Tokens &out, int &status, std::string &err, uint64_t owner = 0) override {
    return store_.add_image(img, out, status, err, owner);
  }
  bool decode_image_aux(const std::string &bytes, util::Image &out, std::string &err) override {
    if (tools_.ffmpeg.empty()) return false;
    return util::decode_image_ffmpeg(bytes, tools_, 120.0, out, err);
  }
  int32_t image_token() const override { return store_.config().image_token_id; }
  int64_t max_pixels() const override { return store_.max_pixels(); }
  int32_t pad_token(int64_t) const override { return store_.config().image_token_id; }
  std::string media_tag() const override { return "inkling2"; }

 private:
  Inkling2VisionStore &store_;
  util::VideoTools tools_;
};

}  // namespace xenithium::arch::inkling2
