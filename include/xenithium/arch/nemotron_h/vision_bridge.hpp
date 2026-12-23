// SPDX-License-Identifier: Apache-2.0
// Clean-room Apache-2.0 Inkling-2-Mini -> B-Line Cascade 3 (nemotron_h) Vision Bridge.
// Projects frozen Inkling2VisionEncoder embeddings [ht * wt, 2304] into Cascade 3's
// frozen embedding space [ht * (wt + 1) + 1, 2688] with learned 2D layout markers
// (vision_start_emb, vision_row_sep_emb, vision_end_emb) at 0.000 GiB GPU VRAM overhead.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/server/server.hpp"
#include "xenithium/util/image.hpp"
#include "xenithium/util/video.hpp"

namespace xenithium::arch::nemotron_h {

struct VisionBridgeConfig {
  int in_dim = 2304;
  int out_dim = 2688;
  int hidden_dim = 1792;
  float target_rms = 0.01451f;
  float eps = 1e-6f;
  int32_t image_token_id = 998;  // Cascade-3 unused special token <SPECIAL_998>
};

struct VisionBridgeStats {
  double load_seconds = 0.0;
  size_t host_bytes = 0;
  int64_t num_parameters = 0;
};

// Auto-discover bridge checkpoint file:
// explicit file/dir -> <model_dir>/vision-bridge/cascade3_inkling_vision_graft_v1.safetensors
// -> <model_dir>/cascade3_inkling_vision_graft_v1.safetensors
// -> <model_dir>/../cascade3-vision-bridge/cascade3_inkling_vision_graft_v1.safetensors
std::string resolve_cascade3_vision_bridge_file(const std::string &model_dir, const std::string &bridge_opt);

class Cascade3VisionBridge {
 public:
  // Load from a safetensors file path (or directory containing cascade3_inkling_vision_graft_v1.safetensors).
  explicit Cascade3VisionBridge(const std::string &path, int threads = 16);
  ~Cascade3VisionBridge();
  Cascade3VisionBridge(const Cascade3VisionBridge &) = delete;
  Cascade3VisionBridge &operator=(const Cascade3VisionBridge &) = delete;

  const VisionBridgeConfig &config() const { return cfg_; }
  const VisionBridgeStats &stats() const { return stats_; }

  // Number of output visual rows for a (ht, wt) Inkling2 vision token grid:
  // 1 (start) + ht * wt (patches) + (ht - 1) (row seps) + 1 (end) = ht * (wt + 1) + 1.
  static int64_t output_tokens(int ht, int wt) {
    return (ht > 0 && wt > 0) ? (static_cast<int64_t>(ht) * (static_cast<int64_t>(wt) + 1) + 1) : 0;
  }

  // Exact BF16 projection matching Cascade3InklingVisionBridge.forward():
  //   x = RMSNorm(vis_feats, pre_norm, eps)
  //   y = RMSNorm(res_proj(x) + down_proj(silu(gate_proj(x)) * up_proj(x)), post_norm, eps)
  //   out = [vision_start_emb, y[0], vision_row_sep_emb, y[1], ..., y[ht-1], vision_end_emb]
  // Runs on CPU (0.000 GiB GPU VRAM, OpenMP-threaded).
  void project(const uint16_t *vis_feats_bf16, int ht, int wt, std::vector<uint16_t> &out_bf16) const;

 private:
  VisionBridgeConfig cfg_;
  VisionBridgeStats stats_;
  int threads_ = 16;

  // Weights stored in FP32 for fast AVX/OpenMP CPU projection (~77 MB host RAM, 0 GPU VRAM)
  std::vector<float> pre_norm_;
  std::vector<float> res_proj_;   // [out_dim, in_dim]
  std::vector<float> gate_proj_;  // [hidden_dim, in_dim]
  std::vector<float> up_proj_;    // [hidden_dim, in_dim]
  std::vector<float> down_proj_;  // [out_dim, hidden_dim]
  std::vector<float> post_norm_;
  std::vector<uint16_t> start_emb_;    // [out_dim] BF16
  std::vector<uint16_t> row_sep_emb_;  // [out_dim] BF16
  std::vector<uint16_t> end_emb_;      // [out_dim] BF16
};

// Host-RAM visual embedding ring store for B-Line Cascade 3 (0.000 GiB GPU VRAM).
// Pairs any 2304-dim Inkling2VisionEncoder callback with Cascade3VisionBridge (2304 -> 2688).
class Cascade3VisionStore {
 public:
  using EncodeFn = std::function<bool(const util::Image &img, int64_t max_pixels,
                                      std::vector<uint16_t> &out_2304_bf16,
                                      int &out_ht, int &out_wt, double &encode_ms, std::string &err)>;

  Cascade3VisionStore(EncodeFn encode_fn, std::unique_ptr<Cascade3VisionBridge> bridge,
                      int64_t vocab, int64_t max_pixels, int max_images, int tile_size = 40);
  ~Cascade3VisionStore();
  Cascade3VisionStore(const Cascade3VisionStore &) = delete;
  Cascade3VisionStore &operator=(const Cascade3VisionStore &) = delete;

  int64_t vocab() const { return vocab_; }
  int64_t capacity_rows() const { return cap_rows_; }
  int out_dim() const { return out_dim_; }
  int64_t max_pixels() const { return max_pixels_; }
  const VisionBridgeConfig &bridge_config() const { return bridge_->config(); }
  const VisionBridgeStats &bridge_stats() const { return bridge_->stats(); }

  bool add_image(const util::Image &img, server::MediaHook::Tokens &out, int &status, std::string &err,
                 uint64_t owner = 0);

  const uint16_t *row_ptr(int64_t row) const;

 private:
  struct AllocState;
  EncodeFn encode_fn_;
  std::unique_ptr<Cascade3VisionBridge> bridge_;
  int64_t vocab_ = 0;
  int64_t max_pixels_ = 1048576;
  int64_t cap_rows_ = 0;
  int out_dim_ = 2688;
  std::vector<uint16_t> pool_;  // [cap_rows_][out_dim_] BF16 in host RAM
  std::shared_ptr<AllocState> alloc_;
};

class Cascade3MediaHook final : public server::MediaHook {
 public:
  explicit Cascade3MediaHook(Cascade3VisionStore &store, const std::string &vision_ffmpeg = {}) : store_(store) {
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
  int32_t image_token() const override { return store_.bridge_config().image_token_id; }
  int64_t max_pixels() const override { return store_.max_pixels(); }
  int32_t pad_token(int64_t) const override { return store_.bridge_config().image_token_id; }

 private:
  Cascade3VisionStore &store_;
  util::VideoTools tools_;
};

}  // namespace xenithium::arch::nemotron_h
