// SPDX-License-Identifier: Apache-2.0
// Clean-room Apache-2.0 Inkling-2-Mini -> B-Line Cascade 3 (nemotron_h) Post-Backbone Vision Graft.
// Matches Cascade3PostVisionGraft V1/V2 (PostReadoutBlock) and V3 (~39.50 MB BF16, 19.74M params):
//   - 2L Visual Self-Attention spatial mixer (d_vis=512, 8H, SwiGLU 1024) run ONCE per image.
//   - V3: 3L Post-Backbone Multimodal Transformer Decoder (d_dec=512, Causal SA w/ per-slot host KV
//     cache + 8H Visual Cross-Attention + SwiGLU 896, bottleneck 2688->512->2688) sitting strictly
//     between Cascade-3 frozen norm_f(h_51) and frozen lm_head.
//   - V1/V2 legacy: 3L stateless PostReadoutBlock (d_model=2688, d_ca=512, SwiGLU 384).
//   - 0 visual tokens in Mamba-2/KV cache, 0.000 GiB GPU VRAM overhead, 0.0% text-only overhead.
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

struct PostVisionGraftConfig {
  int n_layers = 3;
  int vis_layers = 2;
  int in_dim = 2304;
  int d_vis = 512;
  int vis_heads = 8;
  int vis_ff = 1024;
  int d_model = 2688;
  int d_ca = 512;
  int d_dec = 512;
  int n_heads = 8;
  int d_ff = 384;
  int pos_dim = 256;
  int prompt_ctx_tokens = 1;
  int vit_downsample_r = 1;
  bool causal_self_attn = false;
  float eps = 1e-6f;
  int32_t image_token_id = 998;                       // Cascade-3 placeholder token <SPECIAL_998>
  std::vector<int32_t> marker_tokens = {1091, 5881, 1093};  // Cascade-3 tokens for "[Image]"
};

struct PostVisionGraftStats {
  double load_seconds = 0.0;
  size_t host_bytes = 0;
  int64_t num_parameters = 0;
};

// Precomputed per-image cross-attention K/V cache across all n_layers readout blocks (host RAM, 0 B VRAM).
struct CachedVisualKV {
  int ht = 0;
  int wt = 0;
  int nv = 0;
  int n_layers = 0;
  int n_heads = 0;
  int head_dim = 0;
  // Each layer_k[b], layer_v[b] has shape [n_heads, nv, head_dim] in FP32 (BF16-exact values).
  std::vector<std::vector<float>> layer_k;
  std::vector<std::vector<float>> layer_v;
};

// Per-slot Causal Self-Attention KV cache for V3 PostDecoderLayer (host RAM, 0 B GPU VRAM).
// Layout: layer_k[b], layer_v[b] are row-major [len, n_heads * head_dim] so append & speculative
// rollback truncate() are O(1) without reallocation.
struct PostVisionSaCache {
  int n_layers = 0;
  int n_heads = 0;
  int head_dim = 0;
  int len = 0;
  std::vector<std::vector<float>> layer_k;
  std::vector<std::vector<float>> layer_v;

  void clear() {
    len = 0;
    for (auto &k : layer_k) k.clear();
    for (auto &v : layer_v) v.clear();
  }

  void truncate(int new_len) {
    if (new_len < 0) new_len = 0;
    if (new_len >= len) return;
    len = new_len;
    const size_t keep_elems =
        static_cast<size_t>(new_len) * static_cast<size_t>(n_heads) * static_cast<size_t>(head_dim);
    for (auto &k : layer_k) k.resize(keep_elems);
    for (auto &v : layer_v) v.resize(keep_elems);
  }
};

// Auto-discover graft checkpoint file:
// explicit file/dir -> <model_dir>/vision-graft/cascade3_inkling_vision_graft_v1.safetensors
// -> <model_dir>/vision-bridge/cascade3_inkling_vision_graft_v1.safetensors
// -> <model_dir>/Vision-Graft/cascade3_inkling_vision_graft_v1.safetensors
// -> <model_dir>/cascade3_inkling_vision_graft_v1.safetensors
// -> <model_dir>/../Vision-Graft/cascade3_inkling_vision_graft_v1.safetensors
// -> <model_dir>/../cascade3-vision-graft/cascade3_inkling_vision_graft_v1.safetensors
// -> <model_dir>/../cascade3-vision-bridge/cascade3_inkling_vision_graft_v1.safetensors
std::string resolve_cascade3_vision_bridge_file(const std::string &model_dir, const std::string &bridge_opt);
std::string resolve_dory2_vision_bridge_file(const std::string &model_dir, const std::string &bridge_opt);

// Exact 2D sinusoidal positional encoding [ht * wt, pos_dim] over normalized [0, 1] grid coordinates.
void make_2d_sincos(int ht, int wt, int pos_dim, std::vector<float> &out);

struct PostVisionThreadPool;

class Cascade3PostVisionGraft {
 public:
  // Load from a safetensors file path (or directory containing cascade3_inkling_vision_graft_v1.safetensors).
  explicit Cascade3PostVisionGraft(const std::string &path, int threads = 16);
  ~Cascade3PostVisionGraft();
  Cascade3PostVisionGraft(const Cascade3PostVisionGraft &) = delete;
  Cascade3PostVisionGraft &operator=(const Cascade3PostVisionGraft &) = delete;

  const PostVisionGraftConfig &config() const { return cfg_; }
  const PostVisionGraftStats &stats() const { return stats_; }

  // Run visual stem (vis_mean centering + LayerNorm + vis_in_proj + 2D sincos pos_proj) +
  // vis_layers VisualSelfAttnLayer spatial mixer + per-block K/V precomputation ONCE per image.
  // vis_feats_bf16: [ht * wt, in_dim] BF16. Runs on CPU (0.000 GiB GPU VRAM, OpenMP-threaded).
  void encode_visual_kv(const uint16_t *vis_feats_bf16, int ht, int wt, CachedVisualKV &out_kv) const;

  // Run n_layers PostDecoderLayer (V3 w/ optional per-slot Causal SA KV cache) or legacy V1/V2
  // PostReadoutBlock strictly between frozen norm_f(h_51) and frozen lm_head.
  // h_norm_bf16: [rows, d_model] BF16; out_bf16: [rows, d_model] BF16 (may alias h_norm_bf16).
  // Supports 1 or more images concatenated seamlessly along the visual-token axis.
  // When kv_list is empty, performs an exact bit-identical copy (text-only bypass, sa_cache untouched).
  void forward_from_kv(const uint16_t *h_norm_bf16, int rows,
                       const std::vector<const CachedVisualKV *> &kv_list,
                       uint16_t *out_bf16,
                       PostVisionSaCache *sa_cache = nullptr) const;

 private:
  struct VisMixerLayer {
    std::vector<float> norm1;      // [d_vis]
    std::vector<float> qkv;        // [3 * d_vis, d_vis]
    std::vector<float> proj;       // [d_vis, d_vis]
    std::vector<float> norm2;      // [d_vis]
    std::vector<float> gate_proj;  // [vis_ff, d_vis]
    std::vector<float> up_proj;    // [vis_ff, d_vis]
    std::vector<float> down_proj;  // [d_vis, vis_ff]
  };

  struct ReadoutBlock {
    std::vector<float> q_norm;   // [d_model]
    std::vector<float> kv_norm;  // [d_vis]
    std::vector<float> q_proj;   // [d_ca, d_model]
    std::vector<float> k_proj;   // [d_ca, d_vis]
    std::vector<float> v_proj;   // [d_ca, d_vis]
    std::vector<float> o_proj;   // [d_model, d_ca]
    std::vector<float> ff_norm;  // [d_model]
    std::vector<float> ff_gate;  // [d_ff, d_model]
    std::vector<float> ff_up;    // [d_ff, d_model]
    std::vector<float> ff_down;  // [d_model, d_ff]
  };

  struct DecoderBlock {
    std::vector<float> sa_norm;     // [d_dec]
    std::vector<float> sa_qkv;      // [3 * d_dec, d_dec]
    std::vector<float> sa_proj;     // [d_dec, d_dec]
    std::vector<float> ca_q_norm;   // [d_dec]
    std::vector<float> ca_kv_norm;  // [d_vis]
    std::vector<float> ca_q;        // [d_dec, d_dec]
    std::vector<float> ca_k;        // [d_dec, d_vis]
    std::vector<float> ca_v;        // [d_dec, d_vis]
    std::vector<float> ca_o;        // [d_dec, d_dec]
    std::vector<float> ff_norm;     // [d_dec]
    std::vector<float> ff_gate;     // [d_ff, d_dec]
    std::vector<float> ff_up;       // [d_ff, d_dec]
    std::vector<float> ff_down;     // [d_dec, d_ff]
  };

  PostVisionGraftConfig cfg_;
  PostVisionGraftStats stats_;
  int threads_ = 16;
  std::unique_ptr<PostVisionThreadPool> pool_;

  std::vector<float> vis_mean_;     // [in_dim] FP32
  std::vector<float> vis_in_ln_w_;  // [in_dim]
  std::vector<float> vis_in_ln_b_;  // [in_dim]
  std::vector<float> vis_in_proj_;  // [d_vis, in_dim]
  std::vector<float> pos_proj_;     // [d_vis, pos_dim]
  std::vector<VisMixerLayer> vis_mixer_;
  std::vector<ReadoutBlock> blocks_;
  std::vector<float> h_in_norm_;    // [d_model] (V3)
  std::vector<float> h_in_proj_;    // [d_dec, d_model] (V3)
  std::vector<DecoderBlock> dec_blocks_;  // (V3)
  std::vector<float> h_out_norm_;   // [d_dec] (V3)
  std::vector<float> h_out_proj_;   // [d_model, d_dec] (V3)
};

// Host-RAM per-image CachedVisualKV lease store for B-Line Cascade 3 (0.000 GiB GPU VRAM).
// Pairs any 2304-dim Inkling2VisionEncoder callback with Cascade3PostVisionGraft.
class Cascade3VisionStore {
 public:
  using EncodeFn = std::function<bool(const util::Image &img, int64_t max_pixels,
                                      std::vector<uint16_t> &out_2304_bf16,
                                      int &out_ht, int &out_wt, double &encode_ms, std::string &err)>;

  Cascade3VisionStore(EncodeFn encode_fn, std::unique_ptr<Cascade3PostVisionGraft> graft,
                      int64_t vocab, int64_t max_pixels, int max_images);
  ~Cascade3VisionStore();
  Cascade3VisionStore(const Cascade3VisionStore &) = delete;
  Cascade3VisionStore &operator=(const Cascade3VisionStore &) = delete;

  int64_t vocab() const { return vocab_; }
  int max_images() const { return max_images_; }
  int out_dim() const { return graft_->config().d_model; }
  int64_t max_pixels() const { return max_pixels_; }
  const PostVisionGraftConfig &graft_config() const { return graft_->config(); }
  const PostVisionGraftStats &graft_stats() const { return graft_->stats(); }
  const Cascade3PostVisionGraft &graft() const { return *graft_; }

  // Real Cascade-3 token ID substituted into the backbone embedding when a virtual image handle
  // token (vocab + img_slot) is consumed during prefill (0 visual tokens in Mamba-2/KV cache).
  int32_t substitute_token_id() const {
    const auto &m = graft_->config().marker_tokens;
    return m.empty() ? graft_->config().image_token_id : m.back();
  }

  bool add_image(const util::Image &img, server::MediaHook::Tokens &out, int &status, std::string &err,
                 uint64_t owner = 0);

  // Thread-safe lookup of precomputed CachedVisualKV by slot index (tok - vocab).
  std::shared_ptr<const CachedVisualKV> get_visual_kv(int64_t img_slot) const;

 private:
  struct AllocState;
  EncodeFn encode_fn_;
  std::unique_ptr<Cascade3PostVisionGraft> graft_;
  int64_t vocab_ = 0;
  int64_t max_pixels_ = 518400;
  int max_images_ = 16;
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
  int32_t image_token() const override { return store_.graft_config().image_token_id; }
  int64_t max_pixels() const override { return store_.max_pixels(); }
  int32_t pad_token(int64_t) const override { return store_.graft_config().image_token_id; }
  std::string media_tag() const override { return "cascade3"; }

 private:
  Cascade3VisionStore &store_;
  util::VideoTools tools_;
};

}  // namespace xenithium::arch::nemotron_h
