#pragma once
// Native 2-matrix ReLU^2 Sparse MoE GPU kernels (up_proj + down_proj, topk=6)
// for B-Line Cascade 3 (NemotronHForCausalLM):
//   - Tier 1: NVFP4 (E2M1 + FP8 E4M3/16 + amax/2688) VNNI-2 zero-transpose ESIMD XMX
//   - Tier 2/3: GGML IQ3_S (110 B/256) & IQ2_S (82 B/256) SOA-16 BF16-XOR ESIMD XMX

#include "../nemochonk/iq_grids.hpp"
#include "iq2xs_grid.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <sycl/sycl.hpp>
#include <system_error>

namespace xenithium::arch::nemotron_h {

using bf16 = sycl::ext::oneapi::bfloat16;

enum class MoeFmt : uint8_t {
  nvfp4 = 0,
  iq3s = 1,
  iq2s = 2,
  iq2xxs = 3,
  iq2xs = 4,
};

inline size_t iq_block_bytes_for(MoeFmt fmt) {
  if (fmt == MoeFmt::iq3s) return 110;
  if (fmt == MoeFmt::iq2s) return 82;
  if (fmt == MoeFmt::iq2xxs) return 66;
  return 0;
}

inline size_t iq_row_bytes_for(MoeFmt fmt, int cols) {
  return static_cast<size_t>((cols + 255) / 256) * iq_block_bytes_for(fmt);
}

inline uint16_t u8_to_bf16_bits(uint8_t v) {
  float f = static_cast<float>(v);
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

inline void build_iq3s_grid_bf16(uint64_t out[512]) {
  for (int i = 0; i < 512; ++i) {
    const uint32_t g = xenithium::nemochonk::iq::kIq3sGrid[i];
    out[i] = static_cast<uint64_t>(u8_to_bf16_bits((g >> 0) & 0xffu)) |
             (static_cast<uint64_t>(u8_to_bf16_bits((g >> 8) & 0xffu)) << 16) |
             (static_cast<uint64_t>(u8_to_bf16_bits((g >> 16) & 0xffu)) << 32) |
             (static_cast<uint64_t>(u8_to_bf16_bits((g >> 24) & 0xffu)) << 48);
  }
}

inline void build_iq2s_grid_bf16(uint64_t out[2048]) {
  for (int i = 0; i < 1024; ++i) {
    const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[i];
    uint64_t lo = 0, hi = 0;
    for (int j = 0; j < 4; ++j) {
      lo |= static_cast<uint64_t>(u8_to_bf16_bits((g >> (8 * j)) & 0xffu)) << (16 * j);
      hi |= static_cast<uint64_t>(u8_to_bf16_bits((g >> (8 * (j + 4))) & 0xffu)) << (16 * j);
    }
    out[2 * i + 0] = lo;
    out[2 * i + 1] = hi;
  }
}

// Lossless NVFP4 VNNI-2 tile repack: [E, N, K/2] + [E, N, K/16] -> [E, N/16, K/16, 128] + [E, N/16, K/16, 16] (+0 B VRAM).

inline void build_iq2xs_grid_bf16(uint64_t out[1024]) {
  for (int i = 0; i < 512; ++i) {
    const uint64_t g = kIq2xsGrid[i];
    uint64_t lo = 0, hi = 0;
    for (int j = 0; j < 4; ++j) {
      lo |= static_cast<uint64_t>(u8_to_bf16_bits((g >> (8 * j)) & 0xffu)) << (16 * j);
      hi |= static_cast<uint64_t>(u8_to_bf16_bits((g >> (8 * (j + 4))) & 0xffu)) << (16 * j);
    }
    out[2 * i + 0] = lo;
    out[2 * i + 1] = hi;
  }
}

inline void build_iq2xxs_grid_bf16(uint64_t out[512]) {
  for (int i = 0; i < 256; ++i) {
    const uint64_t g = xenithium::nemochonk::iq::kIq2xxsGrid[i];
    uint64_t lo = 0, hi = 0;
    for (int j = 0; j < 4; ++j) {
      lo |= static_cast<uint64_t>(u8_to_bf16_bits((g >> (8 * j)) & 0xffu)) << (16 * j);
      hi |= static_cast<uint64_t>(u8_to_bf16_bits((g >> (8 * (j + 4))) & 0xffu)) << (16 * j);
    }
    out[2 * i + 0] = lo;
    out[2 * i + 1] = hi;
  }
}

inline void build_iq2xs_signs_u8(uint8_t out[128]) {
  for (int i = 0; i < 128; ++i) out[i] = xenithium::nemochonk::iq::kSignsIq2xs[i];
}

void pack_nvfp4_vnni2(const uint8_t *src_w, const uint8_t *src_s,
                      uint8_t *dst_w, uint8_t *dst_s,
                      int n_exp, int N, int K);

// Lossless SOA-16 tile repack for IQ3_S/IQ2_S: [E, N, nb, blk] -> [E, N/16, nb, blk/2, 16] uint16 (+0 B VRAM).
void repack_iq_soa16(const uint8_t *src, uint8_t *dst,
                     int n_exp, int out_dim, int nb, int blk_bytes);

// Auto-detect per-layer MoE shard format (nvfp4 / iq3s / iq2s).
inline bool detect_layer_moe_fmt(const std::string &model_dir, int layer, MoeFmt &out_fmt, std::string &out_path) {
  struct Cand { MoeFmt fmt; const char *tag; };
  static constexpr Cand kCands[5] = {
    {MoeFmt::nvfp4,  "nvfp4"},
    {MoeFmt::iq3s,   "iq3s"},
    {MoeFmt::iq2s,   "iq2s"},
    {MoeFmt::iq2xs,  "iq2xs"},
    {MoeFmt::iq2xxs, "iq2xxs"},
  };
  char buf[64];
  for (const auto &c : kCands) {
    std::snprintf(buf, sizeof(buf), "/experts-%s-L%02d.safetensors", c.tag, layer);
    std::string p = model_dir + buf;
    std::error_code ec;
    if (std::filesystem::exists(p, ec) && !ec) {
      out_fmt = c.fmt;
      out_path = std::move(p);
      return true;
    }
  }
  return false;
}

struct MoeScratch {
  int32_t *exp_cnt = nullptr;   // [128]
  int32_t *exp_off = nullptr;   // [128]
  int32_t *exp_cur = nullptr;   // [128]
  int32_t *bin_rk = nullptr;    // [cap_rows * topk]
  int32_t *task_e = nullptr;    // [cap_rows * topk + 128]
  int32_t *task_beg = nullptr;  // [cap_rows * topk + 128]
  int32_t *task_cnt = nullptr;  // [cap_rows * topk + 128]
  int32_t *n_tasks = nullptr;   // [1]
  bf16 *w2_part = nullptr;      // [cap_rows * topk * hidden]
  int cap_rows = 0;
};

// Exact NemotronHTopkRouter: sigmoid(logits) + e_score_correction_bias -> top-k -> norm -> * routed_scaling_factor.
sycl::event k_nemotron_router_topk(sycl::queue &q, const float *logits, const float *bias,
                                   int32_t *topk_ids, float *topk_w,
                                   int rows, int n_experts, int topk,
                                   bool norm_topk_prob, float routed_scale);

// NVFP4 2-matrix ReLU^2 MoE forward (supports rows=1..max_chunk).
sycl::event k_moe_nvfp4_forward(sycl::queue &q,
                                const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                                const uint8_t *up_w, const uint8_t *up_s, const float *up_amax,
                                const uint8_t *dn_w, const uint8_t *dn_s, const float *dn_amax,
                                bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                                int rows, int hidden, int inter, int topk, bool stream_l2 = true, int e_beg = 0, int e_end = 128);

// IQ3_S / IQ2_S SOA-16 BF16-XOR 2-matrix ReLU^2 MoE forward (supports rows=1..max_chunk).
sycl::event k_moe_iq_forward(sycl::queue &q, MoeFmt fmt,
                             const bf16 *x, const int32_t *topk_ids, const float *topk_w,
                             const uint8_t *up_iq, const uint8_t *dn_iq,
                             const uint64_t *grid_bf16_d, const uint8_t *iq2xs_signs_d,
                             bf16 *act_buf, bf16 *out, MoeScratch *scratch,
                             int rows, int hidden, int inter, int topk, bool stream_l2 = true, int e_beg = 0, int e_end = 128);

}  // namespace xenithium::arch::nemotron_h
