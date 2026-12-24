#include "xenithium/arch/hy41/host_ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "xenithium/arch/hy41/engram.hpp"

namespace xenithium::arch::hy41 {

void unpack_int4_g128_row(const uint32_t *packed_i32, const uint16_t *scale_bf16, int K, float *out_f32) {
  if (K <= 0 || (K % 128) != 0) throw std::invalid_argument("hy41::unpack_int4_g128_row: K must be positive multiple of 128");
  const int n_groups = K / 128;
  for (int g = 0; g < n_groups; ++g) {
    const float sc = bf16_to_f32(scale_bf16[g]);
    const uint32_t *pg = packed_i32 + g * 16;  // 16 uint32 * 8 nibbles = 128 elements
    float *og = out_f32 + g * 128;
    for (int w = 0; w < 16; ++w) {
      const uint32_t v = pg[w];
      for (int b = 0; b < 8; ++b) {
        const int q = static_cast<int>((v >> (4 * b)) & 0xFu) - 8;
        og[w * 8 + b] = static_cast<float>(q) * sc;
      }
    }
  }
}

void dequant_fp8_block128_to_bf16(const uint8_t *w_fp8, const float *scale_f32, int N, int K, uint16_t *out_bf16) {
  if (N <= 0 || K <= 0) throw std::invalid_argument("hy41::dequant_fp8_block128_to_bf16: invalid N/K");
  const int ks = (K + 127) / 128;
  for (int r = 0; r < N; ++r) {
    const int br = r / 128;
    const uint8_t *wr = w_fp8 + static_cast<size_t>(r) * static_cast<size_t>(K);
    uint16_t *orow = out_bf16 + static_cast<size_t>(r) * static_cast<size_t>(K);
    const float *sr = scale_f32 + static_cast<size_t>(br) * static_cast<size_t>(ks);
    for (int c = 0; c < K; ++c) {
      const float val = fp8_e4m3fn_to_f32(wr[c]) * sr[c / 128];
      orow[c] = f32_to_bf16_rne(val);
    }
  }
}

float swiglu_limit_scalar(float gate, float up, float limit) {
  const float g = (gate > limit) ? limit : gate;
  const float u = std::clamp(up, -limit, limit);
  const float silu_g = g / (1.0f + std::exp(-g));
  return silu_g * u;
}

void ihc_pre_post_host(const float *streams_f32, const float *fn, const float *base, const float *scale,
                       int H, float hc_magnitude, float hc_eps, float rms_eps,
                       float out_post[4], float *out_h) {
  const int D = 4 * H;
  double sum_sq = 0.0;
  for (int i = 0; i < D; ++i) sum_sq += static_cast<double>(streams_f32[i]) * static_cast<double>(streams_f32[i]);
  const float rsqrt_val = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(D)) + rms_eps);

  float pre[4];
  for (int s = 0; s < 4; ++s) {
    double dot_pre = 0.0;
    double dot_post = 0.0;
    const float *fn_pre = fn + static_cast<size_t>(s) * static_cast<size_t>(D);
    const float *fn_post = fn + static_cast<size_t>(s + 4) * static_cast<size_t>(D);
    for (int i = 0; i < D; ++i) {
      dot_pre += static_cast<double>(streams_f32[i]) * static_cast<double>(fn_pre[i]);
      dot_post += static_cast<double>(streams_f32[i]) * static_cast<double>(fn_post[i]);
    }
    const float pre_l = static_cast<float>(dot_pre) * rsqrt_val * scale[0] + base[s];
    const float post_l = static_cast<float>(dot_post) * rsqrt_val * scale[1] + base[s + 4];
    pre[s] = 1.0f / (1.0f + std::exp(-pre_l)) + hc_eps;
    out_post[s] = hc_magnitude / (1.0f + std::exp(-post_l)) + hc_eps;
  }

  for (int j = 0; j < H; ++j) {
    float acc = 0.0f;
    for (int s = 0; s < 4; ++s) acc += pre[s] * streams_f32[s * H + j];
    out_h[j] = acc;
  }
}

void ihc_head_collapse_host(const float *streams_f32, const float *fn, const float *base, float scale,
                            int H, float hc_eps, float rms_eps, float *out_h) {
  const int D = 4 * H;
  double sum_sq = 0.0;
  for (int i = 0; i < D; ++i) sum_sq += static_cast<double>(streams_f32[i]) * static_cast<double>(streams_f32[i]);
  const float rsqrt_val = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(D)) + rms_eps);

  float pre[4];
  for (int s = 0; s < 4; ++s) {
    double dot = 0.0;
    const float *row = fn + static_cast<size_t>(s) * static_cast<size_t>(D);
    for (int i = 0; i < D; ++i) dot += static_cast<double>(streams_f32[i]) * static_cast<double>(row[i]);
    const float l = static_cast<float>(dot) * rsqrt_val * scale + base[s];
    pre[s] = 1.0f / (1.0f + std::exp(-l)) + hc_eps;
  }

  for (int j = 0; j < H; ++j) {
    float acc = 0.0f;
    for (int s = 0; s < 4; ++s) acc += pre[s] * streams_f32[s * H + j];
    out_h[j] = acc;
  }
}

void apply_rope_glm_host(float *vec, int rope_dim, int pos, float theta) {
  const int half = rope_dim / 2;
  for (int i = 0; i < half; ++i) {
    const float inv_freq = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
    const float ang = static_cast<float>(pos) * inv_freq;
    const float c = std::cos(ang);
    const float s = std::sin(ang);
    const float x0 = vec[2 * i];
    const float x1 = vec[2 * i + 1];
    vec[2 * i] = x0 * c - x1 * s;
    vec[2 * i + 1] = x1 * c + x0 * s;
  }
}

}  // namespace xenithium::arch::hy41
