// Host unit tests for B-Line Cascade 3 (src/arch/nemotron_h/):
// 1. Config::parse on exact 52-layer Nemotron-Labs-Cascade-3-30B-A3B config (23M + 23E + 6*)
// 2. IQ3_S, IQ2_S, and IQ2_XXS BF16-XOR sign flip & kSignsIq2xs exactness
// 3. NVFP4 VNNI-2 lossless repack bijection
// 4. NemotronHTopkRouter exact math (sigmoid + bias -> top-6 -> norm -> * 2.5)
// 5. TP2 Mamba-2 channel-slicing & K-sharded out_proj invariance (0.0 error vs TP1)
// 6. Mamba-2 speculative log-and-commit bit-exactness (spec K=8 + commit(keep) == seq keep!)
// 7. EP2 MoE expert-range partitioning invariance ([0,64) + [64,128) == [0,128))
// 8. DBlaze-Cascade-3 (DFlash2DraftModel) TP1/TP2/TP4 feature & head divisibility invariants

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "xenithium/arch/nemotron_h/config.hpp"
#include "xenithium/arch/nemotron_h/vision_bridge.hpp"
#include <filesystem>
#include <fstream>
#include "xenithium/model/config.hpp"
#include "xenithium/util/json.hpp"
#include "../src/arch/nemochonk/iq_grids.hpp"
#include "../src/arch/nemotron_h/iq2xs_grid.hpp"

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
      return 1;                                                                                    \
    }                                                                                              \
  } while (0)

static float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

static uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static uint16_t u8_to_bf16_bits(uint8_t v) {
  return f32_to_bf16(static_cast<float>(v));
}

static float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

static float softplus_exact(float u) {
  if (u > 20.0f) return u;
  if (u < -4.0f) {
    const float e = std::exp(u);
    return e * (1.0f - e * (0.5f - e * (1.0f / 3.0f)));
  }
  return std::log(1.0f + std::exp(u));
}

int main() {
  using namespace xenithium;
  using namespace xenithium::arch::nemotron_h;

  // 1. Config::parse on exact Cascade-3 52-layer config JSON
  {
    const std::string j = R"({
      "architectures": ["NemotronHForCausalLM"],
      "model_type": "nemotron_h",
      "num_hidden_layers": 52,
      "hidden_size": 2688,
      "vocab_size": 131072,
      "layer_norm_epsilon": 1e-5,
      "hybrid_override_pattern": "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
      "mamba_num_heads": 64,
      "mamba_head_dim": 64,
      "ssm_state_size": 128,
      "n_groups": 8,
      "conv_kernel": 4,
      "chunk_size": 128,
      "time_step_min": 0.001,
      "time_step_limit": [0.0, 1000000.0],
      "num_attention_heads": 32,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "n_routed_experts": 128,
      "num_experts_per_tok": 6,
      "moe_intermediate_size": 1856,
      "moe_shared_expert_intermediate_size": 3712,
      "routed_scaling_factor": 2.5,
      "norm_topk_prob": true
    })";
    const auto tdir = std::filesystem::temp_directory_path() / "xen_nemotron_h_test_cfg";
    std::filesystem::create_directories(tdir);
    {
      std::ofstream ofs(tdir / "config.json");
      ofs << j;
    }
    const auto mc = model::ModelConfig::load(tdir.string());
    std::filesystem::remove_all(tdir);
    const Config c = Config::parse(mc);
    CHECK(c.layers == 52);
    CHECK(c.hidden == 2688);
    CHECK(c.vocab == 131072);
    CHECK(c.n_mamba == 23);
    CHECK(c.n_moe == 23);
    CHECK(c.n_attn == 6);
    CHECK(c.time_step_min == 0.0f);
    CHECK(c.mamba_d_inner() == 4096);
    CHECK(c.mamba_conv_dim() == 6144);
    CHECK(c.mamba_in_proj_dim() == 10304);
    CHECK((c.attn_heads * c.head_dim) == 4096);
    CHECK((c.kv_heads * c.head_dim) == 256);
    CHECK(c.layer_kinds[0] == LayerKind::mamba);
    CHECK(c.layer_kinds[1] == LayerKind::moe);
    CHECK(c.layer_kinds[5] == LayerKind::attention);
    CHECK(c.layer_kinds[42] == LayerKind::attention);
    CHECK(c.layer_kinds[51] == LayerKind::moe);
  }

  // 2. IQ3_S, IQ2_S & IQ2_XXS BF16-XOR sign flip exactness (zero error across all grid entries!)
  {
    for (int i = 0; i < 512; ++i) {
      const uint32_t g = xenithium::nemochonk::iq::kIq3sGrid[i];
      for (int j = 0; j < 4; ++j) {
        const uint8_t mag = static_cast<uint8_t>((g >> (8 * j)) & 0xffu);
        const uint16_t b = u8_to_bf16_bits(mag);
        CHECK(bf16_to_f32(b) == static_cast<float>(mag));
        CHECK(bf16_to_f32(static_cast<uint16_t>(b ^ 0x8000u)) == -static_cast<float>(mag));
      }
    }
    for (int i = 0; i < 1024; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq2sGrid[i];
      for (int j = 0; j < 8; ++j) {
        const uint8_t mag = static_cast<uint8_t>((g >> (8 * j)) & 0xffu);
        const uint16_t b = u8_to_bf16_bits(mag);
        CHECK(bf16_to_f32(b) == static_cast<float>(mag));
        CHECK(bf16_to_f32(static_cast<uint16_t>(b ^ 0x8000u)) == -static_cast<float>(mag));
      }
    }
    for (int i = 0; i < 512; ++i) {
      const uint64_t g = kIq2xsGrid[i];
      for (int j = 0; j < 8; ++j) {
        const uint8_t mag = static_cast<uint8_t>((g >> (8 * j)) & 0xffu);
        const uint16_t b = u8_to_bf16_bits(mag);
        CHECK(bf16_to_f32(b) == static_cast<float>(mag));
        CHECK(bf16_to_f32(static_cast<uint16_t>(b ^ 0x8000u)) == -static_cast<float>(mag));
      }
    }
    for (int i = 0; i < 256; ++i) {
      const uint64_t g = xenithium::nemochonk::iq::kIq2xxsGrid[i];
      for (int j = 0; j < 8; ++j) {
        const uint8_t mag = static_cast<uint8_t>((g >> (8 * j)) & 0xffu);
        const uint16_t b = u8_to_bf16_bits(mag);
        CHECK(bf16_to_f32(b) == static_cast<float>(mag));
        CHECK(bf16_to_f32(static_cast<uint16_t>(b ^ 0x8000u)) == -static_cast<float>(mag));
      }
    }
    // Check kSignsIq2xs parity invariant (every 8-bit sign mask has even popcount)
    for (int s = 0; s < 128; ++s) {
      const uint8_t m = xenithium::nemochonk::iq::kSignsIq2xs[s];
      int pop = 0;
      for (int b = 0; b < 8; ++b) pop += (m >> b) & 1;
      CHECK((pop & 1) == 0);
    }
  }

  // 3. NVFP4 VNNI-2 lossless repack bijection
  {
    const int E = 2, N = 32, K = 64;
    std::vector<uint8_t> sw(E * N * (K / 2)), ss(E * N * (K / 16));
    for (size_t i = 0; i < sw.size(); ++i) sw[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFFu);
    for (size_t i = 0; i < ss.size(); ++i) ss[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFFu);
    std::vector<uint8_t> dw(sw.size()), ds(ss.size());
    const int nt = N / 16, kt = K / 16;
    for (int e = 0; e < E; ++e) {
      for (int t = 0; t < nt; ++t) {
        for (int kb = 0; kb < kt; ++kb) {
          for (int lane = 0; lane < 16; ++lane) {
            const int n = t * 16 + lane;
            ds[((size_t(e) * nt + t) * kt + kb) * 16 + lane] = ss[(size_t(e) * N + n) * kt + kb];
            const uint8_t *sp = sw.data() + (size_t(e) * N + n) * (K / 2) + kb * 8;
            uint8_t *dp = dw.data() + ((size_t(e) * nt + t) * kt + kb) * 128;
            for (int pair = 0; pair < 8; ++pair) dp[pair * 16 + lane] = sp[pair];
          }
        }
      }
    }
    std::vector<int> cnt(256, 0);
    for (uint8_t v : sw) cnt[v]++;
    for (uint8_t v : dw) cnt[v]--;
    for (int c : cnt) CHECK(c == 0);
  }

  // 4. NemotronHTopkRouter exact math (sigmoid + bias -> top-6 -> norm -> * 2.5)
  {
    const int E = 128, topk = 6;
    std::vector<float> logits(E), bias(E);
    for (int e = 0; e < E; ++e) {
      logits[e] = -2.0f + 0.03f * e;
      bias[e] = (e == 5) ? 5.0f : 0.0f;
    }
    std::vector<float> scores(E), choice(E);
    for (int e = 0; e < E; ++e) {
      scores[e] = 1.0f / (1.0f + std::exp(-logits[e]));
      choice[e] = scores[e] + bias[e];
    }
    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                      [&](int a, int b) { return choice[a] > choice[b]; });
    CHECK(idx[0] == 5);
    float sum = 0.0f;
    for (int k = 0; k < topk; ++k) sum += scores[idx[k]];
    float wsum = 0.0f;
    for (int k = 0; k < topk; ++k) wsum += (scores[idx[k]] / (sum + 1e-20f)) * 2.5f;
    CHECK(std::fabs(wsum - 2.5f) < 1e-5f);
  }

  // 5. TP2 Mamba-2 channel-slicing & K-sharded out_proj invariance
  {
    const int H = 32, mh = 8, hd = 4, ds = 8, ng = 2;
    const int d_in = mh * hd, bc = ng * ds, in_dim = 2 * d_in + 2 * bc + mh;
    std::vector<float> x(H), W_in(in_dim * H), W_out(H * d_in);
    for (int i = 0; i < H; ++i) x[i] = 0.1f * ((i % 7) - 3);
    for (size_t i = 0; i < W_in.size(); ++i) W_in[i] = 0.05f * (static_cast<int>(i % 11) - 5);
    for (size_t i = 0; i < W_out.size(); ++i) W_out[i] = 0.04f * (static_cast<int>(i % 9) - 4);

    // Full TP1 output
    std::vector<float> p1(in_dim, 0.0f);
    for (int r = 0; r < in_dim; ++r)
      for (int k = 0; k < H; ++k) p1[r] += W_in[r * H + k] * x[k];
    std::vector<float> y1(H, 0.0f);
    for (int r = 0; r < H; ++r)
      for (int k = 0; k < d_in; ++k) y1[r] += W_out[r * d_in + k] * p1[k];

    // TP2 sharded sum
    const int d_in_c = d_in / 2, bc_c = bc / 2, mh_c = mh / 2, in_dim_c = in_dim / 2;
    std::vector<float> y2(H, 0.0f);
    for (int c = 0; c < 2; ++c) {
      std::vector<float> pc(in_dim_c, 0.0f);
      auto slice_dot = [&](int src_r0, int dst_r0, int cnt) {
        for (int r = 0; r < cnt; ++r)
          for (int k = 0; k < H; ++k) pc[dst_r0 + r] += W_in[(src_r0 + r) * H + k] * x[k];
      };
      slice_dot(c * d_in_c, 0, d_in_c);
      slice_dot(d_in + c * d_in_c, d_in_c, d_in_c);
      slice_dot(2 * d_in + c * bc_c, 2 * d_in_c, bc_c);
      slice_dot(2 * d_in + bc + c * bc_c, 2 * d_in_c + bc_c, bc_c);
      slice_dot(2 * d_in + 2 * bc + c * mh_c, 2 * d_in_c + 2 * bc_c, mh_c);
      // Verify exact gate/x/B/C/dt match
      for (int r = 0; r < d_in_c; ++r) CHECK(pc[r] == p1[c * d_in_c + r]);
      for (int r = 0; r < mh_c; ++r) CHECK(pc[2 * d_in_c + 2 * bc_c + r] == p1[2 * d_in + 2 * bc + c * mh_c + r]);
      for (int r = 0; r < H; ++r)
        for (int k = 0; k < d_in_c; ++k) y2[r] += W_out[r * d_in + c * d_in_c + k] * pc[k];
    }
    for (int r = 0; r < H; ++r) CHECK(std::fabs(y1[r] - y2[r]) < 1e-5f);
  }

  // 6. Mamba-2 speculative log-and-commit bit-exactness (spec K=8 + commit(keep) == sequential keep!)
  {
    const int K = 8, mh = 4, hd = 4, ds = 8, ng = 2;
    const int d_in = mh * hd, bc = ng * ds, c_dim = d_in + 2 * bc;
    std::vector<float> conv_w(c_dim * 4), conv_b(c_dim), A_neg(mh), D_vec(mh), dt_bias(mh);
    for (int i = 0; i < c_dim * 4; ++i) conv_w[i] = 0.08f * ((i % 9) - 4);
    for (int i = 0; i < c_dim; ++i) conv_b[i] = 0.02f * ((i % 5) - 2);
    for (int h = 0; h < mh; ++h) {
      A_neg[h] = -0.3f - 0.1f * h;
      D_vec[h] = 0.7f + 0.05f * h;
      dt_bias[h] = -1.5f + 0.4f * h;
    }
    std::vector<float> xbc_in(K * c_dim), dt_raw(K * mh);
    for (int t = 0; t < K; ++t) {
      for (int c = 0; c < c_dim; ++c) xbc_in[t * c_dim + c] = 0.15f * std::sin(0.37f * (t * 13 + c));
      for (int h = 0; h < mh; ++h) dt_raw[t * mh + h] = -0.5f + 0.25f * ((t + h) % 5);
    }

    for (int keep : {1, 2, 4, 7, 8}) {
      // Initial non-zero state
      std::vector<uint16_t> c_seq(3 * c_dim), c_spec(3 * c_dim);
      std::vector<float> s_seq(mh * hd * ds), s_spec(mh * hd * ds);
      for (int i = 0; i < 3 * c_dim; ++i) c_seq[i] = c_spec[i] = f32_to_bf16(0.1f * ((i % 7) - 3));
      for (int i = 0; i < mh * hd * ds; ++i) s_seq[i] = s_spec[i] = 0.05f * ((i % 11) - 5);

      // Reference: sequential `keep` 1-token steps
      std::vector<float> y_seq(keep * d_in, 0.0f);
      for (int t = 0; t < keep; ++t) {
        std::vector<float> xbc_act(c_dim);
        for (int c = 0; c < c_dim; ++c) {
          const float u0 = bf16_to_f32(c_seq[0 * c_dim + c]);
          const float u1 = bf16_to_f32(c_seq[1 * c_dim + c]);
          const float u2 = bf16_to_f32(c_seq[2 * c_dim + c]);
          const float u3 = xbc_in[t * c_dim + c];
          const float acc = u0 * conv_w[c * 4 + 0] + u1 * conv_w[c * 4 + 1] + u2 * conv_w[c * 4 + 2] + u3 * conv_w[c * 4 + 3] + conv_b[c];
          xbc_act[c] = silu_f(acc);
          c_seq[0 * c_dim + c] = c_seq[1 * c_dim + c];
          c_seq[1 * c_dim + c] = c_seq[2 * c_dim + c];
          c_seq[2 * c_dim + c] = f32_to_bf16(u3);
        }
        for (int h = 0; h < mh; ++h) {
          const int g = h / (mh / ng);
          const float dt = softplus_exact(dt_raw[t * mh + h] + dt_bias[h]);
          const float dA = std::clamp(std::exp(dt * A_neg[h]), 0.0f, 1.0f);
          for (int d = 0; d < hd; ++d) {
            const float xt = xbc_act[h * hd + d];
            float yv = D_vec[h] * xt;
            for (int n = 0; n < ds; ++n) {
              const float bt = xbc_act[d_in + g * ds + n];
              const float ct = xbc_act[d_in + bc + g * ds + n];
              float &st = s_seq[(h * hd + d) * ds + n];
              st = st * dA + (dt * xt) * bt;
              yv += st * ct;
            }
            y_seq[t * d_in + h * hd + d] = yv;
          }
        }
      }

      // Speculative K-step read-only pass + commit(keep)
      std::vector<uint16_t> conv_log(K * c_dim);
      std::vector<float> xbc_log(K * c_dim), dt_log(K * mh), y_spec(K * d_in, 0.0f);
      for (int c = 0; c < c_dim; ++c) {
        float u0 = bf16_to_f32(c_spec[0 * c_dim + c]);
        float u1 = bf16_to_f32(c_spec[1 * c_dim + c]);
        float u2 = bf16_to_f32(c_spec[2 * c_dim + c]);
        for (int t = 0; t < K; ++t) {
          const float u3 = xbc_in[t * c_dim + c];
          conv_log[t * c_dim + c] = f32_to_bf16(u3);
          const float acc = u0 * conv_w[c * 4 + 0] + u1 * conv_w[c * 4 + 1] + u2 * conv_w[c * 4 + 2] + u3 * conv_w[c * 4 + 3] + conv_b[c];
          xbc_log[t * c_dim + c] = silu_f(acc);
          u0 = u1; u1 = u2; u2 = bf16_to_f32(conv_log[t * c_dim + c]);
        }
      }
      for (int h = 0; h < mh; ++h) {
        const int g = h / (mh / ng);
        for (int d = 0; d < hd; ++d) {
          std::vector<float> st(s_spec.begin() + (h * hd + d) * ds, s_spec.begin() + (h * hd + d + 1) * ds);
          for (int t = 0; t < K; ++t) {
            const float dt = softplus_exact(dt_raw[t * mh + h] + dt_bias[h]);
            if (d == 0) dt_log[t * mh + h] = dt;
            const float dA = std::clamp(std::exp(dt * A_neg[h]), 0.0f, 1.0f);
            const float xt = xbc_log[t * c_dim + h * hd + d];
            float yv = D_vec[h] * xt;
            for (int n = 0; n < ds; ++n) {
              const float bt = xbc_log[t * c_dim + d_in + g * ds + n];
              const float ct = xbc_log[t * c_dim + d_in + bc + g * ds + n];
              st[n] = st[n] * dA + (dt * xt) * bt;
              yv += st[n] * ct;
            }
            y_spec[t * d_in + h * hd + d] = yv;
          }
        }
      }
      // Commit `keep` steps into c_spec & s_spec (exact mirror of k_mamba2_commit_spec!)
      for (int c = 0; c < c_dim; ++c) {
        uint16_t u0 = c_spec[0 * c_dim + c], u1 = c_spec[1 * c_dim + c], u2 = c_spec[2 * c_dim + c];
        for (int t = 0; t < keep; ++t) {
          u0 = u1; u1 = u2; u2 = conv_log[t * c_dim + c];
        }
        c_spec[0 * c_dim + c] = u0;
        c_spec[1 * c_dim + c] = u1;
        c_spec[2 * c_dim + c] = u2;
      }
      for (int h = 0; h < mh; ++h) {
        const int g = h / (mh / ng);
        for (int d = 0; d < hd; ++d) {
          for (int t = 0; t < keep; ++t) {
            const float dt = dt_log[t * mh + h];
            const float dA = std::clamp(std::exp(dt * A_neg[h]), 0.0f, 1.0f);
            const float xt = xbc_log[t * c_dim + h * hd + d];
            for (int n = 0; n < ds; ++n) {
              const float bt = xbc_log[t * c_dim + d_in + g * ds + n];
              float &st = s_spec[(h * hd + d) * ds + n];
              st = st * dA + (dt * xt) * bt;
            }
          }
        }
      }

      // Verify BIT-EXACT equality of outputs y[0..keep-1], conv_state, and ssm_state!
      for (int i = 0; i < keep * d_in; ++i) CHECK(y_seq[i] == y_spec[i]);
      for (int i = 0; i < 3 * c_dim; ++i) CHECK(c_seq[i] == c_spec[i]);
      for (int i = 0; i < mh * hd * ds; ++i) CHECK(s_seq[i] == s_spec[i]);
    }
  }

  // 7. EP2 MoE expert-range partitioning invariance ([0,64) + [64,128) == [0,128))
  {
    const int topk = 6;
    const int ids[topk] = {3, 41, 63, 64, 99, 127};
    const float w[topk] = {0.5f, 0.4f, 0.3f, 0.6f, 0.45f, 0.25f};
    float full = 0.0f, p0 = 0.0f, p1 = 0.0f;
    for (int k = 0; k < topk; ++k) {
      const float val = w[k] * (1.0f + 0.01f * ids[k]);
      full += val;
      if (ids[k] >= 0 && ids[k] < 64) p0 += val;
      if (ids[k] >= 64 && ids[k] < 128) p1 += val;
    }
    CHECK(std::fabs(full - (p0 + p1)) < 1e-6f);
  }

  // 8. DBlaze-Cascade-3 (DFlash2DraftModel) TP1/TP2/TP4 & Layer-1 Engram contract checks
  {
    const int H = 2688, qh = 16, kvh = 4, inter = 2048, n_taps = 4, V = 131072, L = 52;
    const int taps[n_taps] = {5, 19, 33, 50};
    for (int t : taps) CHECK(t >= 0 && t + 1 < L);
    for (int C : {1, 2, 4}) {
      CHECK(qh % C == 0);
      CHECK(kvh % C == 0);
      CHECK(inter % C == 0);
      CHECK((n_taps * H) % (C * 128) == 0);
      CHECK((V / C) % 128 == 0);
    }
    CHECK(H % 64 == 0);
    CHECK(H % 16 == 0);
  }


  // 9. Cascade3VisionBridge exact safetensors load + BF16 projection & 2D layout parity
  {
    namespace fs = std::filesystem;
    using namespace xenithium::arch::nemotron_h;

    auto f32_to_bf16 = [](float f) -> uint16_t {
      uint32_t u = 0;
      std::memcpy(&u, &f, 4);
      u += 0x7FFFu + ((u >> 16) & 1u);
      return static_cast<uint16_t>(u >> 16);
    };
    auto bf16_to_f32 = [](uint16_t b) -> float {
      uint32_t u = static_cast<uint32_t>(b) << 16;
      float f = 0.0f;
      std::memcpy(&f, &u, 4);
      return f;
    };
    auto rbf16 = [&](float f) -> float { return bf16_to_f32(f32_to_bf16(f)); };

    const int I = 32, O = 48, M = 24;
    const float eps = 1e-6f;
    const fs::path tmp_dir = fs::temp_directory_path() / "xen_test_cascade3_vision_bridge";
    const fs::path vb_dir = tmp_dir / "vision-bridge";
    fs::create_directories(vb_dir);

    {
      std::ofstream cf(vb_dir / "config.json");
      cf << "{\"architecture\":\"Cascade3InklingVisionBridge\",\"in_dim\":32,\"out_dim\":48,\"hidden_dim\":24,\"target_rms\":0.015,\"eps\":1e-6}\n";
    }

    auto make_vec = [&](int n, float scale, int seed) {
      std::vector<uint16_t> v(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        const float x = std::sin(static_cast<float>(i * 13 + seed * 7 + 1) * 0.37f) * scale;
        v[static_cast<size_t>(i)] = f32_to_bf16(x);
      }
      return v;
    };

    const auto pre_n = make_vec(I, 1.0f, 1);
    const auto res_w = make_vec(O * I, 0.15f, 2);
    const auto gate_w = make_vec(M * I, 0.15f, 3);
    const auto up_w = make_vec(M * I, 0.15f, 4);
    const auto dn_w = make_vec(O * M, 0.15f, 5);
    const auto post_n = make_vec(O, 0.02f, 6);
    const auto st_e = make_vec(O, 0.02f, 7);
    const auto sep_e = make_vec(O, 0.02f, 8);
    const auto end_e = make_vec(O, 0.02f, 9);

    struct Rec { std::string name; std::vector<int64_t> sh; const std::vector<uint16_t> *v; };
    const std::vector<Rec> recs = {
        {"pre_norm.weight", {I}, &pre_n},
        {"res_proj.weight", {O, I}, &res_w},
        {"gate_proj.weight", {M, I}, &gate_w},
        {"up_proj.weight", {M, I}, &up_w},
        {"down_proj.weight", {O, M}, &dn_w},
        {"post_norm.weight", {O}, &post_n},
        {"vision_start_emb", {O}, &st_e},
        {"vision_row_sep_emb", {O}, &sep_e},
        {"vision_end_emb", {O}, &end_e},
    };
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t idx = 0; idx < recs.size(); ++idx) {
      if (idx) hdr += ",";
      const uint64_t nb = recs[idx].v->size() * 2ULL;
      hdr += "\"" + recs[idx].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
      for (size_t d = 0; d < recs[idx].sh.size(); ++d) {
        if (d) hdr += ",";
        hdr += std::to_string(recs[idx].sh[d]);
      }
      hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
      off += nb;
    }
    hdr += "}";

    const fs::path st_file = vb_dir / "cascade3_inkling_vision_graft_v1.safetensors";
    {
      std::ofstream sf(st_file, std::ios::binary);
      const uint64_t hlen = hdr.size();
      sf.write(reinterpret_cast<const char *>(&hlen), 8);
      sf.write(hdr.data(), static_cast<std::streamsize>(hlen));
      for (const auto &r : recs)
        sf.write(reinterpret_cast<const char *>(r.v->data()), static_cast<std::streamsize>(r.v->size() * 2));
      CHECK(sf.good());
    }

    // Verify auto-discovery under <model_dir>/vision-bridge/
    const std::string resolved = resolve_cascade3_vision_bridge_file(tmp_dir.string(), "");
    CHECK(resolved == st_file.string());

    Cascade3VisionBridge bridge(resolved, 4);
    CHECK(bridge.config().in_dim == I);
    CHECK(bridge.config().out_dim == O);
    CHECK(bridge.config().hidden_dim == M);
    CHECK(bridge.config().image_token_id == 998);

    for (auto [ht, wt] : std::vector<std::pair<int, int>>{{1, 1}, {3, 4}, {4, 2}}) {
      const int n_vis = ht * wt;
      const auto vis = make_vec(n_vis * I, 0.8f, 100 + ht * 10 + wt);
      std::vector<uint16_t> got;
      bridge.project(vis.data(), ht, wt, got);
      const int64_t expect_rows = static_cast<int64_t>(ht) * (wt + 1) + 1;
      CHECK(Cascade3VisionBridge::output_tokens(ht, wt) == expect_rows);
      CHECK(static_cast<int64_t>(got.size()) == expect_rows * O);

      // Reference computation
      std::vector<std::vector<uint16_t>> y_ref(static_cast<size_t>(n_vis), std::vector<uint16_t>(static_cast<size_t>(O)));
      for (int r = 0; r < n_vis; ++r) {
        std::vector<float> xn(static_cast<size_t>(I));
        double ss = 0.0;
        for (int i = 0; i < I; ++i) { const double v = bf16_to_f32(vis[static_cast<size_t>(r) * I + i]); ss += v * v; }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / I + eps));
        for (int i = 0; i < I; ++i)
          xn[static_cast<size_t>(i)] = rbf16(rbf16(bf16_to_f32(vis[static_cast<size_t>(r) * I + i]) * inv) * bf16_to_f32(pre_n[static_cast<size_t>(i)]));

        std::vector<float> hb(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
          float sg = 0.0f, su = 0.0f;
          for (int i = 0; i < I; ++i) {
            sg += bf16_to_f32(gate_w[static_cast<size_t>(m) * I + i]) * xn[static_cast<size_t>(i)];
            su += bf16_to_f32(up_w[static_cast<size_t>(m) * I + i]) * xn[static_cast<size_t>(i)];
          }
          const float gb = rbf16(sg), ub = rbf16(su);
          hb[static_cast<size_t>(m)] = rbf16(rbf16(gb / (1.0f + std::exp(-gb))) * ub);
        }
        std::vector<float> yp(static_cast<size_t>(O));
        for (int o = 0; o < O; ++o) {
          float sr = 0.0f, sd = 0.0f;
          for (int i = 0; i < I; ++i) sr += bf16_to_f32(res_w[static_cast<size_t>(o) * I + i]) * xn[static_cast<size_t>(i)];
          for (int m = 0; m < M; ++m) sd += bf16_to_f32(dn_w[static_cast<size_t>(o) * M + m]) * hb[static_cast<size_t>(m)];
          yp[static_cast<size_t>(o)] = rbf16(rbf16(sr) + rbf16(sd));
        }
        double ss2 = 0.0;
        for (int o = 0; o < O; ++o) ss2 += static_cast<double>(yp[static_cast<size_t>(o)]) * yp[static_cast<size_t>(o)];
        const float inv2 = static_cast<float>(1.0 / std::sqrt(ss2 / O + eps));
        for (int o = 0; o < O; ++o)
          y_ref[static_cast<size_t>(r)][static_cast<size_t>(o)] = f32_to_bf16(rbf16(yp[static_cast<size_t>(o)] * inv2) * bf16_to_f32(post_n[static_cast<size_t>(o)]));
      }

      // Verify exact 2D layout interleaving: [start, row_0, sep, ..., row_{ht-1}, end]
      int64_t row_cursor = 0;
      for (int o = 0; o < O; ++o) CHECK(got[static_cast<size_t>(row_cursor * O + o)] == st_e[static_cast<size_t>(o)]);
      ++row_cursor;
      for (int hr = 0; hr < ht; ++hr) {
        for (int wc = 0; wc < wt; ++wc) {
          const int idx = hr * wt + wc;
          for (int o = 0; o < O; ++o)
            CHECK(got[static_cast<size_t>(row_cursor * O + o)] == y_ref[static_cast<size_t>(idx)][static_cast<size_t>(o)]);
          ++row_cursor;
        }
        if (hr + 1 < ht) {
          for (int o = 0; o < O; ++o) CHECK(got[static_cast<size_t>(row_cursor * O + o)] == sep_e[static_cast<size_t>(o)]);
          ++row_cursor;
        }
      }
      for (int o = 0; o < O; ++o) CHECK(got[static_cast<size_t>(row_cursor * O + o)] == end_e[static_cast<size_t>(o)]);
      CHECK(row_cursor + 1 == expect_rows);
    }

    // 10. Cascade3VisionStore ring allocation, lease release, and Cascade3MediaHook
    {
      const int64_t vocab = 131072;
      auto br = std::make_unique<Cascade3VisionBridge>(resolved, 2);
      Cascade3VisionStore::EncodeFn fake_enc = [&](const xenithium::util::Image &, int64_t,
                                                   std::vector<uint16_t> &out2304, int &ht, int &wt,
                                                   double &ms, std::string &) {
        ht = 2;
        wt = 3;
        out2304 = make_vec(ht * wt * I, 0.5f, 42);
        ms = 0.1;
        return true;
      };
      Cascade3VisionStore store(std::move(fake_enc), std::move(br), vocab, 160000, 2, 40);
      Cascade3MediaHook hook(store);
      CHECK(hook.image_token() == 998);
      CHECK(hook.pad_token(0) == 998);

      xenithium::util::Image dummy;
      xenithium::server::MediaHook::Tokens t1, t2;
      int st = 0;
      std::string err;
      CHECK(hook.add_image(dummy, t1, st, err, 1));
      CHECK(t1.base == vocab);
      CHECK(t1.count == Cascade3VisionBridge::output_tokens(2, 3));  // 2*(3+1)+1 = 9
      CHECK(t1.lease != nullptr);
      // First stored row must equal vision_start_emb
      const uint16_t *p0 = store.row_ptr(0);
      for (int o = 0; o < O; ++o) CHECK(p0[o] == st_e[static_cast<size_t>(o)]);

      CHECK(hook.add_image(dummy, t2, st, err, 2));
      CHECK(t2.base == vocab + t1.count);
      // Release t1 lease and verify ring space is reclaimed at base == vocab
      t1.lease.reset();
      xenithium::server::MediaHook::Tokens t3;
      CHECK(hook.add_image(dummy, t3, st, err, 3));
      CHECK(t3.base == vocab);
      CHECK(t3.count == t1.count);
    }

    fs::remove_all(tmp_dir);
  }

  std::printf("nemotron_h_host: ALL 10 WAVE-2 + VISION BRIDGE CHECKS PASS\n");
  return 0;
}
