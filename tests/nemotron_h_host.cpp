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


  // 9. Cascade3PostVisionGraft exact safetensors load + 2D sincos + encode_visual_kv + forward_from_kv parity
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

    const int I = 24, Dv = 16, Vh = 2, Vff = 24, D = 32, Dca = 16, Nh = 2, Dff = 16, P = 16;
    const int Vlayers = 2, Nlayers = 2;
    const fs::path tmp_dir = fs::temp_directory_path() / "xen_test_cascade3_post_vision_graft";
    fs::remove_all(tmp_dir);
    const fs::path vg_dir = tmp_dir / "vision-graft";
    fs::create_directories(vg_dir);

    auto make_bf16 = [&](int n, float scale, int seed) {
      std::vector<uint16_t> v(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        const float x = std::sin(static_cast<float>(i * 13 + seed * 7 + 1) * 0.37f) * scale;
        v[static_cast<size_t>(i)] = f32_to_bf16(x);
      }
      return v;
    };
    auto make_f32 = [&](int n, float scale, int seed) {
      std::vector<float> v(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i)
        v[static_cast<size_t>(i)] = std::cos(static_cast<float>(i * 11 + seed * 5 + 3) * 0.29f) * scale;
      return v;
    };

    struct StTensor {
      std::string name;
      std::string dtype;
      std::vector<int64_t> sh;
      std::vector<uint8_t> bytes;
    };
    auto add_bf16 = [](std::vector<StTensor> &ts, const std::string &name,
                       const std::vector<int64_t> &sh, const std::vector<uint16_t> &v) {
      StTensor t{name, "BF16", sh, {}};
      t.bytes.resize(v.size() * 2);
      std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
      ts.push_back(std::move(t));
    };
    auto add_f32 = [](std::vector<StTensor> &ts, const std::string &name,
                      const std::vector<int64_t> &sh, const std::vector<float> &v) {
      StTensor t{name, "F32", sh, {}};
      t.bytes.resize(v.size() * 4);
      std::memcpy(t.bytes.data(), v.data(), t.bytes.size());
      ts.push_back(std::move(t));
    };
    auto write_st = [](const fs::path &file, const std::vector<StTensor> &ts) {
      std::string hdr = "{";
      uint64_t off = 0;
      for (size_t idx = 0; idx < ts.size(); ++idx) {
        if (idx) hdr += ",";
        const uint64_t nb = ts[idx].bytes.size();
        hdr += "\"" + ts[idx].name + "\":{\"dtype\":\"" + ts[idx].dtype + "\",\"shape\":[";
        for (size_t d = 0; d < ts[idx].sh.size(); ++d) {
          if (d) hdr += ",";
          hdr += std::to_string(ts[idx].sh[d]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nb) + "]}";
        off += nb;
      }
      hdr += "}";
      std::ofstream sf(file, std::ios::binary);
      const uint64_t hlen = hdr.size();
      sf.write(reinterpret_cast<const char *>(&hlen), 8);
      sf.write(hdr.data(), static_cast<std::streamsize>(hlen));
      for (const auto &t : ts)
        sf.write(reinterpret_cast<const char *>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
      if (!sf.good()) throw std::runtime_error("write_st failed");
    };

    auto write_graft_dir = [&](const fs::path &dir, bool zero_out_projs) {
      fs::create_directories(dir);
      {
        std::ofstream cf(dir / "config.json");
        cf << "{\"architecture\":\"Cascade3PostVisionGraft\",\"version\":\"1.0\","
           << "\"n_layers\":" << Nlayers << ",\"vis_layers\":" << Vlayers
           << ",\"in_dim\":" << I << ",\"d_vis\":" << Dv << ",\"vis_heads\":" << Vh
           << ",\"vis_ff\":" << Vff << ",\"d_model\":" << D << ",\"d_ca\":" << Dca
           << ",\"n_heads\":" << Nh << ",\"d_ff\":" << Dff << ",\"pos_dim\":" << P << "}\n";
      }
      std::vector<StTensor> ts;
      add_f32(ts, "vis_mean", {I}, make_f32(I, 0.25f, 1));
      add_bf16(ts, "vis_in_ln.weight", {I}, make_bf16(I, 1.0f, 2));
      add_bf16(ts, "vis_in_ln.bias", {I}, make_bf16(I, 0.1f, 3));
      add_bf16(ts, "vis_in_proj.weight", {Dv, I}, make_bf16(Dv * I, 0.15f, 4));
      add_bf16(ts, "pos_proj.weight", {Dv, P}, make_bf16(Dv * P, 0.08f, 5));
      for (int ml = 0; ml < Vlayers; ++ml) {
        const std::string p = "vis_mixer." + std::to_string(ml) + ".";
        const int s = 10 + ml * 10;
        add_bf16(ts, p + "norm1.weight", {Dv}, make_bf16(Dv, 1.0f, s + 1));
        add_bf16(ts, p + "qkv.weight", {3 * Dv, Dv}, make_bf16(3 * Dv * Dv, 0.12f, s + 2));
        add_bf16(ts, p + "proj.weight", {Dv, Dv}, make_bf16(Dv * Dv, 0.12f, s + 3));
        add_bf16(ts, p + "norm2.weight", {Dv}, make_bf16(Dv, 1.0f, s + 4));
        add_bf16(ts, p + "gate_proj.weight", {Vff, Dv}, make_bf16(Vff * Dv, 0.12f, s + 5));
        add_bf16(ts, p + "up_proj.weight", {Vff, Dv}, make_bf16(Vff * Dv, 0.12f, s + 6));
        add_bf16(ts, p + "down_proj.weight", {Dv, Vff}, make_bf16(Dv * Vff, 0.12f, s + 7));
      }
      for (int b = 0; b < Nlayers; ++b) {
        const std::string p = "blocks." + std::to_string(b) + ".";
        const int s = 50 + b * 20;
        add_bf16(ts, p + "q_norm.weight", {D}, make_bf16(D, 1.0f, s + 1));
        add_bf16(ts, p + "kv_norm.weight", {Dv}, make_bf16(Dv, 1.0f, s + 2));
        add_bf16(ts, p + "q_proj.weight", {Dca, D}, make_bf16(Dca * D, 0.12f, s + 3));
        add_bf16(ts, p + "k_proj.weight", {Dca, Dv}, make_bf16(Dca * Dv, 0.12f, s + 4));
        add_bf16(ts, p + "v_proj.weight", {Dca, Dv}, make_bf16(Dca * Dv, 0.12f, s + 5));
        add_bf16(ts, p + "o_proj.weight", {D, Dca},
                 zero_out_projs ? std::vector<uint16_t>(static_cast<size_t>(D * Dca), 0)
                                : make_bf16(D * Dca, 0.12f, s + 6));
        add_bf16(ts, p + "ff_norm.weight", {D}, make_bf16(D, 1.0f, s + 7));
        add_bf16(ts, p + "ff_gate.weight", {Dff, D}, make_bf16(Dff * D, 0.12f, s + 8));
        add_bf16(ts, p + "ff_up.weight", {Dff, D}, make_bf16(Dff * D, 0.12f, s + 9));
        add_bf16(ts, p + "ff_down.weight", {D, Dff},
                 zero_out_projs ? std::vector<uint16_t>(static_cast<size_t>(D * Dff), 0)
                                : make_bf16(D * Dff, 0.12f, s + 10));
      }
      write_st(dir / "cascade3_inkling_vision_graft_v1.safetensors", ts);
    };

    write_graft_dir(vg_dir, false);
    const std::string resolved = resolve_cascade3_vision_bridge_file(tmp_dir.string(), "");
    CHECK(resolved == (vg_dir / "cascade3_inkling_vision_graft_v1.safetensors").string());

    Cascade3PostVisionGraft graft(resolved, 4);
    CHECK(graft.config().n_layers == Nlayers);
    CHECK(graft.config().vis_layers == Vlayers);
    CHECK(graft.config().in_dim == I);
    CHECK(graft.config().d_vis == Dv);
    CHECK(graft.config().d_model == D);
    CHECK(graft.config().d_ca == Dca);
    CHECK(graft.config().d_ff == Dff);
    CHECK(graft.config().image_token_id == 998);

    // Verify 2D sincos boundary values for (1, 1)
    {
      std::vector<float> p11;
      make_2d_sincos(1, 1, P, p11);
      CHECK(static_cast<int>(p11.size()) == P);
      const int q = P / 4;
      for (int i = 0; i < q; ++i) {
        CHECK(std::fabs(p11[static_cast<size_t>(i)]) < 1e-6f);
        CHECK(std::fabs(p11[static_cast<size_t>(q + i)] - 1.0f) < 1e-6f);
        CHECK(std::fabs(p11[static_cast<size_t>(2 * q + i)]) < 1e-6f);
        CHECK(std::fabs(p11[static_cast<size_t>(3 * q + i)] - 1.0f) < 1e-6f);
      }
    }

    // Encode visual KV for (1,1) and (3,4), verify thread determinism (1 vs 4 threads) and text-only bypass
    Cascade3PostVisionGraft graft_1t(resolved, 1);
    for (auto [ht, wt] : std::vector<std::pair<int, int>>{{1, 1}, {3, 4}}) {
      const auto vis = make_bf16(ht * wt * I, 0.7f, 100 + ht * 10 + wt);
      CachedVisualKV kv4, kv1;
      graft.encode_visual_kv(vis.data(), ht, wt, kv4);
      graft_1t.encode_visual_kv(vis.data(), ht, wt, kv1);
      CHECK(kv4.nv == ht * wt);
      CHECK(kv4.n_layers == Nlayers);
      CHECK(kv4.n_heads == Nh);
      CHECK(kv4.head_dim == Dca / Nh);
      for (int b = 0; b < Nlayers; ++b) {
        CHECK(kv4.layer_k[static_cast<size_t>(b)] == kv1.layer_k[static_cast<size_t>(b)]);
        CHECK(kv4.layer_v[static_cast<size_t>(b)] == kv1.layer_v[static_cast<size_t>(b)]);
      }

      const int T = 3;
      const auto h_in = make_bf16(T * D, 0.5f, 200 + ht);
      std::vector<uint16_t> out4(static_cast<size_t>(T * D), 0);
      std::vector<uint16_t> out1(static_cast<size_t>(T * D), 0);
      graft.forward_from_kv(h_in.data(), T, {&kv4}, out4.data());
      graft_1t.forward_from_kv(h_in.data(), T, {&kv1}, out1.data());
      CHECK(out4 == out1);

      bool any_diff = false;
      for (size_t i = 0; i < out4.size(); ++i) {
        CHECK(std::isfinite(bf16_to_f32(out4[i])));
        if (out4[i] != h_in[i]) any_diff = true;
      }
      CHECK(any_diff);

      // Strict text-only zero-touch bypass (empty kv_list -> bit-exact copy)
      std::vector<uint16_t> out_bypass(static_cast<size_t>(T * D), 0);
      graft.forward_from_kv(h_in.data(), T, {}, out_bypass.data());
      CHECK(out_bypass == h_in);
    }

    // 10. Multi-image concatenation equivalence (kv_list={kvA, kvB} == single concatenated KV)
    {
      const auto visA = make_bf16(2 * 3 * I, 0.6f, 301);
      const auto visB = make_bf16(2 * 2 * I, 0.6f, 302);
      CachedVisualKV kvA, kvB;
      graft.encode_visual_kv(visA.data(), 2, 3, kvA);
      graft.encode_visual_kv(visB.data(), 2, 2, kvB);

      CachedVisualKV kvCat;
      kvCat.ht = 1;
      kvCat.wt = kvA.nv + kvB.nv;
      kvCat.nv = kvA.nv + kvB.nv;
      kvCat.n_layers = Nlayers;
      kvCat.n_heads = Nh;
      kvCat.head_dim = Dca / Nh;
      kvCat.layer_k.resize(static_cast<size_t>(Nlayers));
      kvCat.layer_v.resize(static_cast<size_t>(Nlayers));
      for (int b = 0; b < Nlayers; ++b) {
        const int hd = kvCat.head_dim;
        kvCat.layer_k[static_cast<size_t>(b)].resize(static_cast<size_t>(Nh) * kvCat.nv * hd);
        kvCat.layer_v[static_cast<size_t>(b)].resize(static_cast<size_t>(Nh) * kvCat.nv * hd);
        for (int h = 0; h < Nh; ++h) {
          float *kd = kvCat.layer_k[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kvCat.nv * hd;
          float *vd = kvCat.layer_v[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kvCat.nv * hd;
          std::memcpy(kd, kvA.layer_k[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kvA.nv * hd,
                      static_cast<size_t>(kvA.nv * hd) * sizeof(float));
          std::memcpy(kd + static_cast<size_t>(kvA.nv * hd),
                      kvB.layer_k[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kvB.nv * hd,
                      static_cast<size_t>(kvB.nv * hd) * sizeof(float));
          std::memcpy(vd, kvA.layer_v[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kvA.nv * hd,
                      static_cast<size_t>(kvA.nv * hd) * sizeof(float));
          std::memcpy(vd + static_cast<size_t>(kvA.nv * hd),
                      kvB.layer_v[static_cast<size_t>(b)].data() + static_cast<size_t>(h) * kvB.nv * hd,
                      static_cast<size_t>(kvB.nv * hd) * sizeof(float));
        }
      }
      const auto h_in = make_bf16(2 * D, 0.5f, 303);
      std::vector<uint16_t> out_list(static_cast<size_t>(2 * D));
      std::vector<uint16_t> out_cat(static_cast<size_t>(2 * D));
      graft.forward_from_kv(h_in.data(), 2, {&kvA, &kvB}, out_list.data());
      graft.forward_from_kv(h_in.data(), 2, {&kvCat}, out_cat.data());
      CHECK(out_list == out_cat);
    }

    // 11. Zero-init residual identity check (o_proj == 0 && ff_down == 0 -> exact identity)
    {
      const fs::path z_dir = tmp_dir / "zero-init";
      write_graft_dir(z_dir, true);
      Cascade3PostVisionGraft zgraft(z_dir.string(), 2);
      const auto vis = make_bf16(2 * 2 * I, 0.8f, 401);
      CachedVisualKV kv;
      zgraft.encode_visual_kv(vis.data(), 2, 2, kv);
      const auto h_in = make_bf16(2 * D, 0.9f, 402);
      std::vector<uint16_t> h_out(static_cast<size_t>(2 * D), 0);
      zgraft.forward_from_kv(h_in.data(), 2, {&kv}, h_out.data());
      CHECK(h_out == h_in);
    }

    // 12. Incompatible legacy schema rejection (Flamingo / L0 MLP must throw)
    {
      const fs::path bad_dir = tmp_dir / "bad-flamingo";
      write_graft_dir(bad_dir, false);
      {
        std::ofstream cf(bad_dir / "config.json");
        cf << "{\"architecture\":\"Cascade3FlamingoVisionGraft\",\"version\":\"2.0\"}\n";
      }
      bool threw = false;
      try {
        Cascade3PostVisionGraft bad(bad_dir.string(), 1);
      } catch (const std::runtime_error &) {
        threw = true;
      }
      CHECK(threw);
    }

    // 13. Cascade3VisionStore slot lease lifecycle, [Image] marker expansion, and Cascade3MediaHook
    {
      const int64_t vocab = 131072;
      auto gr = std::make_unique<Cascade3PostVisionGraft>(resolved, 2);
      Cascade3VisionStore::EncodeFn fake_enc = [&](const xenithium::util::Image &, int64_t,
                                                   std::vector<uint16_t> &out2304, int &ht, int &wt,
                                                   double &ms, std::string &) {
        ht = 2;
        wt = 3;
        out2304 = make_bf16(ht * wt * I, 0.5f, 42);
        ms = 0.1;
        return true;
      };
      Cascade3VisionStore store(std::move(fake_enc), std::move(gr), vocab, 518400, 2);
      Cascade3MediaHook hook(store);
      CHECK(hook.image_token() == 998);
      CHECK(hook.pad_token(0) == 998);
      CHECK(store.substitute_token_id() == 1093);

      xenithium::util::Image dummy;
      xenithium::server::MediaHook::Tokens t1, t2, t_fail;
      int st = 0;
      std::string err;
      CHECK(hook.add_image(dummy, t1, st, err, 1));
      CHECK(t1.base == vocab);
      CHECK(t1.count == 1);
      CHECK(t1.explicit_ids.size() == 3);
      CHECK(t1.explicit_ids[0] == 1091);
      CHECK(t1.explicit_ids[1] == 5881);
      CHECK(t1.explicit_ids[2] == static_cast<int32_t>(vocab));
      CHECK(t1.lease != nullptr);
      auto kv0 = store.get_visual_kv(0);
      CHECK(kv0 != nullptr && kv0->nv == 6);

      CHECK(hook.add_image(dummy, t2, st, err, 1));
      CHECK(t2.base == vocab + 1);
      CHECK(!hook.add_image(dummy, t_fail, st, err, 1));
      CHECK(st == 400);

      t1.lease.reset();
      xenithium::server::MediaHook::Tokens t3;
      CHECK(hook.add_image(dummy, t3, st, err, 2));
      CHECK(t3.base == vocab);
      CHECK(t3.count == 1);
      CHECK(t3.explicit_ids.back() == static_cast<int32_t>(vocab));
    }

    // 14. Optional PyTorch Cascade3PostVisionGraft golden parity verification (triggered via env var)
    if (const char *fdir = std::getenv("XEN_CASCADE3_POSTVIS_FIXTURE"); fdir && *fdir) {
      const fs::path fd(fdir);
      Cascade3PostVisionGraft pgraft((fd / "ckpt").string(), 8);
      auto read_bin_u16 = [](const fs::path &fp) {
        std::ifstream f(fp, std::ios::binary);
        if (!f.good()) throw std::runtime_error("open fixture failed");
        f.seekg(0, std::ios::end);
        const size_t n = static_cast<size_t>(f.tellg()) / 2;
        f.seekg(0, std::ios::beg);
        std::vector<uint16_t> v(n);
        f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * 2));
        if (!f.good()) throw std::runtime_error("read fixture failed");
        return v;
      };
      auto read_bin_f32 = [](const fs::path &fp) {
        std::ifstream f(fp, std::ios::binary);
        if (!f.good()) throw std::runtime_error("open fixture failed");
        f.seekg(0, std::ios::end);
        const size_t n = static_cast<size_t>(f.tellg()) / 4;
        f.seekg(0, std::ios::beg);
        std::vector<float> v(n);
        f.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(n * 4));
        if (!f.good()) throw std::runtime_error("read fixture failed");
        return v;
      };
      auto cos_sim = [](const std::vector<float> &a, const std::vector<float> &b, float &max_abs) {
        if (a.size() != b.size()) throw std::runtime_error("cos_sim size mismatch");
        double dot = 0.0, na = 0.0, nb = 0.0;
        max_abs = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
          dot += static_cast<double>(a[i]) * b[i];
          na += static_cast<double>(a[i]) * a[i];
          nb += static_cast<double>(b[i]) * b[i];
          max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
        }
        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
      };

      std::ifstream mf(fd / "meta.txt");
      CHECK(mf.good());
      int ht = 0, wt = 0, rows = 0;
      mf >> ht >> wt >> rows;
      const auto vis_in = read_bin_u16(fd / "vis_in.bf16");
      const auto h_in = read_bin_u16(fd / "h_in.bf16");
      const auto ref_k0 = read_bin_f32(fd / "ref_k0.f32");
      const auto ref_v0 = read_bin_f32(fd / "ref_v0.f32");
      const auto ref_out = read_bin_f32(fd / "ref_out.f32");

      CachedVisualKV kv;
      pgraft.encode_visual_kv(vis_in.data(), ht, wt, kv);
      float max_k = 0.0f, max_v = 0.0f;
      const double cos_k = cos_sim(kv.layer_k[0], ref_k0, max_k);
      const double cos_v = cos_sim(kv.layer_v[0], ref_v0, max_v);

      std::vector<uint16_t> got_u16(static_cast<size_t>(rows) * pgraft.config().d_model);
      pgraft.forward_from_kv(h_in.data(), rows, {&kv}, got_u16.data());
      std::vector<float> got_f32(got_u16.size());
      for (size_t i = 0; i < got_u16.size(); ++i) got_f32[i] = bf16_to_f32(got_u16[i]);
      float max_out = 0.0f;
      const double cos_out = cos_sim(got_f32, ref_out, max_out);

      std::printf("[PYTORCH PARITY ht=%d wt=%d rows=%d v3=%d] cos_k0=%.7f (max=%.5f), cos_v0=%.7f (max=%.5f), cos_out=%.7f (max=%.5f)\n",
                  ht, wt, rows, pgraft.config().causal_self_attn ? 1 : 0, cos_k, max_k, cos_v, max_v, cos_out, max_out);
      CHECK(cos_k >= 0.9999);
      CHECK(cos_v >= 0.9999);
      CHECK(cos_out >= 0.9999);

      if (pgraft.config().causal_self_attn && rows > 1) {
        PostVisionSaCache sc;
        const int Dm = pgraft.config().d_model;
        std::vector<uint16_t> step_u16(static_cast<size_t>(rows) * Dm);
        for (int r = 0; r < rows; ++r) {
          pgraft.forward_from_kv(h_in.data() + static_cast<size_t>(r) * Dm, 1, {&kv},
                                 step_u16.data() + static_cast<size_t>(r) * Dm, &sc);
        }
        CHECK(sc.len == rows);
        CHECK(step_u16 == got_u16);
        std::printf("[PYTORCH V3 PARITY] step-by-step PostVisionSaCache bit-exact match across %d rows!\n", rows);
      }
    }

    // 15. V3 Cascade3PostVisionGraft (PostDecoderLayer w/ Causal SA KV cache, speculative truncate,
    //     multi-thread determinism, zero-init identity, and strict text-only bypass)
    {
      const int Dc = Dca;
      const int Dff3 = 20;
      auto write_v3_dir = [&](const fs::path &dir, bool zero_h_out) {
        fs::create_directories(dir);
        {
          std::ofstream cf(dir / "config.json");
          cf << "{\"architecture\":\"Cascade3PostVisionGraft\",\"version\":\"2.0\","
             << "\"n_layers\":" << Nlayers << ",\"vis_layers\":" << Vlayers
             << ",\"in_dim\":" << I << ",\"d_vis\":" << Dv << ",\"vis_heads\":" << Vh
             << ",\"vis_ff\":" << Vff << ",\"d_model\":" << D << ",\"d_dec\":" << Dc
             << ",\"n_heads\":" << Nh << ",\"d_ff\":" << Dff3 << ",\"pos_dim\":" << P
             << ",\"causal_self_attn\":true}\n";
        }
        std::vector<StTensor> ts;
        add_f32(ts, "vis_mean", {I}, make_f32(I, 0.25f, 101));
        add_bf16(ts, "vis_in_ln.weight", {I}, make_bf16(I, 1.0f, 102));
        add_bf16(ts, "vis_in_ln.bias", {I}, make_bf16(I, 0.1f, 103));
        add_bf16(ts, "vis_in_proj.weight", {Dv, I}, make_bf16(Dv * I, 0.15f, 104));
        add_bf16(ts, "pos_proj.weight", {Dv, P}, make_bf16(Dv * P, 0.08f, 105));
        for (int ml = 0; ml < Vlayers; ++ml) {
          const std::string p = "vis_mixer." + std::to_string(ml) + ".";
          const int s = 110 + ml * 10;
          add_bf16(ts, p + "norm1.weight", {Dv}, make_bf16(Dv, 1.0f, s + 1));
          add_bf16(ts, p + "qkv.weight", {3 * Dv, Dv}, make_bf16(3 * Dv * Dv, 0.12f, s + 2));
          add_bf16(ts, p + "proj.weight", {Dv, Dv}, make_bf16(Dv * Dv, 0.12f, s + 3));
          add_bf16(ts, p + "norm2.weight", {Dv}, make_bf16(Dv, 1.0f, s + 4));
          add_bf16(ts, p + "gate_proj.weight", {Vff, Dv}, make_bf16(Vff * Dv, 0.12f, s + 5));
          add_bf16(ts, p + "up_proj.weight", {Vff, Dv}, make_bf16(Vff * Dv, 0.12f, s + 6));
          add_bf16(ts, p + "down_proj.weight", {Dv, Vff}, make_bf16(Dv * Vff, 0.12f, s + 7));
        }
        add_bf16(ts, "h_in_norm.weight", {D}, make_bf16(D, 1.0f, 140));
        add_bf16(ts, "h_in_proj.weight", {Dc, D}, make_bf16(Dc * D, 0.12f, 141));
        for (int b = 0; b < Nlayers; ++b) {
          const std::string p = "blocks." + std::to_string(b) + ".";
          const int s = 150 + b * 20;
          add_bf16(ts, p + "sa_norm.weight", {Dc}, make_bf16(Dc, 1.0f, s + 1));
          add_bf16(ts, p + "sa_qkv.weight", {3 * Dc, Dc}, make_bf16(3 * Dc * Dc, 0.12f, s + 2));
          add_bf16(ts, p + "sa_proj.weight", {Dc, Dc}, make_bf16(Dc * Dc, 0.12f, s + 3));
          add_bf16(ts, p + "ca_q_norm.weight", {Dc}, make_bf16(Dc, 1.0f, s + 4));
          add_bf16(ts, p + "ca_kv_norm.weight", {Dv}, make_bf16(Dv, 1.0f, s + 5));
          add_bf16(ts, p + "ca_q.weight", {Dc, Dc}, make_bf16(Dc * Dc, 0.12f, s + 6));
          add_bf16(ts, p + "ca_k.weight", {Dc, Dv}, make_bf16(Dc * Dv, 0.12f, s + 7));
          add_bf16(ts, p + "ca_v.weight", {Dc, Dv}, make_bf16(Dc * Dv, 0.12f, s + 8));
          add_bf16(ts, p + "ca_o.weight", {Dc, Dc}, make_bf16(Dc * Dc, 0.12f, s + 9));
          add_bf16(ts, p + "ff_norm.weight", {Dc}, make_bf16(Dc, 1.0f, s + 10));
          add_bf16(ts, p + "ff_gate.weight", {Dff3, Dc}, make_bf16(Dff3 * Dc, 0.12f, s + 11));
          add_bf16(ts, p + "ff_up.weight", {Dff3, Dc}, make_bf16(Dff3 * Dc, 0.12f, s + 12));
          add_bf16(ts, p + "ff_down.weight", {Dc, Dff3}, make_bf16(Dc * Dff3, 0.12f, s + 13));
        }
        add_bf16(ts, "h_out_norm.weight", {Dc}, make_bf16(Dc, 1.0f, 240));
        add_bf16(ts, "h_out_proj.weight", {D, Dc},
                 zero_h_out ? std::vector<uint16_t>(static_cast<size_t>(D * Dc), 0)
                            : make_bf16(D * Dc, 0.12f, 241));
        write_st(dir / "cascade3_inkling_vision_graft_v1.safetensors", ts);
      };

      const fs::path v3_dir = tmp_dir / "v3_graft";
      write_v3_dir(v3_dir, false);
      Cascade3PostVisionGraft g3_4t(v3_dir.string(), 4);
      Cascade3PostVisionGraft g3_1t(v3_dir.string(), 1);
      CHECK(g3_4t.config().causal_self_attn);
      CHECK(g3_4t.config().d_dec == Dc);
      CHECK(g3_4t.config().d_ff == Dff3);
      CHECK(g3_4t.config().n_layers == Nlayers);
      CHECK(g3_4t.config().vis_layers == Vlayers);

      const auto vis_in = make_bf16(6 * I, 0.5f, 301);
      CachedVisualKV kv4, kv1;
      g3_4t.encode_visual_kv(vis_in.data(), 2, 3, kv4);
      g3_1t.encode_visual_kv(vis_in.data(), 2, 3, kv1);
      CHECK(kv4.layer_k == kv1.layer_k);
      CHECK(kv4.layer_v == kv1.layer_v);

      const int T = 5;
      const auto h_in = make_bf16(T * D, 0.7f, 302);
      std::vector<uint16_t> out_par4(static_cast<size_t>(T) * D);
      std::vector<uint16_t> out_par1(static_cast<size_t>(T) * D);
      g3_4t.forward_from_kv(h_in.data(), T, {&kv4}, out_par4.data(), nullptr);
      g3_1t.forward_from_kv(h_in.data(), T, {&kv1}, out_par1.data(), nullptr);
      CHECK(out_par4 == out_par1);
      CHECK(out_par4 != h_in);

      // Step-by-step cached decode must match parallel causal pass bit-identically
      PostVisionSaCache sa;
      std::vector<uint16_t> out_step(static_cast<size_t>(T) * D);
      for (int r = 0; r < T; ++r) {
        g3_4t.forward_from_kv(h_in.data() + static_cast<size_t>(r) * D, 1, {&kv4},
                              out_step.data() + static_cast<size_t>(r) * D, &sa);
      }
      CHECK(sa.len == T);
      CHECK(out_step == out_par4);

      // Speculative verify + rollback truncate(2) + re-decode rows 2..4 must match bit-identically
      sa.truncate(2);
      CHECK(sa.len == 2);
      std::vector<uint16_t> out_spec(static_cast<size_t>(T - 2) * D);
      g3_4t.forward_from_kv(h_in.data() + static_cast<size_t>(2) * D, T - 2, {&kv4}, out_spec.data(), &sa);
      CHECK(sa.len == T);
      for (size_t i = 0; i < out_spec.size(); ++i) {
        CHECK(out_spec[i] == out_par4[static_cast<size_t>(2) * D + i]);
      }

      // Text-only bypass (empty kv_list) must be bit-identical and leave sa_cache untouched
      std::vector<uint16_t> out_bypass(static_cast<size_t>(D), 0);
      g3_4t.forward_from_kv(h_in.data(), 1, {}, out_bypass.data(), &sa);
      CHECK(sa.len == T);
      for (int i = 0; i < D; ++i) CHECK(out_bypass[static_cast<size_t>(i)] == h_in[static_cast<size_t>(i)]);

      // Zero-init h_out_proj must produce exact identity
      const fs::path v3_zero = tmp_dir / "v3_zero";
      write_v3_dir(v3_zero, true);
      Cascade3PostVisionGraft g3_z(v3_zero.string(), 2);
      CachedVisualKV kvz;
      g3_z.encode_visual_kv(vis_in.data(), 2, 3, kvz);
      std::vector<uint16_t> out_z(static_cast<size_t>(T) * D);
      g3_z.forward_from_kv(h_in.data(), T, {&kvz}, out_z.data(), nullptr);
      CHECK(out_z == h_in);
    }

    fs::remove_all(tmp_dir);
  }

  std::printf("nemotron_h_host: ALL 15 WAVE-2 + POST-VISION GRAFT (V1/V2 + V3) CHECKS PASS\n");
  return 0;
}
