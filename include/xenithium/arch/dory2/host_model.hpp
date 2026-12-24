#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "xenithium/arch/dory2/config.hpp"
#include "xenithium/model/checkpoint.hpp"

namespace xenithium::arch::dory2 {

enum class WeightFormat : uint8_t {
  bf16 = 0,
  q8_0 = 1,
  w4_g32 = 2,
};

struct HostMatrix {
  WeightFormat fmt = WeightFormat::bf16;
  int rows = 0;
  int cols = 0;
  std::vector<uint16_t> bf16;  // [rows * cols] when fmt == bf16
  std::vector<int8_t> q8;      // [rows * cols] when fmt == q8_0
  std::vector<uint8_t> w4;     // [rows * (cols / 2)] when fmt == w4_g32
  std::vector<uint16_t> scale; // [rows * (cols / 32)] BF16 scales for q8_0/w4_g32
};

struct HostTaps {
  std::vector<float> after_L0;
  std::vector<float> after_L5;
  std::vector<float> after_L13;
  std::vector<float> after_loop0_state;
  std::vector<float> after_loop_final_state;
  std::vector<float> after_norm_f;
};

struct GdpLayerState {
  // conv_state: [conv_dim, conv_w - 1] row-major (channel-major)
  std::vector<float> conv;
  // ssm_state: [HV, V, K] FP32
  std::vector<float> ssm;
};

struct AttnKvLayerState {
  // Flat [seq_len, n_kv, head_dim] FP32
  std::vector<float> k;
  std::vector<float> v;
  int len = 0;
};

struct HostState {
  KvMode kv_mode = KvMode::per_loop;
  int num_loops = 4;
  // Keyed by (layer_idx * 16 + loop_slot)
  std::unordered_map<int, GdpLayerState> gdp;
  std::unordered_map<int, AttnKvLayerState> kv;

  void reset(int loops, KvMode mode = KvMode::per_loop) {
    num_loops = loops;
    kv_mode = mode;
    gdp.clear();
    kv.clear();
  }
};

// Pure-math primitives exposed for hermetic unit testing and CPU reference execution.
float bf16_bits_to_f32(uint16_t b);
uint16_t f32_to_bf16_bits(float f);
float round_bf16(float f);

void sinusoidal_embedding(float value, int dim, std::vector<float> &out);
void rms_norm_f32(const float *x, const float *w, float *out, int n, float eps);
void gated_group_rms_norm_f32(const float *x, const float *z, const float *w, float *out,
                              int n, int group_size, float eps);

void dequant_q8_0_row(const int8_t *q8, const uint16_t *s_bf16, float *out, int cols);
void dequant_w4_g32_row(const uint8_t *w4, const uint16_t *s_bf16, float *out, int cols);

void linear_host(const HostMatrix &w, const float *bias, const float *x, float *y, int rows_x);

// Single-token Householder-M Gated DeltaProduct step (in-place on ssm_state [HV, V, K]).
void gdp_recurrence_token(const float *conv_out_row, const float *b_row, const float *a_row,
                          const float *A_log, const float *dt_bias,
                          float *ssm_state, float *out_row,
                          int M, int H, int HV, int K, int V);

class HostModel {
 public:
  // Loads raw BF16 HF checkpoint OR packed Q8_0 / W4_G32 B-Line pack.
  static HostModel load(const std::string &model_dir);

  const Config &config() const { return cfg_; }
  int num_threads() const { return n_threads_; }
  void set_num_threads(int n) { n_threads_ = n > 0 ? n : 1; }

  // Forward pass for tokens[0..T-1] starting at absolute position `pos` with `num_loops` (1..max_loops).
  // Returns FP32 logits [vocab] for the LAST token.
  std::vector<float> forward(const std::vector<int> &tokens, HostState &state,
                             int pos, int num_loops, HostTaps *taps = nullptr) const;

 private:
  struct SublayerCondRow {
    std::vector<float> scale;         // [hidden]
    std::vector<float> shift;         // [hidden]
    std::vector<float> gate;          // [hidden]
    std::vector<float> adapter_gate;  // [rank]
  };
  struct SeamCondRow {
    std::vector<float> entry_scale;  // [hidden]
    std::vector<float> entry_shift;  // [hidden]
    std::vector<float> exit_gate;    // [hidden]
    std::vector<float> input_mix;    // [hidden]
  };
  struct LayerWeights {
    std::vector<float> norm;  // [hidden]
    // Loop conditioning (only for layers >= n_input_layers)
    HostMatrix lc_down;
    HostMatrix lc_up;
    std::vector<SublayerCondRow> lc_table;  // [loop_table_rows()]
    // MLP
    HostMatrix mlp_up;
    HostMatrix mlp_down;
    // Full Attention
    HostMatrix attn_q;
    HostMatrix attn_k;
    HostMatrix attn_v;
    HostMatrix attn_o;
    // GDP
    HostMatrix gdp_q;
    HostMatrix gdp_k;
    HostMatrix gdp_v;
    HostMatrix gdp_z;
    HostMatrix gdp_a;
    HostMatrix gdp_b;
    HostMatrix gdp_out;
    std::vector<float> gdp_conv_w;   // [conv_dim * conv_w]
    std::vector<float> gdp_A_log;    // [HV]
    std::vector<float> gdp_dt_bias;  // [HV]
    std::vector<float> gdp_norm_w;   // [value_dim]
  };

  Config cfg_;
  int n_threads_ = 16;
  HostMatrix embed_tokens_;
  HostMatrix lm_head_;
  std::vector<float> norm_f_;
  std::vector<float> seam_entry_norm_;
  HostMatrix state_update_proj_;
  std::vector<float> state_update_bias_;
  std::vector<float> state_update_base_alpha_raw_;
  std::vector<SeamCondRow> seam_table_;  // [loop_table_rows()]
  std::vector<LayerWeights> layers_;

  void run_layer(std::vector<float> &x, int T, int li, int loop_slot, HostState &state,
                 int pos, const SublayerCondRow *cond) const;
  void run_mlp(const float *h, float *m, int T, const LayerWeights &lw) const;
  void run_attn(const float *h, float *m, int T, int li, int loop_slot,
                HostState &state, int pos, const LayerWeights &lw) const;
  void run_gdp(const float *h, float *m, int T, int li, int loop_slot,
               HostState &state, const LayerWeights &lw) const;
  void matmul(const HostMatrix &w, const float *bias, const float *x, float *y, int T) const;
};

// Load-time hardware DPAS VNNI-2 group-32 weight packers (exact same byte count as row-major, 0 extra VRAM).
void pack_dory2_q8_vnni(const int8_t *q8, const uint16_t *sc, int rows, int cols,
                        std::vector<int8_t> &q8_out, std::vector<uint16_t> &sc_out);
void pack_dory2_w4_vnni(const uint8_t *w4, const uint16_t *sc, int rows, int cols,
                        std::vector<uint8_t> &w4_out, std::vector<uint16_t> &sc_out);
void pack_dory2_bf16_vnni(const uint16_t *bf, int rows, int cols, std::vector<uint16_t> &bf_out);

}  // namespace xenithium::arch::dory2
