#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"

namespace xenithium::arch::dory2 {

enum class LayerKind : uint8_t {
  linear_attention = 0,  // Householder-3 Gated DeltaProduct (GDP)
  mlp = 1,               // ReLU^2 dense MLP
  full_attention = 2,    // Pure NoPE GQA
};

enum class KvMode : uint8_t {
  per_loop = 0,   // Separate KV slot per recurrent loop (15 total KV layers at K=4)
  last_loop = 1,  // Shared recurrent KV slot overwritten each loop (6 total KV layers)
};

struct Config {
  int hidden = 3072;
  int layers = 52;
  int vocab = 131072;
  int max_pos = 262144;
  float rms_eps = 1e-5f;
  bool tie_word_embeddings = false;
  int bos_token_id = 1;
  int eos_token_id = 11;
  int pad_token_id = 11;

  // Elastic looped recurrent architecture (Prelude + Recurrent x K + Coda)
  int n_input_layers = 14;
  int n_recurrent_layers = 24;
  int n_output_layers = 14;
  int n_recurrent_loops = 4;
  int loop_conditioning_hidden_size = 256;
  int loop_conditioning_max_loops = 4;
  int loop_adapter_rank = 256;
  bool loop_input_mixing = true;

  // Full Attention (Pure NoPE GQA)
  int num_attention_heads = 24;
  int num_key_value_heads = 8;
  int head_dim = 128;

  // Dense ReLU^2 MLP
  int intermediate_size = 12288;
  std::string hidden_act = "relu2";

  // Householder-3 Gated DeltaProduct (GDP)
  int linear_num_key_heads = 8;
  int linear_key_head_dim = 64;
  int linear_num_value_heads = 96;
  int linear_value_head_dim = 32;
  int linear_conv_kernel_dim = 4;
  int linear_num_householder = 3;

  // Per-layer schedule
  std::vector<LayerKind> layer_kinds;
  std::vector<int> gdp_slot;   // layer -> 0..n_gdp-1 (-1 otherwise)
  std::vector<int> attn_slot;  // layer -> 0..n_attn-1 (-1 otherwise)
  std::vector<int> mlp_slot;   // layer -> 0..n_mlp-1 (-1 otherwise)
  int n_gdp = 0;
  int n_attn = 0;
  int n_mlp = 0;
  int n_rec_gdp = 0;
  int n_rec_attn = 0;

  int gdp_key_dim() const { return linear_num_key_heads * linear_key_head_dim; }
  int gdp_value_dim() const { return linear_num_value_heads * linear_value_head_dim; }
  int gdp_conv_dim() const {
    return linear_num_householder * gdp_value_dim() + (linear_num_householder + 1) * gdp_key_dim();
  }
  int gdp_norm_group_size() const { return gdp_value_dim() / linear_num_key_heads; }
  bool is_recurrent_layer(int li) const {
    return li >= n_input_layers && li < n_input_layers + n_recurrent_layers;
  }
  bool is_conditioned(int li) const { return li >= n_input_layers && li < layers; }
  int effective_layers(int num_loops) const {
    return n_input_layers + n_recurrent_layers * num_loops + n_output_layers;
  }
  int total_gdp_state_slots(int num_loops) const {
    return (n_gdp - n_rec_gdp) + n_rec_gdp * num_loops;
  }
  int total_attn_kv_slots(int num_loops, KvMode mode) const {
    if (mode == KvMode::last_loop) return n_attn;
    return (n_attn - n_rec_attn) + n_rec_attn * num_loops;
  }
  static int loop_table_row(int num_loops, int step) {
    return (num_loops - 1) * (num_loops + 2) / 2 + step;
  }
  int loop_table_rows() const {
    return loop_conditioning_max_loops * (loop_conditioning_max_loops + 3) / 2;
  }

  static bool matches(const model::ModelConfig &mc);
  static Config parse(const model::ModelConfig &mc);
};

}  // namespace xenithium::arch::dory2
