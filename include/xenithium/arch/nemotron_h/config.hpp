#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "xenithium/model/config.hpp"

namespace xenithium::arch::nemotron_h {

enum class LayerKind : uint8_t {
  mamba = 0,     // 'M'
  moe = 1,       // 'E'
  attention = 2, // '*'
};

struct Config {
  int hidden = 2688;
  int layers = 52;
  int vocab = 131072;
  int max_pos = 1048576;
  float rms_eps = 1e-5f;
  int eos_token_id = 11;

  // Hybrid pattern: e.g. "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
  std::string hybrid_pattern;
  std::vector<LayerKind> layer_kinds;
  std::vector<int> mamba_slot;  // layer -> 0..n_mamba-1 (-1 if not mamba)
  std::vector<int> moe_slot;    // layer -> 0..n_moe-1 (-1 if not moe)
  std::vector<int> attn_slot;   // layer -> 0..n_attn-1 (-1 if not attn)
  int n_mamba = 0;
  int n_moe = 0;
  int n_attn = 0;

  // Mamba-2
  int mamba_heads = 64;
  int mamba_head_dim = 64;     // d_inner = 4096
  int ssm_state_size = 128;
  int n_groups = 8;
  int conv_kernel = 4;
  bool use_conv_bias = true;
  float time_step_min = 0.0f;  // runtime mamba_dt_limit[0] = 0.0 (init time_step_min=0.001 saturates >16K SSM!)
  int mamba_d_inner() const { return mamba_heads * mamba_head_dim; }
  int mamba_conv_dim() const { return mamba_d_inner() + 2 * n_groups * ssm_state_size; }
  int mamba_in_proj_dim() const { return mamba_d_inner() + mamba_conv_dim() + mamba_heads; }
  int mamba_group_size() const { return mamba_d_inner() / n_groups; }

  // Sparse MoE (ReLU^2, 2 matrices per expert: up_proj + down_proj)
  int n_experts = 128;
  int topk = 6;
  int moe_inter = 1856;
  int shared_inter = 3712;
  float routed_scaling_factor = 2.5f;
  bool norm_topk_prob = true;

  // Attention (Pure NoPE GQA)
  int attn_heads = 32;
  int kv_heads = 2;
  int head_dim = 128;

  static bool matches(const model::ModelConfig &mc);
  static Config parse(const model::ModelConfig &mc);
};

}  // namespace xenithium::arch::nemotron_h
