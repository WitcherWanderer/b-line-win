#include "xenithium/arch/nemotron_h/config.hpp"

#include <stdexcept>

namespace xenithium::arch::nemotron_h {

namespace {

int int_or(const json::Value &v, const char *key, int def) {
  const json::Value *p = v.get(key);
  if (p && p->is_number()) return static_cast<int>(p->num);
  return def;
}

float flt_or(const json::Value &v, const char *key, float def) {
  const json::Value *p = v.get(key);
  if (p && p->is_number()) return static_cast<float>(p->num);
  return def;
}

bool bool_or(const json::Value &v, const char *key, bool def) {
  const json::Value *p = v.get(key);
  if (p && p->is_bool()) return p->b;
  return def;
}

std::string str_or(const json::Value &v, const char *key, const char *def) {
  const std::string *p = v.get_string(key);
  return p ? *p : std::string(def);
}

}  // namespace

bool Config::matches(const model::ModelConfig &mc) {
  const json::Value &r = mc.root();
  const std::string mt = str_or(r, "model_type", "");
  if (mt == "nemotron_h") return true;
  if (const json::Value *a = r.get_array("architectures")) {
    for (const auto &el : a->arr) {
      if (el.is_string() && el.str == "NemotronHForCausalLM") return true;
    }
  }
  return false;
}

Config Config::parse(const model::ModelConfig &mc) {
  const json::Value &r = mc.root();
  Config c;
  c.hidden = int_or(r, "hidden_size", c.hidden);
  c.layers = int_or(r, "num_hidden_layers", c.layers);
  c.vocab = int_or(r, "vocab_size", c.vocab);
  c.max_pos = int_or(r, "max_position_embeddings", c.max_pos);
  c.rms_eps = flt_or(r, "layer_norm_epsilon", flt_or(r, "norm_eps", c.rms_eps));
  if (const json::Value *e = r.get("eos_token_id")) {
    if (e->is_number()) c.eos_token_id = static_cast<int>(e->num);
    else if (e->is_array() && !e->arr.empty() && e->arr[0].is_number())
      c.eos_token_id = static_cast<int>(e->arr[0].num);
  }

  c.mamba_heads = int_or(r, "mamba_num_heads", c.mamba_heads);
  c.mamba_head_dim = int_or(r, "mamba_head_dim", c.mamba_head_dim);
  c.ssm_state_size = int_or(r, "ssm_state_size", c.ssm_state_size);
  c.n_groups = int_or(r, "n_groups", c.n_groups);
  c.conv_kernel = int_or(r, "conv_kernel", c.conv_kernel);
  c.use_conv_bias = bool_or(r, "use_conv_bias", c.use_conv_bias);
  // NVIDIA configuration_nemotron_h.py uses mamba_dt_limit = (0.0, inf) at runtime;
  // config.json's time_step_min=0.001 is init-only (clamping dt>=0.001 saturates long-memory SSM heads past 16K!).
  if (const json::Value *lim = r.get_array("time_step_limit"); lim && !lim->arr.empty() && lim->arr[0].is_number()) {
    c.time_step_min = static_cast<float>(lim->arr[0].num);
  } else {
    c.time_step_min = 0.0f;
  }

  c.n_experts = int_or(r, "n_routed_experts", c.n_experts);
  c.topk = int_or(r, "num_experts_per_tok", c.topk);
  c.moe_inter = int_or(r, "moe_intermediate_size", int_or(r, "intermediate_size", c.moe_inter));
  c.shared_inter = int_or(r, "moe_shared_expert_intermediate_size", c.shared_inter);
  c.routed_scaling_factor = flt_or(r, "routed_scaling_factor", c.routed_scaling_factor);
  c.norm_topk_prob = bool_or(r, "norm_topk_prob", c.norm_topk_prob);

  c.attn_heads = int_or(r, "num_attention_heads", c.attn_heads);
  c.kv_heads = int_or(r, "num_key_value_heads", c.kv_heads);
  c.head_dim = int_or(r, "head_dim", c.head_dim);

  c.hybrid_pattern = str_or(r, "hybrid_override_pattern", "");
  if (static_cast<int>(c.hybrid_pattern.size()) != c.layers) {
    throw std::runtime_error("nemotron_h: hybrid_override_pattern length (" +
                             std::to_string(c.hybrid_pattern.size()) + ") != num_hidden_layers (" +
                             std::to_string(c.layers) + ")");
  }
  c.layer_kinds.resize(c.layers);
  c.mamba_slot.assign(c.layers, -1);
  c.moe_slot.assign(c.layers, -1);
  c.attn_slot.assign(c.layers, -1);
  c.n_mamba = c.n_moe = c.n_attn = 0;
  for (int i = 0; i < c.layers; ++i) {
    const char ch = c.hybrid_pattern[i];
    if (ch == 'M') {
      c.layer_kinds[i] = LayerKind::mamba;
      c.mamba_slot[i] = c.n_mamba++;
    } else if (ch == 'E') {
      c.layer_kinds[i] = LayerKind::moe;
      c.moe_slot[i] = c.n_moe++;
    } else if (ch == '*') {
      c.layer_kinds[i] = LayerKind::attention;
      c.attn_slot[i] = c.n_attn++;
    } else {
      throw std::runtime_error(std::string("nemotron_h: unsupported pattern char '") + ch + "'");
    }
  }
  return c;
}

}  // namespace xenithium::arch::nemotron_h
