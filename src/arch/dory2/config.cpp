#include "xenithium/arch/dory2/config.hpp"

#include <stdexcept>

namespace xenithium::arch::dory2 {

bool Config::matches(const model::ModelConfig &mc) {
  if (mc.model_type() == "dory2") return true;
  for (const auto &a : mc.architectures()) {
    if (a == "Dory2ForCausalLM") return true;
  }
  return false;
}

Config Config::parse(const model::ModelConfig &mc) {
  const auto &t = mc.text();
  Config c;
  c.hidden = static_cast<int>(model::ModelConfig::need_int(t, "hidden_size"));
  c.layers = static_cast<int>(model::ModelConfig::need_int(t, "num_hidden_layers"));
  c.vocab = static_cast<int>(model::ModelConfig::need_int(t, "vocab_size"));
  c.max_pos = static_cast<int>(model::ModelConfig::int_or(t, "max_position_embeddings", 262144));
  c.rms_eps = static_cast<float>(model::ModelConfig::num_or(t, "rms_norm_eps", 1e-5));
  c.tie_word_embeddings = t.get("tie_word_embeddings") != nullptr ? model::ModelConfig::need_bool(t, "tie_word_embeddings") : false;
  c.bos_token_id = static_cast<int>(model::ModelConfig::int_or(t, "bos_token_id", 1));
  c.eos_token_id = static_cast<int>(model::ModelConfig::int_or(t, "eos_token_id", 11));
  c.pad_token_id = static_cast<int>(model::ModelConfig::int_or(t, "pad_token_id", 11));

  c.n_input_layers = static_cast<int>(model::ModelConfig::need_int(t, "n_input_layers"));
  c.n_recurrent_layers = static_cast<int>(model::ModelConfig::need_int(t, "n_recurrent_layers"));
  c.n_output_layers = static_cast<int>(model::ModelConfig::need_int(t, "n_output_layers"));
  c.n_recurrent_loops = static_cast<int>(model::ModelConfig::int_or(t, "n_recurrent_loops", 4));
  c.loop_conditioning_hidden_size =
      static_cast<int>(model::ModelConfig::int_or(t, "loop_conditioning_hidden_size", 256));
  c.loop_conditioning_max_loops =
      static_cast<int>(model::ModelConfig::int_or(t, "loop_conditioning_max_loops", c.n_recurrent_loops));
  c.loop_adapter_rank = static_cast<int>(model::ModelConfig::int_or(t, "loop_adapter_rank", 256));
  c.loop_input_mixing =
      t.get("loop_input_mixing") != nullptr ? model::ModelConfig::need_bool(t, "loop_input_mixing") : true;

  c.num_attention_heads = static_cast<int>(model::ModelConfig::need_int(t, "num_attention_heads"));
  c.num_key_value_heads = static_cast<int>(model::ModelConfig::need_int(t, "num_key_value_heads"));
  c.head_dim = static_cast<int>(model::ModelConfig::int_or(t, "head_dim", c.hidden / c.num_attention_heads));

  c.intermediate_size = static_cast<int>(model::ModelConfig::need_int(t, "intermediate_size"));
  c.hidden_act = model::ModelConfig::str_or(t, "hidden_act", "relu2");

  c.linear_num_key_heads = static_cast<int>(model::ModelConfig::need_int(t, "linear_num_key_heads"));
  c.linear_key_head_dim = static_cast<int>(model::ModelConfig::need_int(t, "linear_key_head_dim"));
  c.linear_num_value_heads = static_cast<int>(model::ModelConfig::need_int(t, "linear_num_value_heads"));
  c.linear_value_head_dim = static_cast<int>(model::ModelConfig::need_int(t, "linear_value_head_dim"));
  c.linear_conv_kernel_dim = static_cast<int>(model::ModelConfig::int_or(t, "linear_conv_kernel_dim", 4));
  c.linear_num_householder = static_cast<int>(model::ModelConfig::int_or(t, "linear_num_householder", 3));

  if (c.n_input_layers < 0 || c.n_recurrent_layers < 0 || c.n_output_layers < 0 ||
      c.n_input_layers + c.n_recurrent_layers + c.n_output_layers != c.layers) {
    throw std::runtime_error("dory2 config.json: n_input_layers + n_recurrent_layers + n_output_layers != num_hidden_layers");
  }
  if (c.hidden <= 0 || c.hidden % 32 != 0) {
    throw std::runtime_error("dory2 config.json: hidden_size must be a positive multiple of 32");
  }
  if (c.num_attention_heads <= 0 || c.num_key_value_heads <= 0 || c.head_dim <= 0 ||
      c.num_attention_heads % c.num_key_value_heads != 0) {
    throw std::runtime_error("dory2 config.json: num_attention_heads must be divisible by num_key_value_heads");
  }
  if (c.linear_num_key_heads <= 0 || c.linear_key_head_dim <= 0 ||
      c.linear_num_value_heads <= 0 || c.linear_value_head_dim <= 0 ||
      c.linear_num_householder < 1 ||
      c.linear_num_value_heads % c.linear_num_key_heads != 0 ||
      c.gdp_value_dim() % c.linear_num_key_heads != 0) {
    throw std::runtime_error("dory2 config.json: linear_num_value_heads must be divisible by linear_num_key_heads");
  }
  if (c.n_recurrent_loops < 1 || c.loop_conditioning_max_loops < 1 || c.loop_conditioning_max_loops > 16) {
    throw std::runtime_error("dory2 config.json: loop counts must be in [1, 16]");
  }
  if (c.intermediate_size <= 0 || c.intermediate_size % 32 != 0) {
    throw std::runtime_error("dory2 config.json: intermediate_size must be positive multiple of 32");
  }
  if (c.loop_conditioning_hidden_size <= 0 || c.loop_conditioning_hidden_size % 2 != 0) {
    throw std::runtime_error("dory2 config.json: loop_conditioning_hidden_size must be positive even");
  }
  if (c.linear_conv_kernel_dim < 2) {
    throw std::runtime_error("dory2 config.json: linear_conv_kernel_dim must be >= 2");
  }

  const auto ltypes = model::ModelConfig::need_strs(t, "layer_types");
  if (static_cast<int>(ltypes.size()) != c.layers) {
    throw std::runtime_error("dory2 config.json: layer_types length mismatch");
  }

  c.layer_kinds.reserve(c.layers);
  c.gdp_slot.assign(c.layers, -1);
  c.attn_slot.assign(c.layers, -1);
  c.mlp_slot.assign(c.layers, -1);

  for (int i = 0; i < c.layers; ++i) {
    const auto &lt = ltypes[i];
    if (lt == "linear_attention") {
      c.layer_kinds.push_back(LayerKind::linear_attention);
      c.gdp_slot[i] = c.n_gdp++;
      if (c.is_recurrent_layer(i)) ++c.n_rec_gdp;
    } else if (lt == "mlp") {
      c.layer_kinds.push_back(LayerKind::mlp);
      c.mlp_slot[i] = c.n_mlp++;
    } else if (lt == "full_attention") {
      c.layer_kinds.push_back(LayerKind::full_attention);
      c.attn_slot[i] = c.n_attn++;
      if (c.is_recurrent_layer(i)) ++c.n_rec_attn;
    } else {
      throw std::runtime_error("dory2 config.json: unsupported layer_type  + lt + ");
    }
  }
  return c;
}

}  // namespace xenithium::arch::dory2
