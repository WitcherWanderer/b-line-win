#include "xenithium/arch/dory2/arch.hpp"

#include <sstream>
#include <string>

#include "xenithium/arch/dory2/config.hpp"

namespace xenithium::arch::dory2 {

namespace {

using model::Component;
using model::ModelConfig;

bool has_weight(const model::Checkpoint &ck, const std::string &base) {
  if (ck.find(base) != nullptr) return true;
  if (ck.find(base + ".q8") != nullptr && ck.find(base + ".s") != nullptr) return true;
  if (ck.find(base + ".w4") != nullptr && ck.find(base + ".s") != nullptr) return true;
  return false;
}

model::TensorRole classify_name(std::string_view name) {
  model::TensorRole r;
  if (name.find("embed_tokens") != std::string_view::npos) {
    r.comp = Component::embedding;
    return r;
  }
  if (name.find("lm_head") != std::string_view::npos) {
    r.comp = Component::lm_head;
    return r;
  }
  if (name.find("loop_conditioning") != std::string_view::npos ||
      name.find("loop_conditioner") != std::string_view::npos ||
      name.find("loop_seam") != std::string_view::npos ||
      name.find("state_update") != std::string_view::npos) {
    r.comp = Component::hyper_connection;
    return r;
  }
  if (name.find(".mixer.up_proj") != std::string_view::npos ||
      name.find(".mixer.down_proj") != std::string_view::npos) {
    r.comp = Component::dense_mlp;
    return r;
  }
  if (name.find(".mixer.o_proj") != std::string_view::npos) {
    r.comp = Component::attention;
    return r;
  }
  if (name.find(".mixer.conv1d") != std::string_view::npos ||
      name.find(".mixer.A_log") != std::string_view::npos ||
      name.find(".mixer.dt_bias") != std::string_view::npos ||
      name.find(".mixer.z_proj") != std::string_view::npos ||
      name.find(".mixer.a_proj") != std::string_view::npos ||
      name.find(".mixer.b_proj") != std::string_view::npos ||
      name.find(".mixer.out_proj") != std::string_view::npos) {
    r.comp = Component::linear_attention;
    return r;
  }
  if (name.find(".mixer.q_proj") != std::string_view::npos ||
      name.find(".mixer.k_proj") != std::string_view::npos ||
      name.find(".mixer.v_proj") != std::string_view::npos) {
    r.comp = Component::attention;
    return r;
  }
  if (name.find("norm") != std::string_view::npos) {
    r.comp = Component::norm;
    return r;
  }
  r.comp = Component::other;
  return r;
}

class Dory2Arch final : public model::Arch {
 public:
  explicit Dory2Arch(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "dory2"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "dory2 (NVIDIA-Nemotron-Labs-Dory2.0-4B): " << c_.layers << " physical layers ("
      << c_.n_input_layers << " prelude + " << c_.n_recurrent_layers << "x" << c_.n_recurrent_loops
      << " recurrent + " << c_.n_output_layers << " coda = "
      << c_.effective_layers(c_.n_recurrent_loops) << " effective), hidden " << c_.hidden
      << ", vocab " << c_.vocab << "\n"
      << "  Mixers: " << c_.n_gdp << " GDP (M=" << c_.linear_num_householder << ", "
      << c_.linear_num_key_heads << "K/" << c_.linear_num_value_heads << "V, kd="
      << c_.linear_key_head_dim << ", vd=" << c_.linear_value_head_dim << ") + "
      << c_.n_mlp << " ReLU^2 MLP (inter=" << c_.intermediate_size << ") + "
      << c_.n_attn << " NoPE GQA (" << c_.num_attention_heads << "Q/" << c_.num_key_value_heads
      << "KV x " << c_.head_dim << ")\n"
      << "  Loop conditioning: cond_dim=" << c_.loop_conditioning_hidden_size
      << ", rank=" << c_.loop_adapter_rank << ", max_loops=" << c_.loop_conditioning_max_loops
      << ", input_mixing=" << (c_.loop_input_mixing ? "true" : "false") << "\n";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override { return classify_name(name); }

  std::vector<std::string> validate(const model::Checkpoint &ck, std::vector<std::string> *) const override {
    std::vector<std::string> errs;
    auto req = [&](const std::string &name) {
      if (!has_weight(ck, name)) errs.push_back("missing tensor: " + name);
    };
    req("model.embed_tokens.weight");
    req("model.norm_f.weight");
    req("lm_head.weight");
    req("model.loop_conditioner.mlp.0.weight");
    req("model.loop_conditioner.mlp.0.bias");
    req("model.loop_conditioner.mlp.2.weight");
    req("model.loop_conditioner.mlp.2.bias");
    req("model.loop_seam.entry_norm.weight");
    req("model.loop_seam.entry_gamma.weight");
    req("model.loop_seam.entry_gamma.bias");
    req("model.loop_seam.entry_beta.weight");
    req("model.loop_seam.entry_beta.bias");
    req("model.loop_seam.exit_gate.weight");
    req("model.loop_seam.exit_gate.bias");
    if (c_.loop_input_mixing) {
      req("model.loop_seam.input_mix.weight");
      req("model.loop_seam.input_mix.bias");
    }
    req("model.state_update.proj.weight");
    req("model.state_update.proj.bias");
    req("model.state_update.base_alpha_raw");
    for (int i = 0; i < c_.layers; ++i) {
      const std::string p = "model.layers." + std::to_string(i);
      req(p + ".norm.weight");
      if (c_.is_conditioned(i)) {
        req(p + ".loop_conditioning.gamma_head.weight");
        req(p + ".loop_conditioning.gamma_head.bias");
        req(p + ".loop_conditioning.beta_head.weight");
        req(p + ".loop_conditioning.beta_head.bias");
        req(p + ".loop_conditioning.gate_head.weight");
        req(p + ".loop_conditioning.gate_head.bias");
        if (c_.loop_adapter_rank > 0) {
          req(p + ".loop_conditioning.down_proj.weight");
          req(p + ".loop_conditioning.up_proj.weight");
          req(p + ".loop_conditioning.adapter_gate.weight");
          req(p + ".loop_conditioning.adapter_gate.bias");
        }
      }
      if (c_.layer_kinds[i] == LayerKind::mlp) {
        req(p + ".mixer.up_proj.weight");
        req(p + ".mixer.down_proj.weight");
      } else if (c_.layer_kinds[i] == LayerKind::full_attention) {
        req(p + ".mixer.q_proj.weight");
        req(p + ".mixer.k_proj.weight");
        req(p + ".mixer.v_proj.weight");
        req(p + ".mixer.o_proj.weight");
      } else {
        req(p + ".mixer.q_proj.weight");
        req(p + ".mixer.k_proj.weight");
        req(p + ".mixer.v_proj.weight");
        req(p + ".mixer.z_proj.weight");
        req(p + ".mixer.a_proj.weight");
        req(p + ".mixer.b_proj.weight");
        req(p + ".mixer.out_proj.weight");
        req(p + ".mixer.conv1d.weight");
        req(p + ".mixer.A_log");
        req(p + ".mixer.dt_bias");
        req(p + ".mixer.norm.weight");
      }
    }
    return errs;
  }

  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override {
    return {};
  }

  model::Budget budget(const model::Checkpoint &, const model::DeployParams &p) const override {
    model::Budget b;
    // Per-loop KV slots at default n_recurrent_loops (15 layers at K=4);
    // last_loop reduces this to n_attn (6 layers = 2.5x smaller KV).
    const int kv_layers = c_.total_attn_kv_slots(c_.n_recurrent_loops, KvMode::per_loop);
    const int64_t bytes_per_head = (p.kv_bytes == 1)
                                       ? (c_.head_dim / 2 + 2)   // int4 g64/g32 approx
                                       : (p.kv_bytes == 2 ? c_.head_dim * 2 : c_.head_dim + 2);
    b.kv_bytes_per_token = static_cast<int64_t>(kv_layers) * 2 * c_.num_key_value_heads * bytes_per_head;
    b.expert_bytes = 0;
    b.experts_per_card = 0;
    b.unique_experts = 0;
    b.expert_step_bytes = 0;
    return b;
  }

 private:
  Config c_;
};

}  // namespace

model::ArchEntry entry() {
  return model::ArchEntry{
      "dory2",
      "B-Line Dory 2.0 (Looped Householder-3 GDP + ReLU^2 MLP + NoPE GQA)",
      "NVIDIA-Nemotron-Labs-Dory2.0-4B",
      "dory2",
      [](const ModelConfig &c) { return Config::matches(c); },
      [](const ModelConfig &c) -> std::unique_ptr<model::Arch> {
        return std::make_unique<Dory2Arch>(Config::parse(c));
      },
  };
}

}  // namespace xenithium::arch::dory2
