#include "xenithium/arch/nemotron_h/arch.hpp"

#include <sstream>
#include <string>

#include "xenithium/arch/nemotron_h/config.hpp"

namespace xenithium::arch::nemotron_h {

namespace {

using model::Component;
using model::ModelConfig;

model::TensorRole classify_name(std::string_view name) {
  model::TensorRole r;
  if (name.find("embeddings.weight") != std::string_view::npos) {
    r.comp = Component::embedding;
    return r;
  }
  if (name.find("lm_head.weight") != std::string_view::npos) {
    r.comp = Component::lm_head;
    return r;
  }
  if (name.find(".experts.") != std::string_view::npos) {
    r.comp = Component::routed_experts;
    return r;
  }
  if (name.find(".gate.") != std::string_view::npos) {
    r.comp = Component::router;
    return r;
  }
  if (name.find("q_proj") != std::string_view::npos || name.find("k_proj") != std::string_view::npos ||
      name.find("v_proj") != std::string_view::npos || name.find("o_proj") != std::string_view::npos) {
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

class NemotronHArch final : public model::Arch {
 public:
  explicit NemotronHArch(Config c) : c_(std::move(c)) {}

  std::string_view id() const override { return "nemotron_h"; }

  std::string describe() const override {
    std::ostringstream o;
    o << "nemotron_h (B-Line Cascade 3 / NemotronHForCausalLM): " << c_.layers << " layers ("
      << c_.n_mamba << " Mamba-2 + " << c_.n_moe << " Sparse MoE + " << c_.n_attn << " NoPE GQA), hidden "
      << c_.hidden << ", vocab " << c_.vocab << "\n"
      << "  Mamba-2: " << c_.mamba_heads << "H x " << c_.mamba_head_dim << "D, state=" << c_.ssm_state_size
      << ", groups=" << c_.n_groups << ", conv=" << c_.conv_kernel << "\n"
      << "  MoE: " << c_.n_experts << " routed top-" << c_.topk << " inter=" << c_.moe_inter
      << " (ReLU^2, 2-mat) + shared inter=" << c_.shared_inter << "\n"
      << "  Attention: " << c_.attn_heads << "Q/" << c_.kv_heads << "KV x " << c_.head_dim << " NoPE\n";
    return o.str();
  }

  model::TensorRole classify(std::string_view name) const override { return classify_name(name); }
  std::vector<std::string> validate(const model::Checkpoint &, std::vector<std::string> *) const override { return {}; }
  std::vector<model::DenseSpec> dense_plan(const model::Checkpoint &, const model::DeployParams &) const override { return {}; }

  model::Budget budget(const model::Checkpoint &, const model::DeployParams &p) const override {
    model::Budget b;
    b.kv_bytes_per_token = (p.kv_bytes == 1)
                               ? (c_.n_attn * 2 * c_.kv_heads * (c_.head_dim / 2 + 2))
                               : (c_.n_attn * 2 * c_.kv_heads * (c_.head_dim + 2));
    b.expert_bytes = static_cast<int64_t>(c_.moe_inter) * (c_.hidden / 2 + c_.hidden / 16) +
                     static_cast<int64_t>(c_.hidden) * (c_.moe_inter / 2 + c_.moe_inter / 16);
    b.experts_per_card = c_.n_moe * c_.n_experts;
    b.unique_experts = c_.topk;
    b.expert_step_bytes = static_cast<int64_t>(c_.n_moe) * c_.topk * b.expert_bytes;
    return b;
  }

 private:
  Config c_;
};

}  // namespace

model::ArchEntry entry() {
  return model::ArchEntry{
      "nemotron_h",
      "B-Line Cascade 3 (NemotronH Mamba-2 + ReLU2 MoE + NoPE GQA)",
      "Nemotron-Labs-Cascade-3-30B-A3B",
      "nemotron_h",
      [](const ModelConfig &c) { return Config::matches(c); },
      [](const ModelConfig &c) -> std::unique_ptr<model::Arch> { return std::make_unique<NemotronHArch>(Config::parse(c)); },
  };
}

}  // namespace xenithium::arch::nemotron_h
