#include "xenithium/arch/inkling2/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "xenithium/arch/inkling2/config.hpp"
#include "xenithium/arch/inkling2/model.hpp"
#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::inkling2 {
namespace {

void check_options(const serve::Options &o) {
  if (o.tp != 1) throw serve::OptionError("inkling2 currently runs single-card (--tp 1)");
  if (o.kv != "int8" && o.kv != "int4" && o.kv != "bf16")
    throw serve::OptionError("inkling2 supports --kv int8 or --kv int4 (WHT64)");
  if (o.slots < 1 || o.slots > 8) throw serve::OptionError("inkling2 supports --slots 1..8");
  if (o.context < 2 || o.context > 1048576) throw serve::OptionError("inkling2 context must be 2..1048576");
  // Issue #76 fail-fast pre-load drafter validation before opening GPU!
  if (o.drafter != 0 && !o.drafter_model.empty()) {
    if (!std::filesystem::exists(o.drafter_model))
      throw serve::OptionError("inkling2 --drafter-model does not exist: " + o.drafter_model);
    if (std::filesystem::is_directory(o.drafter_model) &&
        !std::filesystem::exists(o.drafter_model + "/dflare.safetensors") &&
        !std::filesystem::exists(o.drafter_model + "/mtp.safetensors"))
      throw serve::OptionError("inkling2 --drafter-model directory missing dflare.safetensors/mtp.safetensors: " + o.drafter_model);
  }
}

ModelOptions make_opts(const serve::Options &o) {
  ModelOptions mo;
  mo.model_dir = o.model_dir;
  if (!o.drafter_model.empty()) {
    if (std::filesystem::is_directory(o.drafter_model)) {
      const std::string p1 = o.drafter_model + "/dflare.safetensors";
      mo.drafter_file = std::filesystem::exists(p1) ? p1 : (o.drafter_model + "/mtp.safetensors");
    } else {
      mo.drafter_file = o.drafter_model;
    }
  }
  mo.context = static_cast<int>(o.context);
  mo.slots = o.slots;
  mo.prefill_chunk = o.prefill_chunk > 0 ? std::min(o.prefill_chunk, 1024) : 0;
  mo.kv_mode = (o.kv == "int4") ? 1 : 0;
  mo.drafter = o.drafter;
  const int req_d = (o.drafter_depth > 0) ? o.drafter_depth : ((o.drafter_wide_explicit && o.drafter_wide > 0) ? o.drafter_wide : 5);
  mo.drafter_depth = std::clamp(req_d, 1, 7);
  mo.drafter_int4 = (o.drafter_int4 != 0);
  mo.copy_lookup = (o.copy_lookup != 0);
  mo.graphs = (o.graphs != 0);
  mo.card = o.card;
  mo.reserve_gib = std::max(0.5, o.reserve_gib);
  return mo;
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) : model_(make_opts(o)) {}
  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 40.0; }
  void start(core::BatchEngine &, const text::Tokenizer &, bool warmup) override {
    if (!warmup) return;
    const int32_t tok[2] = {1, 2};
    model_.begin(0);
    model_.prefill(0, tok, 1, tok[1]);
    (void)model_.prefill_pick();
    model_.begin(0);
  }
  std::vector<server::Device> devices() const override { return model_.devices(); }
  std::string drafter() const override { return model_.drafter_name(); }

 private:
  Model model_;
};

std::unique_ptr<serve::Backend> open_fn(const serve::Options &o, const model::ModelConfig &, std::string_view) {
  check_options(o);
  return std::make_unique<Backend>(o);
}

}  // namespace

serve::BackendEntry serve_entry() {
  return serve::BackendEntry{"inkling2", {"inkling2"}, open_fn, nullptr, {}};
}

}  // namespace xenithium::arch::inkling2
