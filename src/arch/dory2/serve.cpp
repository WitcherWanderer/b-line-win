#include "xenithium/arch/dory2/serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>

#include "engram_graft/graft_adapter.hpp"
#include "engram_graft/graft_plan.hpp"
#include "xenithium/arch/dory2/config.hpp"
#include "xenithium/arch/dory2/model.hpp"
#include "xenithium/engram_graft/graft_layer.hpp"
#include "xenithium/serve/backend.hpp"

namespace xenithium::arch::dory2 {
namespace {

int resolve_loops(const serve::Options &o) {
  if (o.dory_loops > 0) return o.dory_loops;
  if (const char *e = std::getenv("XEN_DORY_LOOPS")) {
    const int v = std::atoi(e);
    if (v >= 1 && v <= 4) return v;
  }
  return 4;
}

KvMode resolve_kv_mode(const serve::Options &o) {
  std::string m = o.dory_kv_mode;
  if (m.empty()) {
    if (const char *e = std::getenv("XEN_DORY_KV_MODE")) m = e;
  }
  if (m == "per_loop") return KvMode::per_loop;
  return KvMode::last_loop;  // Just Works default: 2.5x smaller KV!
}

bool resolve_loop_draft(const serve::Options &o) {
  if (o.dory_loop_draft >= 0) return o.dory_loop_draft != 0;
  if (const char *e = std::getenv("XEN_DORY_LOOP_DRAFT")) return std::atoi(e) != 0;
  return false;
}

void check_options(const serve::Options &o) {
  if (o.tp != 1) throw serve::OptionError("dory2 currently supports --tp 1 (4.1B dense fits on 1x B70/B60/B50/B580/B390)");
  if (o.kv != "int4" && o.kv != "int8") throw serve::OptionError("dory2 supports --kv int4 or --kv int8");
  if (o.slots < 1 || o.slots > 32) throw serve::OptionError("dory2 supports --slots 1..32");
  if (o.context < 2 || o.context > 262144) throw serve::OptionError("dory2 context must be 2..262144");
  const int loops = resolve_loops(o);
  if (loops < 1 || loops > 4) throw serve::OptionError("--dory-loops must be in 1..4");
  if (!o.dory_kv_mode.empty() && o.dory_kv_mode != "last_loop" && o.dory_kv_mode != "per_loop") {
    throw serve::OptionError("--dory-kv-mode must be last_loop or per_loop");
  }
}

ModelOptions make_opts(const serve::Options &o) {
  ModelOptions mo;
  mo.model_dir = o.model_dir;
  mo.card = o.card;
  mo.max_ctx = o.context;
  mo.slots = o.slots;
  mo.batch = 512;
  mo.kv_bytes = (o.kv == "int4") ? 1 : 0;
  mo.num_loops = resolve_loops(o);
  mo.kv_mode = resolve_kv_mode(o);
  mo.loop_draft = resolve_loop_draft(o);
  mo.draft_depth = o.drafter_depth > 0 ? o.drafter_depth : 4;
  mo.graphs = (o.graphs != 0);
  return mo;
}

class Backend final : public serve::Backend {
 public:
  explicit Backend(const serve::Options &o) : model_(make_opts(o)) {
    if (!o.engram_graft.empty()) {
      const auto ad = engram_graft::GraftAdapter::load(o.engram_graft);
      if (ad.meta.insertion_layer != 1 && ad.meta.insertion_layer != 38) {
        throw serve::OptionError("dory2 --engram-graft requires insertion_layer 1 (Prelude L1) or 38 (Post-Loop Coda L38), got " +
                                 std::to_string(ad.meta.insertion_layer));
      }
      const auto l1_json = engram_graft::resolve_layer1_engram_json(o.engram_tables, o.engram_graft);
      const auto l1_plan = engram_graft::load_layer1_plan(l1_json);
      auto store = std::make_shared<engram_graft::GraftRowStore>(l1_plan, engram_graft::default_graft_cache_config());
      auto hasher = std::make_shared<engram_graft::Layer1Hasher>(l1_plan);
      auto donor_tok = engram_graft::load_donor_tokenizer(engram_graft::resolve_donor_tokenizer_dir(o.engram_tables));
      std::vector<sycl::queue *> qs = {model_.queue()};
      graft_ = std::make_unique<engram_graft::GraftLayer>(
          qs, ad, std::move(store), std::move(hasher),
          /*max_rows=*/64, /*hc_streams=*/1,
          static_cast<float>(o.engram_graft_alpha), /*tau_override=*/-1.0f,
          engram_graft::StreamLayout::Planar, std::move(donor_tok));
      graft_->init_slots(model_.slots(), /*snap_capacity=*/0);
      model_.set_engram_graft(graft_.get(), ad.meta.insertion_layer);
      std::fprintf(stderr, "server: dory2 Layer-%d DeepSeek Engram graft loaded (%s, alpha=%.3f, tau=%.4f)\n",
                   ad.meta.insertion_layer, o.engram_graft.c_str(), o.engram_graft_alpha, ad.meta.tau);
    }
  }

  core::StepModel &step_model() override { return model_; }
  int64_t vocab() const override { return model_.vocab(); }
  double prefill_part_ms() const override { return 40.0; }
  void start(core::BatchEngine &, const text::Tokenizer &, bool) override {}
  std::vector<server::Device> devices() const override { return model_.devices(); }
  std::string drafter() const override { return model_.drafter_name(); }

 private:
  Model model_;
  std::unique_ptr<engram_graft::GraftLayer> graft_;
};

}  // namespace

serve::BackendEntry serve_entry() {
  return serve::BackendEntry{
      "dory2",
      {"dory2"},
      [](const serve::Options &opt, const model::ModelConfig &, std::string_view) -> std::unique_ptr<serve::Backend> {
        check_options(opt);
        return std::make_unique<Backend>(opt);
      },
      nullptr,
      {},
  };
}

}  // namespace xenithium::arch::dory2
