#pragma once
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/serve/backend.hpp"
#include <filesystem>
#include <string>

namespace xenithium::arch::nemochonk {

// Resolve the MTP directory for NemoChonk.
// Whenever --drafter 0 is requested, MTP is completely disabled regardless of --mtp or <model_dir>/mtp.
inline std::string resolve_mtp_dir(const serve::Options &o, bool allow_dflash = false) {
  if (o.drafter == 0)
    return {};
  if (allow_dflash && !o.drafter_model.empty())
    return {};
  if (!o.mtp.empty())
    return o.mtp;
  const auto cand = std::filesystem::path(o.model_dir) / "mtp";
  if (std::filesystem::exists(cand / "mtp-dense.safetensors") &&
      std::filesystem::exists(cand / "mtp-experts-mxfp4.safetensors"))
    return cand.string();
  return {};
}

// Validate NemoChonk serve options (pure-host, zero GPU dependencies).
inline void validate_serve_options(const serve::Options &o, bool allow_dflash = false) {
  if ((o.tp != 1 && o.tp != 2 && o.tp != 4) || o.card != 0)
    throw serve::OptionError("NemoChonk requires --tp 1, --tp 2, or --tp 4 with --card 0");
  if (o.kv != "fp16" && o.kv != "int8-v4" && o.kv != "int4")
    throw serve::OptionError("NemoChonk supports --kv fp16, int8-v4 or int4");
  if (o.slots < 1 || o.slots > kMaxSlots || !context_supported(o.context, 128))
    throw serve::OptionError("NemoChonk needs --slots 1..8 and --context 128..1048576");
  if (o.drafter != 0 && o.drafter != 1)
    throw serve::OptionError("NemoChonk supports --drafter 0|1");
  const bool has_dflash = allow_dflash && o.drafter != 0 && !o.drafter_model.empty();
  if (o.drafter != 0 && !has_dflash) {
    if (!resolve_mtp_dir(o, allow_dflash).empty() && (o.mtp_depth < 1 || o.mtp_depth > 3 || o.lookup))
      throw serve::OptionError("NemoChonk MTP needs --mtp-depth 1..3 --lookup 0");
  }
  if (!allow_dflash) {
    if (!o.drafter_model.empty() || o.prefill_graphs ||
        (o.prefill_chunk && o.prefill_chunk != 128 && o.prefill_chunk != 1024 && o.prefill_chunk != 4096))
      throw serve::OptionError("NemoChonk supports --drafter 0|1 --prefill-chunk 128, 1024 or 4096, plus optional --vision / "
                               "--vision-cpu, --kv-spill-dir, --copy-lookup. No external drafter.");
  } else {
    if (o.prefill_graphs ||
        (o.prefill_chunk && o.prefill_chunk != 128 && o.prefill_chunk != 1024 && o.prefill_chunk != 4096))
      throw serve::OptionError("NemoChonk supports --drafter 0|1 [--drafter-model DIR] --prefill-chunk 128, 1024 or 4096, "
                               "plus optional --vision / --vision-cpu, --kv-spill-dir, --copy-lookup.");
  }
  if (o.kv_pool_tokens > 0 && o.kv_pool_tokens != o.context * o.slots)
    throw serve::OptionError("NemoChonk has fixed per-slot KV caches of --context * --slots tokens");
}

// Resolve DBlaze-2 draft depth from --drafter-depth / --drafter-tree-wide, clamped to [1, kGpuSampleMaxRows - 1]
// so 1 + depth <= 16 fits both the 16-row on-device GDP verify tape and 16-row GPU sampler with zero CPU fallback.
inline int resolve_dflash_depth(const serve::Options &o) {
  constexpr int kMaxDraftDepth = kGpuSampleMaxRows - 1; // 15 drafts -> 16 verify rows
  if (o.drafter_depth > 0)
    return std::min(o.drafter_depth, kMaxDraftDepth);
  if (o.drafter_tree_wide > 0)
    return std::min(o.drafter_tree_wide, kMaxDraftDepth);
  return kMaxDraftDepth;
}

// Resolve DBlaze-2 / DFlash-2 drafter dense_bytes from --drafter-int4 (matching Muse & Qwen35):
// 4 = on-load INT4 g128 RTN for q/o/gate|up/down; 1 = INT8 per-row.
inline int resolve_dflash_dense_bytes(const serve::Options &o) {
  return o.drafter_int4 != 0 ? 4 : 1;
}

} // namespace xenithium::arch::nemochonk
