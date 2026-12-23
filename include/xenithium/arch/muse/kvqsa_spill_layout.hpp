#pragma once

#include <cstddef>
#include <cstdint>

namespace xenithium::arch::muse {

// Pure-C++ KVQSA Tier-1/Tier-2 spill layout constants shared by MuseKvQsa, EngineModel, and host unit tests.
// - k_blk: pooled FP16 block keys (4 KiB per 64-token page per global layer).
// - k_raw_ring: FP32 64-token seam ring (32 KiB per global layer, fixed per slot; preserves partial 4-token blocks).
inline constexpr int kQsaBlockSize = 4;
inline constexpr int kQsaDim = 128;
inline constexpr int kQsaRawRing = 64;
inline constexpr size_t kQsaKeyBytesPerPage = (64 / kQsaBlockSize) * static_cast<size_t>(kQsaDim) * sizeof(uint16_t);
inline constexpr size_t kQsaRawRingBytesPerLayer = static_cast<size_t>(kQsaRawRing) * static_cast<size_t>(kQsaDim) * sizeof(float);
inline constexpr uint64_t kQsaSpillFormatVersion = 2ULL;  // v2: includes k_blk per global page + k_raw_ring per global layer

struct MuseQsaSpillBytes {
  size_t raw_ring_bytes = 0;  // added to per-slot local ring snapshot (fixed per slot)
  size_t blk_bytes_per_page = 0;  // added to per-page global KV shard bytes
};

inline MuseQsaSpillBytes muse_qsa_spill_bytes(bool qsa_enabled, int n_global_layers) {
  if (!qsa_enabled || n_global_layers <= 0) return {};
  return {
      static_cast<size_t>(n_global_layers) * kQsaRawRingBytesPerLayer,
      static_cast<size_t>(n_global_layers) * kQsaKeyBytesPerPage,
  };
}

// Mix KVQSA spill format details into the FNV-1a spill tag ONLY when qsa_enabled is true so non-QSA spill stores
// stay 100% backward-compatible while pre-fix (v1) QSA spill records without k_blk/k_raw_ring are safely rejected.
template <typename MixU64>
inline void mix_muse_qsa_spill_tag(bool qsa_enabled, MixU64 &&mix_u64) {
  if (!qsa_enabled) return;
  mix_u64(kQsaSpillFormatVersion);
  mix_u64(static_cast<uint64_t>(kQsaKeyBytesPerPage));
  mix_u64(static_cast<uint64_t>(kQsaRawRingBytesPerLayer));
}

}  // namespace xenithium::arch::muse
