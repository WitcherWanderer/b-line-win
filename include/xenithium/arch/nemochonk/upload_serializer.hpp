#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace xenithium::arch::nemochonk {

// Per-card load-time serializer (Issue #108):
// Keeps CPU dequant/packing fully parallel across host load threads while guaranteeing that for any single card:
//   1. Device memory allocations (zeMemAllocDevice / VM_BIND) never execute concurrently with copy-engine (bcs) DMA.
//   2. Host-to-device weight uploads stage through a single reusable per-card pinned host buffer under the card lock,
//      eliminating concurrent pageable userptr imports/evictions on the copy engine.
class CardUploadSerializer {
 public:
  static constexpr size_t kDefaultStageBytes = 16ULL << 20;  // 16 MiB reusable pinned stage per card (freed after load)

  std::mutex &mutex() { return mu_; }

  template <typename Fn>
  decltype(auto) run_locked(Fn &&fn) {
    std::lock_guard<std::mutex> lk(mu_);
    return fn();
  }

  // Stage `nbytes` from `host_src` into `dev_dst` in `<= actual_stage_bytes` chunks under `mu_`.
  // `ensure_stage(want_bytes, out_stage_bytes)` runs INSIDE `mu_`, returns a pinned host staging buffer
  // (or nullptr to fall back to direct `copy_chunk`), and writes its actual capacity to `out_stage_bytes`.
  template <typename EnsureStageFn, typename CopyChunkFn>
  void upload_staged(void *dev_dst, const void *host_src, size_t nbytes, size_t want_stage_bytes,
                     EnsureStageFn &&ensure_stage, CopyChunkFn &&copy_chunk) {
    if (nbytes == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    upload_staged_locked(dev_dst, host_src, nbytes, want_stage_bytes, ensure_stage, copy_chunk);
  }

  template <typename EnsureStageFn, typename CopyChunkFn>
  void upload_staged_locked(void *dev_dst, const void *host_src, size_t nbytes, size_t want_stage_bytes,
                            EnsureStageFn &&ensure_stage, CopyChunkFn &&copy_chunk) {
    if (nbytes == 0) return;
    size_t actual_bytes = 0;
    uint8_t *stage = want_stage_bytes > 0 ? ensure_stage(want_stage_bytes, actual_bytes) : nullptr;
    if (!stage || actual_bytes == 0) {
      copy_chunk(dev_dst, host_src, nbytes);
      return;
    }
    auto *dst_b = static_cast<uint8_t *>(dev_dst);
    const auto *src_b = static_cast<const uint8_t *>(host_src);
    size_t off = 0;
    while (off < nbytes) {
      const size_t chunk = std::min(actual_bytes, nbytes - off);
      std::memcpy(stage, src_b + off, chunk);
      copy_chunk(dst_b + off, stage, chunk);
      off += chunk;
    }
  }

 private:
  std::mutex mu_;
};

// Deterministic 64-byte sentinel pattern for post-load copy-engine H2D->D2H health verification (Issue #108).
inline constexpr size_t kLoadHealthProbeBytes = 64;

inline void fill_upload_health_pattern(uint8_t *buf, size_t n, int card_idx) {
  for (size_t i = 0; i < n; ++i) {
    buf[i] = static_cast<uint8_t>(((i * 37u) ^ (static_cast<unsigned>(card_idx) * 17u) ^ 0xA5u) & 0xFFu);
  }
}

inline bool verify_upload_health_pattern(const uint8_t *actual, size_t n, int card_idx) {
  for (size_t i = 0; i < n; ++i) {
    const uint8_t expect = static_cast<uint8_t>(((i * 37u) ^ (static_cast<unsigned>(card_idx) * 17u) ^ 0xA5u) & 0xFFu);
    if (actual[i] != expect) return false;
  }
  return true;
}

}  // namespace xenithium::arch::nemochonk
