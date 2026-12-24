// SPDX-License-Identifier: Apache-2.0
// Smart tight-VRAM vision fallback helper (100% host-testable, zero GPU dependency).
#pragma once

#include <cstdio>

namespace xenithium::serve {

struct VisionHeadroomDecision {
  bool use_cpu = false;
  bool auto_fallback = false;
  double free_gib = -1.0;
  double need_gib = 0.0;
};

// Decide whether to run the vision encoder on CPU (0 GPU VRAM) vs GPU Card 0.
// Precedence:
//   1. vision_cpu_opt != 0 -> CPU (explicitly requested via --vision-cpu 1 / XEN_VISION_CPU=1)
//   2. vision_cpu_explicit && vision_cpu_opt == 0 -> GPU (explicitly forced via --vision-cpu 0)
//   3. Otherwise, if Card-0 free VRAM was queried (free_gib >= 0.0) and free_gib < need_gib ->
//      automatically fall back to CPU vision (auto_fallback = true).
//   4. Otherwise -> GPU.
inline VisionHeadroomDecision decide_vision_cpu_fallback(int vision_cpu_opt, bool vision_cpu_explicit,
                                                         double free_gib, double need_gib) {
  VisionHeadroomDecision d;
  d.free_gib = free_gib;
  d.need_gib = need_gib;
  if (vision_cpu_opt > 0) {
    d.use_cpu = true;
    return d;
  }
  if (vision_cpu_explicit) {
    d.use_cpu = false;
    return d;
  }
  if (free_gib >= 0.0 && free_gib < need_gib) {
    d.use_cpu = true;
    d.auto_fallback = true;
  }
  return d;
}

inline void log_vision_cpu_fallback(const VisionHeadroomDecision &d) {
  if (!d.auto_fallback) return;
  std::fprintf(stderr,
               "vision: tight Card-0 VRAM headroom (%.2f GiB free < %.2f GiB needed) -- "
               "switching automatically to CPU vision (0 VRAM); pass --vision-cpu 0 to force GPU.\n",
               d.free_gib, d.need_gib);
}

}  // namespace xenithium::serve
