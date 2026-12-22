// Xenithium · qwen38: per-card choices for an integrated GPU (card_integrated), and the 1-8-row load hint of the decode step's dense matrices.
#pragma once

#include <cstddef>

#include <level_zero/ze_api.h>

#include "xenithium/kernels/gemm/dense.hpp"

namespace xenithium::arch::qwen38 {

// ZE_DEVICE_PROPERTY_FLAG_INTEGRATED (l0::DeviceInfo::integrated) of one card
inline bool card_integrated(ze_device_handle_t device) {
  ze_device_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  return zeDeviceGetProperties(device, &props) == ZE_RESULT_SUCCESS && (props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED) != 0;
}

// kernels::streamed() by the card. A discrete card: past L2 (kernels::DenseL2). An integrated GPU (Panther Lake Arc
// B390: LPDDR5 shared with the CPU, no VRAM): past L2 only up to kStreamIgpuMaxBytes. There the past-L2 loads read the
// larger matrices at 60-85 % of the read ceiling at their auto k split, through L2 at 96-99 % (xenithium-probe dense-ks,
// 1 row, int8: 12,288 x 2,048 373 vs 224 us, 9,216 x 2,048 217 vs 169 us, 2,048 x 4,096 90 vs 77 us), while the small
// ones (2 MiB and less: the HC mixers, the router, k_proj, the shared expert) read as fast or faster past it. The hint
// changes no value (kernels::DenseL2).
inline constexpr size_t kStreamIgpuMaxBytes = size_t{4} << 20;
[[nodiscard]] inline kernels::DenseWeights streamed_for(const kernels::DenseWeights &w, bool integrated) {
  return integrated && w.bytes() > kStreamIgpuMaxBytes ? w : kernels::streamed(w);
}

}  // namespace xenithium::arch::qwen38
