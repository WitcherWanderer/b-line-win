#pragma once
// Xenithium · fused Muse sublayer epilogue (ESIMD): optional TP2 mailbox sum + centered post-RMSNorm
// + residual add + next-sublayer RMSNorm + optional QAT g256 int8 prequant in a single work-group-per-row launch.
#include <cstdint>

#include <sycl/sycl.hpp>

#include "xenithium/kernels/comm/wire.hpp"

namespace xenithium::kernels {

// Fuses up to three Muse sublayer-boundary kernels into one ESIMD launch (ng = n / 256 items per row work-group,
// each item owning one exact 256-column QAT group):
//   1. When wire != nullptr: TP2 mailbox all-reduce of fp32 partials `part` (bf16 or fp32 wire, parity & 1)
//   2. Centered post-RMSNorm (1 + post_gain, post_eps) + bf16 residual add into `res` (in-place)
//   3. Next-sublayer RMSNorm (pre_gain, centered if pre_centered else plain, pre_eps), optionally writing `xn_out`
//   4. When qat_aq != nullptr: per-group (256-col) QAT int8 prequant (`qat_aq`, `qat_sa`, `qat_rs`, `ng_pad`) with
//      zero extra work-group barrier because each work-item holds its full 256-column group in registers.
// Requires: rows >= 1, n >= 256, n % 256 == 0, n / 256 <= 64.
// When wire != nullptr: requires !wire->quad.on(), !wire->split, rows <= wire->rows_max, n <= wire->n_max,
//   wire->inbox != nullptr, wire->peer_inbox != nullptr, wire->error != nullptr.
// When qat_aq != nullptr: requires qat_sa != nullptr, qat_rs != nullptr, ng_pad >= n / 256.
// At least one of xn_out or qat_aq must be non-null.
sycl::event muse_pair_post_norm_rmsnorm_qat(
    sycl::queue &q,
    const float *part,
    const PairRowsWire *wire,
    int parity,
    sycl::ext::oneapi::bfloat16 *res,
    const sycl::ext::oneapi::bfloat16 *post_gain,
    const sycl::ext::oneapi::bfloat16 *pre_gain,
    int n,
    float post_eps,
    float pre_eps,
    int rows,
    bool pre_centered,
    sycl::ext::oneapi::bfloat16 *xn_out,
    int8_t *qat_aq,
    float *qat_sa,
    sycl::ext::oneapi::bfloat16 *qat_rs,
    int ng_pad);

}  // namespace xenithium::kernels
