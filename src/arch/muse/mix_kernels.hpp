// Xenithium · muse arch: mixed-precision Intel B70 SYCL kernels (Q8_0, Q4_K, Q5_K, Q6_K).
// Supports kind="mix" packs built by tools/bline-quant/ (e.g. muse-mix-a18, muse-mix-b22, muse-mix-w4imx):
//   - Q8_0: tile-contiguous 272 B / 256-elem layout (matching ds41/head_q8_layout.hpp)
//   - Q4_K: ggml 144 B / 256-elem super-blocks
//   - Q5_K: ggml 176 B / 256-elem super-blocks
//   - Q6_K: ggml 210 B / 256-elem super-blocks
// Decode (rows <= 16): sub-group-16 GEMV directly on compressed weights.
// Prefill (rows > 16): tiled GPU dequant to BF16 scratch -> oneDNN BF16 XMX GEMM.
#pragma once

#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::arch::muse::mix {

using bf16 = sycl::ext::oneapi::bfloat16;

enum class MixFmt : uint8_t { none = 0, q8_0 = 1, q4_k = 2, q5_k = 3, q6_k = 4 };

struct MixMat {
  MixFmt fmt = MixFmt::none;
  const uint8_t *w = nullptr;  // device pointer (16 B aligned)
  int n = 0;                   // output rows
  int k = 0;                   // input cols (multiple of 256)
  size_t row_bytes = 0;        // bytes per row on device
  bool valid() const { return fmt != MixFmt::none && w != nullptr; }
};

constexpr int kQ8RecBytes = 272;
constexpr int kQ4KBlockBytes = 144;
constexpr int kQ5KBlockBytes = 176;
constexpr int kQ6KBlockBytes = 210;

// Identify MixFmt from a .qblocks tensor's (k, row_bytes). Throws on unknown layout or k % 256 != 0.
MixFmt fmt_from_row_bytes(int k, size_t row_bytes);
const char *fmt_name(MixFmt fmt);

// Host-side repack from ggml Q8_0 [n][k/32 * 34] to tile-contiguous [n][k/256 * 272] (same byte count).
void q8_repack_host(const uint8_t *src, int n, int k, uint8_t *dst);

// Embedding lookup + weight-less RMSNorm (and raw lookup for DFlash-2) from a repacked Q8_0 MixMat.
sycl::event embed_norm_q8(sycl::queue &q, const MixMat &embed, const int32_t *ids, int rows, float eps, bf16 *res);
sycl::event embed_rows_q8(sycl::queue &q, const MixMat &embed, const int32_t *ids, int rows, bf16 *out);

// Direct compressed-weight GEMV: out[r * ldc + j] = sum_k a[r * k + k_i] * deq(w[j, k_i]).
sycl::event mix_gemv(sycl::queue &q, const MixMat &w, const bf16 *a, float *out, int rows, int ldc);

// Dequantize rows [n0, n0 + nt) of w into row-major BF16 dst[nt][w.k].
sycl::event mix_dequant_tile(sycl::queue &q, const MixMat &w, int n0, int nt, bf16 *dst);

// Unified dispatch: rows <= 16 (or null scratch) -> mix_gemv; rows > 16 -> tiled dequant + oneDNN BF16 XMX GEMM.
sycl::event mix_gemm(sycl::queue &q, const MixMat &w, const bf16 *a, float *out, int rows, int ldc,
                     bf16 *pf_scratch, int pf_tile_n);

}  // namespace xenithium::arch::muse::mix
