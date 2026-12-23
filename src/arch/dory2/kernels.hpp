#pragma once
// Native Battlemage SYCL/ESIMD XMX GPU kernels for B-Line Dory 2.0 (4B):
//   - Hardware DPAS VNNI-2 Group-32 ESIMD XMX GEMV/GEMM for Q8_0 (g32), W4_G32 (signed [-7..7]+8, g32),
//     and BF16 across decode (rows=1), verify (rows=2..8), concurrency (rows=9..32), and prefill (rows=33..512+)
//   - 256B single-burst W4_G32 decode + fused vkqz+ba mixed-format projection + B70 32-Xe-core Split-K
//   - oneDNN 3.11 BF16 XMX prefill GEMM (rows>=64) via 256B-coalesced ESIMD VNNI dequant
//   - Chunk-8 Forward-Decay WY XMX DPAS Householder-3 GDP prefill (M=3, K=64, V=32, 0 overflow!)
//   - 256B-coalesced zero-barrier ESIMD Householder-3 GDP decode (S[8,64] per thread in 32 GRFs, 4 threads/head)
//   - Cooperative 2-thread SLM ESIMD XMX FlashAttention-2 Pure NoPE GQA prefill (BQ=8, BK=16, D=128)
//   - Batched single-kernel speculative GDP state snapshot/commit + coupled Gumbel-Max draft argmax
//   - Graph-capturable device-pointer variants for K=1 draft and K=1..4 verify
// All work-group sizes are strict powers of 2; all ESIMD kernel payloads are compact (<= 256 B).

#include <cstdint>
#include <vector>
#include <sycl/sycl.hpp>

#include "xenithium/arch/dory2/host_model.hpp"

namespace xenithium::arch::dory2 {

using bf16 = sycl::ext::oneapi::bfloat16;

enum class LinearEpilogue : uint8_t {
  None = 0,        // y[r, n] = OutT(v + bias)
  Relu2 = 1,       // y[r, n] = bf16(max(v, 0)^2)
  MulVec = 2,      // y[r, n] = bf16(v * aux[n])
  AddTo = 3,       // y[r, n] = bf16(float(y[r, n]) + float(bf16(v)))
  GatedResid = 4,  // y[r, n] = bf16(float(y[r, n]) + float(bf16(float(bf16(v)) * (aux ? float(aux[n]) : 1.0f))))
};

struct GpuMat {
  WeightFormat fmt = WeightFormat::bf16;
  int rows = 0;
  int cols = 0;
  const void *data = nullptr;  // bf16*, int8_t* (q8_0), or uint8_t* (w4_g32)
  const bf16 *scale = nullptr; // [rows * (cols / 32)] BF16 (row-major or VNNI-packed)
  bool stream_l2 = false;
  bool vnni = false;           // true => packed into hardware DPAS VNNI-2 group-32 tiles
};

struct GpuKvLayer {
  uint8_t *k_codes = nullptr;
  sycl::half *k_scales = nullptr;
  uint8_t *v_codes = nullptr;
  sycl::half *v_scales = nullptr;
};

struct GpuAttnScratch {
  float *part_o = nullptr;  // [max_rows, q_heads, max_splits, head_dim]
  float *part_m = nullptr;  // [max_rows, q_heads, max_splits]
  float *part_l = nullptr;  // [max_rows, q_heads, max_splits]
  int max_rows = 0;
  int max_splits = 64;
};

// Reusable lazy prefill scratch for Chunk-8 WY XMX DPAS GDP.
struct GpuPrefillScratch {
  // Chunk-8 WY GDP scratch (for up to max_chunks x HV)
  bf16 *wy_W = nullptr;           // [max_chunks * HV * 2 * 4 * 256]
  float *wy_U = nullptr;          // [max_chunks * HV * 32 * 32]
  bf16 *wy_Kdec = nullptr;        // [max_chunks * HV * 4 * 2 * 256]
  bf16 *wy_Qdec = nullptr;        // [max_chunks * HV * 4 * 256]
  bf16 *wy_Mintra = nullptr;      // [max_chunks * HV * 2 * 256]
  float *wy_gend = nullptr;       // [max_chunks * HV]
  int max_chunks = 0;
  int wy_hv = 0;
};

// Host-side load-time VNNI-2 group-32 packers live in host_model.hpp so host tests verify them too.

sycl::event k_dory2_embed_lookup(sycl::queue &q, const GpuMat &embed, const int32_t *tokens_dev,
                                 bf16 *out_bf16, int rows);

sycl::event k_dory2_linear_bf16(sycl::queue &q, const GpuMat &w, const float *bias_f32,
                                const bf16 *x_bf16, bf16 *y_bf16, int rows,
                                LinearEpilogue epilogue = LinearEpilogue::None,
                                const bf16 *aux_vec = nullptr,
                                const GpuPrefillScratch *pf_sc = nullptr);
sycl::event k_dory2_linear_f32(sycl::queue &q, const GpuMat &w, const float *bias_f32,
                               const bf16 *x_bf16, float *y_f32, int rows);

// Fused vkqz + ba projection for decode/verify (rows <= 8, supports mixed W4_G32 + Q8_0 in 1 launch!).
sycl::event k_dory2_gdp_vkqz_ba_fused(sycl::queue &q, const GpuMat &w_vkqz, const GpuMat &w_ba,
                                      const bf16 *x_bf16, bf16 *y_vkqz, bf16 *y_ba, int rows);

sycl::event k_dory2_rms_cond_norm(sycl::queue &q, const bf16 *x, const bf16 *norm_w,
                                  const bf16 *scale, const bf16 *shift,
                                  bf16 *out, int rows, int hidden, float eps);

sycl::event k_dory2_mul_vec_inplace(sycl::queue &q, bf16 *x, const bf16 *vec, int rows, int dim);
sycl::event k_dory2_add_inplace(sycl::queue &q, bf16 *dst, const bf16 *src, int64_t n);
sycl::event k_dory2_gated_resid(sycl::queue &q, bf16 *x, const bf16 *m, const bf16 *gate, int rows, int hidden);
sycl::event k_dory2_relu2_inplace(sycl::queue &q, bf16 *x, int64_t n);

// step==0 also initializes state = input_h (eliminating separate device-to-device memcpy).
sycl::event k_dory2_loop_entry(sycl::queue &q, bf16 *state, const bf16 *input_h,
                               const bf16 *entry_norm, const bf16 *entry_scale,
                               const bf16 *entry_shift, const bf16 *input_mix,
                               bf16 *loop_input, bf16 *x_out,
                               int rows, int hidden, int step, bool use_input_mix, float eps);

sycl::event k_dory2_state_exit(sycl::queue &q, bf16 *state, const bf16 *x,
                               const bf16 *su_logits, const bf16 *base_alpha_raw,
                               const bf16 *exit_gate, int rows, int hidden);

// Fused vkqzba buffer layout per row (vkqz stride = conv_dim + vdim = 14336; ba stride = 384):
//   vkqz: [0 .. conv_dim-1] = [v(9216), k(1536), q(512)], [conv_dim .. +vdim-1] = z(3072)
//   ba:   [0 .. M*HV-1] = b(288), [M*HV .. +HV-1] = a(96)
sycl::event k_dory2_conv1d_silu_prefill(sycl::queue &q, const bf16 *vkqzba_in, int row_stride,
                                        const bf16 *conv_w, bf16 *conv_state_slot,
                                        float *conv_out_f32, bf16 *spec_conv_log,
                                        int rows, int conv_dim, int conv_w_k);

// Graph-capturable single-slot prefill/verify variant reading slot id from device pointer d_slot[0]
// and optional log index from d_log_idx (if non-null and *d_log_idx >= 0, writes log at slot *d_log_idx + t;
// if d_log_idx == nullptr && spec_conv_log != nullptr, writes log[0..rows-1] for verify).
sycl::event k_dory2_conv1d_silu_single_dev(sycl::queue &q, const bf16 *vkqzba_in, int row_stride,
                                           const bf16 *conv_w, bf16 *conv_state_all,
                                           const int32_t *d_slot, float *conv_out_f32,
                                           bf16 *spec_conv_log, const int32_t *d_log_idx,
                                           int rows, int conv_dim, int conv_w_k);

sycl::event k_dory2_conv1d_silu_batch(sycl::queue &q, const bf16 *vkqzba_in, int row_stride,
                                      const bf16 *conv_w, bf16 *conv_state_all,
                                      const int32_t *slot_ids, float *conv_out_f32,
                                      int n_slots, int conv_dim, int conv_w_k);

sycl::event k_dory2_gdp_recurrence_prefill(sycl::queue &q, const float *conv_out_f32,
                                           const bf16 *vkqzba_in, int row_stride, int b_off, int a_off,
                                           const float *A_log, const float *dt_bias,
                                           float *ssm_state_slot, bf16 *out_bf16,
                                           float *spec_ssm_log,
                                           int rows, int M, int H, int HV, int K, int V,
                                           const GpuPrefillScratch *pf_sc = nullptr);

sycl::event k_dory2_gdp_recurrence_single_dev(sycl::queue &q, const float *conv_out_f32,
                                              const bf16 *vkqzba_in, int row_stride, int b_off, int a_off,
                                              const float *A_log, const float *dt_bias,
                                              float *ssm_state_all, const int32_t *d_slot,
                                              bf16 *out_bf16, float *spec_ssm_log, const int32_t *d_log_idx,
                                              int rows, int M, int H, int HV, int K, int V);

sycl::event k_dory2_gdp_recurrence_batch(sycl::queue &q, const float *conv_out_f32,
                                         const bf16 *vkqzba_in, int row_stride, int b_off, int a_off,
                                         const float *A_log, const float *dt_bias,
                                         float *ssm_state_all, const int32_t *slot_ids,
                                         bf16 *out_bf16,
                                         int n_slots, int M, int H, int HV, int K, int V);

sycl::event k_dory2_gated_group_rms_norm(sycl::queue &q, const bf16 *x,
                                         const bf16 *vkqzba_in, int z_stride, int z_off,
                                         const bf16 *norm_w, bf16 *out,
                                         int rows, int dim, int group_size, float eps);

// Fused qkv buffer layout per row (stride = q_dim + 2*kv_dim = 5120):
//   [0 .. q_dim-1] = q, [q_dim .. q_dim+kv_dim-1] = k, [q_dim+kv_dim ..] = v
sycl::event k_dory2_kv_write_prefill(sycl::queue &q, const bf16 *qkv_in, int q_dim,
                                     const GpuKvLayer &kv, int slot, int pos0, int rows,
                                     int max_ctx, int kv_heads, int head_dim, int kv_bytes);

sycl::event k_dory2_kv_write_single_dev(sycl::queue &q, const bf16 *qkv_in, int q_dim,
                                        const GpuKvLayer &kv, const int32_t *d_slot, const int32_t *d_pos0,
                                        int rows, int max_ctx, int kv_heads, int head_dim, int kv_bytes);

sycl::event k_dory2_kv_write_batch(sycl::queue &q, const bf16 *qkv_in, int q_dim,
                                   const GpuKvLayer &kv, const int32_t *slot_ids, const int32_t *slot_pos,
                                   int n_slots, int max_ctx, int kv_heads, int head_dim, int kv_bytes);

sycl::event k_dory2_nope_gqa_prefill(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                     const GpuKvLayer &kv, const GpuAttnScratch &sc, bf16 *out_bf16,
                                     int slot, int pos0, int rows, int max_ctx,
                                     int q_heads, int kv_heads, int head_dim, int kv_bytes);

sycl::event k_dory2_nope_gqa_single_dev(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                        const GpuKvLayer &kv, const GpuAttnScratch &sc, bf16 *out_bf16,
                                        const int32_t *d_slot, const int32_t *d_pos0, int rows,
                                        int max_seq_hint, int max_ctx,
                                        int q_heads, int kv_heads, int head_dim, int kv_bytes);

sycl::event k_dory2_nope_gqa_batch(sycl::queue &q, const bf16 *qkv_in, int qkv_stride,
                                   const GpuKvLayer &kv, const GpuAttnScratch &sc, bf16 *out_bf16,
                                   const int32_t *slot_ids, const int32_t *slot_pos,
                                   int n_slots, int max_seq_hint, int max_ctx,
                                   int q_heads, int kv_heads, int head_dim, int kv_bytes);

// Single-launch batched GDP state copy (all pointer arrays d_*_ptrs MUST reside in device USM).
sycl::event k_dory2_copy_gdp_states_batched(sycl::queue &q,
                                            bf16 *const *d_dst_conv_ptrs, const bf16 *const *d_src_conv_ptrs,
                                            float *const *d_dst_ssm_ptrs, const float *const *d_src_ssm_ptrs,
                                            int n_states, size_t conv_slot_elems, size_t ssm_slot_elems,
                                            int dst_idx, int src_idx);

// Fast 1-row coupled Gumbel-Max / greedy argmax on GPU for loop_draft (writes 1 int32 token to out_tok_dev).
// Contract (matching TpGpuSampler): inv_t <= 0.0f selects greedy argmax; inv_t > 0.0f adds gumbel(key, pos, tok).
sycl::event k_dory2_gumbel_argmax(sycl::queue &q, const float *logits, int vocab,
                                  uint64_t key, uint64_t pos, float inv_t,
                                  float *part_val, int32_t *part_idx, int32_t *out_tok_dev);

}  // namespace xenithium::arch::dory2
