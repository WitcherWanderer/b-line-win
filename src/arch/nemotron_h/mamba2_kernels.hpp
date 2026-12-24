#pragma once
// Native SYCL/ESIMD Mamba-2 (conv1d + register-resident FP32 SSM + gated group RMSNorm)
// and dense trunk helper kernels for B-Line Cascade 3 (NemotronHForCausalLM).

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::arch::nemotron_h {

using bf16 = sycl::ext::oneapi::bfloat16;

// Q8_0 embedding gather (34 B per 32 weights: fp16 scale + 32 int8).
sycl::event k_embed_q8_0(sycl::queue &q, const uint8_t *emb_q8, const int32_t *ids,
                         bf16 *out, int rows, int hidden);

// Exact NemotronHRMSNorm (fp32 variance & weight multiply -> bf16).
sycl::event k_rmsnorm_bf16(sycl::queue &q, const bf16 *x, const bf16 *w, bf16 *out,
                           int rows, int hidden, float eps);

// Fused h_inout += delta_f32 (with BF16 rounding) followed by RMSNorm(h_inout, w) -> norm_out.
// Bit-identical to k_add_residual_f32 + k_rmsnorm_bf16; cuts 29 launches + d_h roundtrips per step!
sycl::event k_add_rmsnorm_bf16(sycl::queue &q, bf16 *h_inout, const float *delta_f32,
                               const bf16 *w, bf16 *norm_out,
                               int rows, int hidden, float eps);

// Residual adds: dst_bf16[i] = bf16(float(dst_bf16[i]) + add_f32[i])
sycl::event k_add_residual_f32(sycl::queue &q, bf16 *dst, const float *add_f32, int64_t n);
sycl::event k_add_residual_bf16(sycl::queue &q, bf16 *dst, const bf16 *add_bf16, int64_t n);

// Fused MoE residual add: dst[i] = bf16(float(dst[i]) + float(routed_bf16[i]) + shared_f32[i])
sycl::event k_add_moe_residual(sycl::queue &q, bf16 *dst, const bf16 *routed_bf16,
                               const float *shared_f32, int64_t n);

// Exact ReLU^2 activation: out[i] = bf16(v > 0 ? v*v : 0)
sycl::event k_relu2_f32_to_bf16(sycl::queue &q, const float *in, bf16 *out, int64_t n);

// Small exact BF16 GEMM (FP32 accumulation): y[M, N] = x[M, K] @ W[N, K]^T (used for router [128, 2688]).
sycl::event k_bf16_gemm_f32(sycl::queue &q, const bf16 *x, const bf16 *w, float *y, int M, int N, int K);

// Mamba-2 depthwise causal conv1d (kernel=4, C=6144) + SiLU for single-slot prefill (T tokens).
// in_proj_f32: [T, in_proj_dim] (xBC begins at col d_inner=4096).
// conv_state:  [3, conv_dim] bf16 (updated in-place with last 3 raw xBC vectors).
sycl::event k_mamba2_conv1d_silu_prefill(sycl::queue &q, const float *in_proj_f32,
                                         const bf16 *conv_w, const bf16 *conv_b,
                                         bf16 *conv_state, float *xbc_act_f32,
                                         int rows, int d_inner, int conv_dim, int in_proj_dim);

// Mamba-2 depthwise causal conv1d + SiLU for multi-slot batched decode (N slots x 1 token).
// conv_states_base: [max_slots, 3, conv_dim] bf16.
sycl::event k_mamba2_conv1d_silu_batch(sycl::queue &q, const float *in_proj_f32,
                                       const bf16 *conv_w, const bf16 *conv_b,
                                       bf16 *conv_states_base, const int32_t *slot_ids,
                                       float *xbc_act_f32,
                                       int n_slots, int d_inner, int conv_dim, int in_proj_dim);

// Register-resident FP32-state ESIMD Mamba-2 SSM for single-slot prefill (T tokens, bit-exact to recurrence!).
// ssm_state: [64, 64, 128] fp32 (loaded ONCE into 8 GRFs per (h,d), looped over t=0..T-1, stored ONCE!).
sycl::event k_mamba2_ssm_esimd_prefill(sycl::queue &q, const float *in_proj_f32,
                                       const float *xbc_act_f32,
                                       const float *A_neg, const float *D_vec, const float *dt_bias,
                                       float *ssm_state, float *y_f32,
                                       int rows, int n_heads, int head_dim, int d_state,
                                       int n_groups, int in_proj_dim, float dt_min);

// Multi-slot batched decode ESIMD Mamba-2 SSM (N slots x 1 token, FP32 state).
// ssm_states_base: [max_slots, 64, 64, 128] fp32.
sycl::event k_mamba2_ssm_esimd_batch(sycl::queue &q, const float *in_proj_f32,
                                     const float *xbc_act_f32,
                                     const float *A_neg, const float *D_vec, const float *dt_bias,
                                     float *ssm_states_base, const int32_t *slot_ids,
                                     float *y_f32,
                                     int n_slots, int n_heads, int head_dim, int d_state,
                                     int n_groups, int in_proj_dim, float dt_min);

// NemotronHRMSNormGated (norm_before_gate=False, group_size=512, 8 groups, eps=1e-5):
//   yg = y_f32 * silu(gate) -> per-group RMSNorm -> bf16(yg_norm) * norm_w -> out_bf16.
sycl::event k_mamba2_gated_rmsnorm(sycl::queue &q, const float *y_f32, const float *in_proj_f32,
                                   const bf16 *norm_w, bf16 *out_bf16,
                                   int rows, int d_inner, int n_groups, int in_proj_dim, float eps);


// Combine routed BF16 + shared FP32 into out_f32 (for single TP2 AllReduce per MoE layer).
sycl::event k_sum_routed_shared_f32(sycl::queue &q, const bf16 *routed_bf16,
                                    const float *shared_f32, float *out_f32, int64_t n);

// Speculative verify conv1d (READ-ONLY conv_state, logs raw xBC BF16 into conv_ver_log [rows, conv_dim]).
sycl::event k_mamba2_conv1d_silu_spec(sycl::queue &q, const float *in_proj_f32,
                                      const bf16 *conv_w, const bf16 *conv_b,
                                      const bf16 *conv_state, bf16 *conv_ver_log,
                                      float *xbc_act_f32,
                                      int rows, int d_inner, int conv_dim, int in_proj_dim);

// Speculative verify ESIMD SSM (READ-ONLY ssm_state, logs dt [rows, n_heads] & optional xbc_act [rows, conv_dim]).
// If xbc_ver_log == nullptr (when xbc_act_f32 already aliases persistent mamba_xbc_ver), skips the redundant xbc_act copy kernel.
sycl::event k_mamba2_ssm_esimd_spec(sycl::queue &q, const float *in_proj_f32,
                                    const float *xbc_act_f32,
                                    const float *A_neg, const float *D_vec, const float *dt_bias,
                                    const float *ssm_state,
                                    float *dt_ver_log, float *xbc_ver_log, float *y_f32,
                                    int rows, int n_heads, int head_dim, int d_state,
                                    int n_groups, int in_proj_dim, float dt_min);

// Bit-exact speculative commit: advances conv_state & ssm_state by exact `keep` steps (1..rows)
// from conv_ver_log, dt_ver_log, xbc_ver_log (100% identical to running `keep` 1-token steps!).
sycl::event k_mamba2_commit_spec(sycl::queue &q,
                                 const bf16 *conv_ver_log, const float *dt_ver_log,
                                 const float *xbc_ver_log, const float *A_neg,
                                 bf16 *conv_state, float *ssm_state,
                                 int keep, int n_heads, int head_dim, int d_state, int n_groups);

// Single-launch batched commit across ALL n_mamba layers (2 kernels total vs 46 un-graphed launches!).
// All pointer arrays (d_*) MUST reside in device USM with length n_mamba.
sycl::event k_mamba2_commit_all_layers(sycl::queue &q,
                                       const bf16 *const *d_conv_ver, const float *const *d_dt_ver,
                                       const float *const *d_xbc_ver, const float *const *d_A_neg,
                                       bf16 *const *d_conv_st, float *const *d_ssm_st,
                                       int n_mamba, int slot, int keep,
                                       size_t conv_slot_elems, size_t ssm_slot_elems,
                                       size_t conv_ver_slot, size_t dt_ver_slot, size_t xbc_ver_slot,
                                       int n_heads, int head_dim, int d_state, int n_groups);

}  // namespace xenithium::arch::nemotron_h
