#pragma once
// Native 6-layer Pure NoPE GQA Attention (32Q / 2KV x 128 on TP1, 16Q / 1KV x 128 on TP2)
// with ESIMD XMX dpas<8,8> Tiled Prefill FlashAttention, asymmetric group-32 INT4 KV (1.875 GiB @ 1M!)
// and INT8 KV cache (3.047 GiB @ 1M!) + Split-KV Decode FlashAttention for B-Line Cascade 3.

#include <cstdint>
#include <sycl/sycl.hpp>

namespace xenithium::arch::nemotron_h {

using bf16 = sycl::ext::oneapi::bfloat16;

// Per-layer KV cache storage for all slots [slots, max_ctx, kv_heads_local, ...].
// kv_mode == 1 (int4 asym-g32): codes [..., 64] uint8, scales [..., 8] half (4 x {scale, min})
// kv_mode == 0 (int8):          codes [..., 128] int8, scales [..., 1] half
struct KvLayerBuf {
  uint8_t *k_codes = nullptr;
  sycl::half *k_scales = nullptr;
  uint8_t *v_codes = nullptr;
  sycl::half *v_scales = nullptr;
};

struct AttnSplitScratch {
  float *part_o = nullptr;  // [max_rows, heads_local, max_splits, head_dim]
  float *part_m = nullptr;  // [max_rows, heads_local, max_splits]
  float *part_l = nullptr;  // [max_rows, heads_local, max_splits]
  int max_rows = 0;
  int max_splits = 64;
};

// Write K/V for single-slot prefill or speculative verify (rows tokens starting at pos0) from fused qkv_f32.
sycl::event k_kv_write_prefill(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                               int slot, int pos0, int rows, int max_ctx,
                               int q_heads, int kv_heads, int head_dim, int kv_mode);

// Write K/V for multi-slot batched decode (n_slots x 1 token at slot_pos[bi] for slot_ids[bi]).
sycl::event k_kv_write_batch(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                             const int32_t *slot_ids, const int32_t *slot_pos,
                             int n_slots, int max_ctx,
                             int q_heads, int kv_heads, int head_dim, int kv_mode);

// Single-slot causal NoPE GQA attention (uses ESIMD XMX dpas<8,8> for prefill rows>=8 when use_xmx=true,
// and Split-KV subgroup-16 for decode/verify rows<=16 up to 1M!).
sycl::event k_nope_gqa_prefill(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                               const AttnSplitScratch &sc, bf16 *out_bf16,
                               int slot, int pos0, int rows, int max_ctx,
                               int q_heads, int kv_heads, int head_dim, int kv_mode,
                               const int32_t *pos0_dev = nullptr, bool use_xmx = true);

// Multi-slot batched decode NoPE GQA attention (n_slots x 1 token, split-KV up to 1M!).
sycl::event k_nope_gqa_batch(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                             const AttnSplitScratch &sc, bf16 *out_bf16,
                             const int32_t *slot_ids, const int32_t *slot_pos,
                             int n_slots, int max_seq_hint, int max_ctx,
                             int q_heads, int kv_heads, int head_dim, int kv_mode);

}  // namespace xenithium::arch::nemotron_h
