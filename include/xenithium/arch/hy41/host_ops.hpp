// B-Line · Hy4.1-flash host math & dequantization primitives (shared by loader & hy41-host CTest).
#pragma once

#include <cstdint>
#include <vector>

namespace xenithium::arch::hy41 {

// Unpack one row of compressed-tensors symmetric offset-8 INT4-g128:
//   packed_i32 [K/8], scale_bf16 [K/128] -> out_f32 [K]
void unpack_int4_g128_row(const uint32_t *packed_i32, const uint16_t *scale_bf16, int K, float *out_f32);

// Dequantize block-[128, 128] FP8-E4M3FN matrix [N, K] into BF16 [N, K] (row-major).
// Supports scale stored as BF16 or FP32.
void dequant_fp8_block128_to_bf16(const uint8_t *w_fp8, const float *scale_f32, int N, int K, uint16_t *out_bf16);

// Exact SwiGLU with Hy4.1 swiglu_limit=10.0: gate<=limit, |up|<=limit, silu(gate)*up.
float swiglu_limit_scalar(float gate, float up, float limit = 10.0f);

// Forced-FP32 4-stream identity Hyper-Connection pre/post (matching modeling_hy_v4_flash.py 1:1).
//   streams_f32: [4, H], fn: [8, 4*H], base: [8], scale: [2]
//   out_post: [4], out_h: [H]
void ihc_pre_post_host(const float *streams_f32, const float *fn, const float *base, const float *scale,
                       int H, float hc_magnitude, float hc_eps, float rms_eps,
                       float out_post[4], float *out_h);

// Forced-FP32 HYV4FlashHyperHead collapse:
//   streams_f32: [4, H], fn: [4, 4*H], base: [4], scale: scalar -> out_h: [H]
void ihc_head_collapse_host(const float *streams_f32, const float *fn, const float *base, float scale,
                            int H, float hc_eps, float rms_eps, float *out_h);

// Interleaved GLM-style RoPE on a single 64-dim vector in FP32 at integer position `pos`.
void apply_rope_glm_host(float *vec, int rope_dim, int pos, float theta);

}  // namespace xenithium::arch::hy41
