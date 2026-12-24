#include "attn_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::nemotron_h {

namespace {

inline uint8_t clamp_u4(float v) {
  int qi = static_cast<int>(sycl::rint(v));
  if (qi < 0) qi = 0;
  if (qi > 15) qi = 15;
  return static_cast<uint8_t>(qi);
}

inline int8_t clamp_i8(float v) {
  int qi = static_cast<int>(sycl::rint(v));
  if (qi < -127) qi = -127;
  if (qi > 127) qi = 127;
  return static_cast<int8_t>(qi);
}

// Per-vector K/V quantization (128 threads = 1 head):
//   kv_mode == 1: Asymmetric unsigned INT4 [0..15] per 32-dim group (4 groups x {scale, min} in fp16).
//                 Zero WHT DC spike on pure-NoPE K/V, 4x tighter resolution, 80 B/head = 1.875 GiB @ 1M ctx!
//   kv_mode == 0: Symmetric INT8 [-127..127] per 128-dim head (1 fp16 scale, 130 B/head = 3.047 GiB @ 1M ctx).
inline void quant_write_one_kv(const float *k_src, const float *v_src,
                               uint8_t *k_dst, sycl::half *ks_dst,
                               uint8_t *v_dst, sycl::half *vs_dst,
                               int tid, int kv_mode, float *sm_k, float *sm_v,
                               const sycl::group<1> &grp) {
  const float kv_val = static_cast<float>(bf16(k_src[tid]));
  const float vv_val = static_cast<float>(bf16(v_src[tid]));
  sm_k[tid] = kv_val;
  sm_v[tid] = vv_val;
  sycl::group_barrier(grp);

  if (kv_mode == 1) {
    const int g = tid >> 5;       // 0..3 (32 dims per group)
    const int lane = tid & 31;    // 0..31
    // Reduce min & max per 32-dim group using sm_k[128..255] / sm_v[128..255]
    float *rk_min = sm_k + 128 + g * 32;
    float *rv_min = sm_v + 128 + g * 32;
    rk_min[lane] = kv_val;
    rv_min[lane] = vv_val;
    sycl::group_barrier(grp);
    for (int s = 16; s > 0; s >>= 1) {
      if (lane < s) {
        rk_min[lane] = sycl::fmin(rk_min[lane], rk_min[lane + s]);
        rv_min[lane] = sycl::fmin(rv_min[lane], rv_min[lane + s]);
      }
      sycl::group_barrier(grp);
    }
    const float kmin = rk_min[0];
    const float vmin = rv_min[0];
    sycl::group_barrier(grp);

    rk_min[lane] = kv_val;
    rv_min[lane] = vv_val;
    sycl::group_barrier(grp);
    for (int s = 16; s > 0; s >>= 1) {
      if (lane < s) {
        rk_min[lane] = sycl::fmax(rk_min[lane], rk_min[lane + s]);
        rv_min[lane] = sycl::fmax(rv_min[lane], rv_min[lane + s]);
      }
      sycl::group_barrier(grp);
    }
    const float kmax = rk_min[0];
    const float vmax = rv_min[0];
    const float sk = (kmax - kmin) / 15.0f;
    const float sv = (vmax - vmin) / 15.0f;
    const float ik = (sk > 1e-12f) ? (1.0f / sk) : 0.0f;
    const float iv = (sv > 1e-12f) ? (1.0f / sv) : 0.0f;
    if (lane == 0) {
      ks_dst[g * 2 + 0] = sycl::half(sk);
      ks_dst[g * 2 + 1] = sycl::half(kmin);
      vs_dst[g * 2 + 0] = sycl::half(sv);
      vs_dst[g * 2 + 1] = sycl::half(vmin);
    }
    sm_k[tid] = static_cast<float>(clamp_u4((kv_val - kmin) * ik));
    sm_v[tid] = static_cast<float>(clamp_u4((vv_val - vmin) * iv));
    sycl::group_barrier(grp);
    if (tid < 64) {
      const uint8_t k0 = static_cast<uint8_t>(sm_k[2 * tid + 0]);
      const uint8_t k1 = static_cast<uint8_t>(sm_k[2 * tid + 1]);
      k_dst[tid] = static_cast<uint8_t>((k0 & 0x0Fu) | ((k1 & 0x0Fu) << 4));
      const uint8_t v0 = static_cast<uint8_t>(sm_v[2 * tid + 0]);
      const uint8_t v1 = static_cast<uint8_t>(sm_v[2 * tid + 1]);
      v_dst[tid] = static_cast<uint8_t>((v0 & 0x0Fu) | ((v1 & 0x0Fu) << 4));
    }
  } else {
    float *rk = sm_k + 128;
    float *rv = sm_v + 128;
    rk[tid] = sycl::fabs(kv_val);
    rv[tid] = sycl::fabs(vv_val);
    sycl::group_barrier(grp);
    for (int s = 64; s > 0; s >>= 1) {
      if (tid < s) {
        rk[tid] = sycl::fmax(rk[tid], rk[tid + s]);
        rv[tid] = sycl::fmax(rv[tid], rv[tid + s]);
      }
      sycl::group_barrier(grp);
    }
    const float sk = rk[0] / 127.0f;
    const float sv = rv[0] / 127.0f;
    const float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
    const float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
    if (tid == 0) {
      ks_dst[0] = sycl::half(sk);
      vs_dst[0] = sycl::half(sv);
    }
    k_dst[tid] = static_cast<uint8_t>(clamp_i8(kv_val * ik));
    v_dst[tid] = static_cast<uint8_t>(clamp_i8(vv_val * iv));
  }
}

}  // namespace

sycl::event k_kv_write_prefill(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                               int slot, int pos0, int rows, int max_ctx,
                               int q_heads, int kv_heads, int head_dim, int kv_mode) {
  if (head_dim != 128) throw std::invalid_argument("k_kv_write_prefill requires head_dim == 128");
  const int q_dim = q_heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const size_t code_stride = (kv_mode == 1) ? 64u : 128u;
  const size_t scale_stride = (kv_mode == 1) ? 8u : 1u;
  const size_t n_wgs = static_cast<size_t>(rows) * kv_heads;

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_k(sycl::range<1>(256), h);
    sycl::local_accessor<float, 1> sm_v(sycl::range<1>(256), h);
    h.parallel_for(sycl::nd_range<1>(n_wgs * 128, 128), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int r = wg / kv_heads;
      const int kh = wg % kv_heads;
      const int pos = pos0 + r;
      if (pos < 0 || pos >= max_ctx) return;

      const float *row = qkv_f32 + static_cast<size_t>(r) * qkv_stride;
      const float *k_src = row + q_dim + static_cast<size_t>(kh) * 128;
      const float *v_src = row + q_dim + kv_dim + static_cast<size_t>(kh) * 128;

      const size_t kv_idx = (static_cast<size_t>(slot) * max_ctx + pos) * kv_heads + kh;
      quant_write_one_kv(k_src, v_src,
                         kv.k_codes + kv_idx * code_stride,
                         kv.k_scales + kv_idx * scale_stride,
                         kv.v_codes + kv_idx * code_stride,
                         kv.v_scales + kv_idx * scale_stride,
                         tid, kv_mode, sm_k.get_multi_ptr<sycl::access::decorated::no>().get(),
                         sm_v.get_multi_ptr<sycl::access::decorated::no>().get(),
                         it.get_group());
    });
  });
}

sycl::event k_kv_write_batch(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                             const int32_t *slot_ids, const int32_t *slot_pos,
                             int n_slots, int max_ctx,
                             int q_heads, int kv_heads, int head_dim, int kv_mode) {
  if (head_dim != 128) throw std::invalid_argument("k_kv_write_batch requires head_dim == 128");
  const int q_dim = q_heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const size_t code_stride = (kv_mode == 1) ? 64u : 128u;
  const size_t scale_stride = (kv_mode == 1) ? 8u : 1u;
  const size_t n_wgs = static_cast<size_t>(n_slots) * kv_heads;

  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm_k(sycl::range<1>(256), h);
    sycl::local_accessor<float, 1> sm_v(sycl::range<1>(256), h);
    h.parallel_for(sycl::nd_range<1>(n_wgs * 128, 128), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int bi = wg / kv_heads;
      const int kh = wg % kv_heads;
      const int sl = slot_ids[bi];
      const int pos = slot_pos[bi];
      if (pos < 0 || pos >= max_ctx) return;

      const float *row = qkv_f32 + static_cast<size_t>(bi) * qkv_stride;
      const float *k_src = row + q_dim + static_cast<size_t>(kh) * 128;
      const float *v_src = row + q_dim + kv_dim + static_cast<size_t>(kh) * 128;

      const size_t kv_idx = (static_cast<size_t>(sl) * max_ctx + pos) * kv_heads + kh;
      quant_write_one_kv(k_src, v_src,
                         kv.k_codes + kv_idx * code_stride,
                         kv.k_scales + kv_idx * scale_stride,
                         kv.v_codes + kv_idx * code_stride,
                         kv.v_scales + kv_idx * scale_stride,
                         tid, kv_mode, sm_k.get_multi_ptr<sycl::access::decorated::no>().get(),
                         sm_v.get_multi_ptr<sycl::access::decorated::no>().get(),
                         it.get_group());
    });
  });
}

namespace {

// GQA-16 Shared-KV Tiled Subgroup-16 NoPE FlashAttention!
// Each work-group = 256 threads = 16 subgroups of 16 lanes = ALL 16 Q heads sharing ONE KV head `kh`!
// Each tile loads BK=32 K/V vectors ONCE into SLM (bf16, 16 KB total) -> 16x global KV bandwidth reuse,
// and every dot product uses 4-cycle hardware subgroup reduction (ZERO work-group barriers per KV token!).
sycl::event launch_nope_gqa_split(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                                  const AttnSplitScratch &sc, bf16 *out_bf16,
                                  const int32_t *slot_ids, const int32_t *slot_pos,
                                  int single_slot, int single_pos0, const int32_t *single_pos0_dev,
                                  int rows, int n_splits, int max_ctx,
                                  int q_heads, int kv_heads, int head_dim, int kv_mode) {
  if (head_dim != 128) throw std::invalid_argument("launch_nope_gqa_split requires head_dim == 128");
  const int gqa_ratio = q_heads / kv_heads;
  if (gqa_ratio != 16) throw std::invalid_argument("launch_nope_gqa_split requires gqa_ratio == 16");
  const int q_dim = q_heads * head_dim;
  const int kv_dim = kv_heads * head_dim;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int ns = std::clamp(n_splits, 1, sc.max_splits);
  constexpr int kBK = 32;  // 32 KV tokens per shared SLM tile

  if (ns == 1 && !slot_ids && rows >= 4) {
    // BQ=4 Multi-Row GQA-16 Shared-KV Tiled FlashAttention (64x KV reuse across 4 rows x 16 Q heads!)
    constexpr int kBQ = 4;
    const int n_rb = (rows + kBQ - 1) / kBQ;
    const size_t n_wgs = static_cast<size_t>(n_rb) * kv_heads;
    return q.submit([&](sycl::handler &h) {
      sycl::local_accessor<bf16, 1> sm_k(sycl::range<1>(kBK * 128), h);
      sycl::local_accessor<bf16, 1> sm_v(sycl::range<1>(kBK * 128), h);
      h.parallel_for(sycl::nd_range<1>(n_wgs * 256, 256),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sg_id = lid >> 4;
        const int lane = lid & 15;
        const int rb = wg / kv_heads;
        const int kh = wg % kv_heads;
        const int qh = kh * 16 + sg_id;
        const int r0 = rb * kBQ;
        const int n_r = (r0 + kBQ <= rows) ? kBQ : (rows - r0);
        const int p0 = single_pos0_dev ? single_pos0_dev[0] : single_pos0;
        const int max_seq = ((p0 + r0 + n_r) <= max_ctx) ? (p0 + r0 + n_r) : max_ctx;

        float q0[kBQ][4], q1[kBQ][4];
        float m_cur[kBQ], l_cur[kBQ];
        float ov[kBQ][8];
        int r_seq[kBQ];
        #pragma unroll
        for (int b = 0; b < kBQ; ++b) {
          m_cur[b] = -1e30f;
          l_cur[b] = 0.0f;
          #pragma unroll
          for (int k = 0; k < 8; ++k) ov[b][k] = 0.0f;
          if (b < n_r) {
            const int r = r0 + b;
            r_seq[b] = ((p0 + r + 1) <= max_ctx) ? (p0 + r + 1) : max_ctx;
            const float *qp = qkv_f32 + static_cast<size_t>(r) * qkv_stride + static_cast<size_t>(qh) * 128;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
              q0[b][k] = static_cast<float>(bf16(qp[lane + k * 16]));
              q1[b][k] = static_cast<float>(bf16(qp[64 + lane + k * 16]));
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
              q0[b][k] *= inv_sqrt_d;
              q1[b][k] *= inv_sqrt_d;
            }
          } else {
            r_seq[b] = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) { q0[b][k] = 0.0f; q1[b][k] = 0.0f; }
          }
        }

        const size_t slot_base = static_cast<size_t>(single_slot) * max_ctx;
        for (int t0 = 0; t0 < max_seq; t0 += kBK) {
          const int t_cnt = (t0 + kBK <= max_seq) ? kBK : (max_seq - t0);
          for (int e = lid; e < t_cnt * 128; e += 256) {
            const int j = e >> 7;
            const int d = e & 127;
            const size_t kv_idx = (slot_base + (t0 + j)) * kv_heads + kh;
            float kv_v = 0.0f, vv_v = 0.0f;
            if (kv_mode == 1) {
              const int g = d >> 5;
              const uint8_t kb = kv.k_codes[kv_idx * 64 + (d >> 1)];
              const int kq = (d & 1) ? ((kb >> 4) & 0x0F) : (kb & 0x0F);
              kv_v = static_cast<float>(kq) * static_cast<float>(kv.k_scales[kv_idx * 8 + g * 2 + 0])
                   + static_cast<float>(kv.k_scales[kv_idx * 8 + g * 2 + 1]);
              const uint8_t vb = kv.v_codes[kv_idx * 64 + (d >> 1)];
              const int vq = (d & 1) ? ((vb >> 4) & 0x0F) : (vb & 0x0F);
              vv_v = static_cast<float>(vq) * static_cast<float>(kv.v_scales[kv_idx * 8 + g * 2 + 0])
                   + static_cast<float>(kv.v_scales[kv_idx * 8 + g * 2 + 1]);
            } else {
              const int8_t kq = static_cast<int8_t>(kv.k_codes[kv_idx * 128 + d]);
              kv_v = static_cast<float>(kq) * static_cast<float>(kv.k_scales[kv_idx]);
              const int8_t vq = static_cast<int8_t>(kv.v_codes[kv_idx * 128 + d]);
              vv_v = static_cast<float>(vq) * static_cast<float>(kv.v_scales[kv_idx]);
            }
            sm_k[e] = bf16(kv_v);
            sm_v[e] = bf16(vv_v);
          }
          sycl::group_barrier(it.get_group());

          // Reuse every SLM-loaded K/V vector across all kBQ=4 rows x 16 Q heads!
          for (int j = 0; j < t_cnt; ++j) {
            const int base = j * 128;
            const int tok = t0 + j;
            float k0[4], k1[4], v0[4], v1[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
              k0[k] = static_cast<float>(sm_k[base + lane + k * 16]);
              k1[k] = static_cast<float>(sm_k[base + 64 + lane + k * 16]);
              v0[k] = static_cast<float>(sm_v[base + lane + k * 16]);
              v1[k] = static_cast<float>(sm_v[base + 64 + lane + k * 16]);
            }
            #pragma unroll
            for (int b = 0; b < kBQ; ++b) {
              if (tok >= r_seq[b]) continue;
              float dot = 0.0f;
              #pragma unroll
              for (int k = 0; k < 4; ++k) {
                dot += q0[b][k] * k0[k] + q1[b][k] * k1[k];
              }
              const float sc_val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
              const float m_new = sycl::fmax(m_cur[b], sc_val);
              const float alpha = (m_cur[b] > -1e29f) ? sycl::exp(m_cur[b] - m_new) : 0.0f;
              const float p = sycl::exp(sc_val - m_new);
              l_cur[b] = l_cur[b] * alpha + p;
              m_cur[b] = m_new;
              #pragma unroll
              for (int k = 0; k < 4; ++k) {
                ov[b][k]     = ov[b][k]     * alpha + p * v0[k];
                ov[b][k + 4] = ov[b][k + 4] * alpha + p * v1[k];
              }
            }
          }
          sycl::group_barrier(it.get_group());
        }

        #pragma unroll
        for (int b = 0; b < kBQ; ++b) {
          if (b >= n_r) continue;
          const float lv = l_cur[b];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
          bf16 *optr = out_bf16 + (static_cast<size_t>(r0 + b) * q_heads + qh) * 128;
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            optr[lane + k * 16]      = bf16(ov[b][k] * inv_l);
            optr[64 + lane + k * 16] = bf16(ov[b][k + 4] * inv_l);
          }
        }
      });
    });
  }
    if (ns == 1) {
    // Single-pass GQA-16 tiled FlashAttention (rows * kv_heads work-groups x 256 threads)
    const size_t n_wgs = static_cast<size_t>(rows) * kv_heads;
    return q.submit([&](sycl::handler &h) {
      sycl::local_accessor<bf16, 1> sm_k(sycl::range<1>(kBK * 128), h);
      sycl::local_accessor<bf16, 1> sm_v(sycl::range<1>(kBK * 128), h);
      h.parallel_for(sycl::nd_range<1>(n_wgs * 256, 256),
                     [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const auto sg = it.get_sub_group();
        const int sg_id = lid >> 4;   // 0..15 -> Q head offset within KV group
        const int lane = lid & 15;    // 0..15 -> holds dims {lane + k*16} for k=0..7
        const int r = wg / kv_heads;
        const int kh = wg % kv_heads;
        const int qh = kh * 16 + sg_id;

        const int sl = slot_ids ? slot_ids[r] : single_slot;
        const int pos = slot_pos ? slot_pos[r]
                                 : ((single_pos0_dev ? single_pos0_dev[0] : single_pos0) + r);
        const int seq_len = (pos + 1 <= max_ctx) ? (pos + 1) : max_ctx;

        const float *q_ptr = qkv_f32 + static_cast<size_t>(r) * qkv_stride + static_cast<size_t>(qh) * 128;
        float q0[4], q1[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          q0[k] = static_cast<float>(bf16(q_ptr[lane + k * 16]));
          q1[k] = static_cast<float>(bf16(q_ptr[64 + lane + k * 16]));
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          q0[k] *= inv_sqrt_d;
          q1[k] *= inv_sqrt_d;
        }

        float m_cur = -1e30f;
        float l_cur = 0.0f;
        float ov[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const size_t slot_base = static_cast<size_t>(sl) * max_ctx;

        for (int t0 = 0; t0 < seq_len; t0 += kBK) {
          const int t_cnt = (t0 + kBK <= seq_len) ? kBK : (seq_len - t0);
          // Cooperatively dequantize t_cnt K/V vectors into SLM (256 threads -> 16 elems/thread across 32x128)
          for (int e = lid; e < t_cnt * 128; e += 256) {
            const int j = e >> 7;
            const int d = e & 127;
            const size_t kv_idx = (slot_base + (t0 + j)) * kv_heads + kh;
            float kv_v = 0.0f, vv_v = 0.0f;
            if (kv_mode == 1) {
              const int g = d >> 5;
              const uint8_t kb = kv.k_codes[kv_idx * 64 + (d >> 1)];
              const int kq = (d & 1) ? ((kb >> 4) & 0x0F) : (kb & 0x0F);
              kv_v = static_cast<float>(kq) * static_cast<float>(kv.k_scales[kv_idx * 8 + g * 2 + 0])
                   + static_cast<float>(kv.k_scales[kv_idx * 8 + g * 2 + 1]);
              const uint8_t vb = kv.v_codes[kv_idx * 64 + (d >> 1)];
              const int vq = (d & 1) ? ((vb >> 4) & 0x0F) : (vb & 0x0F);
              vv_v = static_cast<float>(vq) * static_cast<float>(kv.v_scales[kv_idx * 8 + g * 2 + 0])
                   + static_cast<float>(kv.v_scales[kv_idx * 8 + g * 2 + 1]);
            } else {
              const int8_t kq = static_cast<int8_t>(kv.k_codes[kv_idx * 128 + d]);
              kv_v = static_cast<float>(kq) * static_cast<float>(kv.k_scales[kv_idx]);
              const int8_t vq = static_cast<int8_t>(kv.v_codes[kv_idx * 128 + d]);
              vv_v = static_cast<float>(vq) * static_cast<float>(kv.v_scales[kv_idx]);
            }
            sm_k[e] = bf16(kv_v);
            sm_v[e] = bf16(vv_v);
          }
          sycl::group_barrier(it.get_group());

          // All 16 Q heads compute against the shared SLM tile with ZERO WG barriers!
          for (int j = 0; j < t_cnt; ++j) {
            const int base = j * 128;
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
              dot += q0[k] * static_cast<float>(sm_k[base + lane + k * 16]);
              dot += q1[k] * static_cast<float>(sm_k[base + 64 + lane + k * 16]);
            }
            const float sc_val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
            const float m_new = sycl::fmax(m_cur, sc_val);
            const float alpha = (m_cur > -1e29f) ? sycl::exp(m_cur - m_new) : 0.0f;
            const float p = sycl::exp(sc_val - m_new);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
              ov[k]     = ov[k]     * alpha + p * static_cast<float>(sm_v[base + lane + k * 16]);
              ov[k + 4] = ov[k + 4] * alpha + p * static_cast<float>(sm_v[base + 64 + lane + k * 16]);
            }
          }
          sycl::group_barrier(it.get_group());
        }

        const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
        bf16 *optr = out_bf16 + (static_cast<size_t>(r) * q_heads + qh) * 128;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          optr[lane + k * 16]      = bf16(ov[k] * inv_l);
          optr[64 + lane + k * 16] = bf16(ov[k + 4] * inv_l);
        }
      });
    });
  }

  // Split-KV Stage 1: rows * kv_heads * ns work-groups x 256 threads (16 Q heads sharing KV tile!)
  const size_t n_wgs1 = static_cast<size_t>(rows) * kv_heads * ns;
  const int max_sp = sc.max_splits;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<bf16, 1> sm_k(sycl::range<1>(kBK * 128), h);
    sycl::local_accessor<bf16, 1> sm_v(sycl::range<1>(kBK * 128), h);
    h.parallel_for(sycl::nd_range<1>(n_wgs1 * 256, 256),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int wg = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));
      const auto sg = it.get_sub_group();
      const int sg_id = lid >> 4;
      const int lane = lid & 15;
      const int sp = wg % ns;
      const int rkh = wg / ns;
      const int r = rkh / kv_heads;
      const int kh = rkh % kv_heads;
      const int qh = kh * 16 + sg_id;

      const int sl = slot_ids ? slot_ids[r] : single_slot;
      const int pos = slot_pos ? slot_pos[r]
                               : ((single_pos0_dev ? single_pos0_dev[0] : single_pos0) + r);
      const int seq_len = (pos + 1 <= max_ctx) ? (pos + 1) : max_ctx;
      const int chunk = (seq_len + ns - 1) / ns;
      const int tbeg = sp * chunk;
      const int tend = (tbeg + chunk < seq_len) ? (tbeg + chunk) : seq_len;

      const size_t ml_idx = (static_cast<size_t>(r) * q_heads + qh) * max_sp + sp;
      if (tbeg >= tend) {
        if (lane == 0) {
          sc.part_m[ml_idx] = -1e30f;
          sc.part_l[ml_idx] = 0.0f;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          sc.part_o[ml_idx * 128 + lane + k * 16] = 0.0f;
          sc.part_o[ml_idx * 128 + 64 + lane + k * 16] = 0.0f;
        }
        return;
      }

      const float *q_ptr = qkv_f32 + static_cast<size_t>(r) * qkv_stride + static_cast<size_t>(qh) * 128;
      float q0[4], q1[4];
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        q0[k] = static_cast<float>(bf16(q_ptr[lane + k * 16]));
        q1[k] = static_cast<float>(bf16(q_ptr[64 + lane + k * 16]));
      }
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        q0[k] *= inv_sqrt_d;
        q1[k] *= inv_sqrt_d;
      }

      float m_cur = -1e30f;
      float l_cur = 0.0f;
      float ov[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const size_t slot_base = static_cast<size_t>(sl) * max_ctx;

      for (int t0 = tbeg; t0 < tend; t0 += kBK) {
        const int t_cnt = (t0 + kBK <= tend) ? kBK : (tend - t0);
        for (int e = lid; e < t_cnt * 128; e += 256) {
          const int j = e >> 7;
          const int d = e & 127;
          const size_t kv_idx = (slot_base + (t0 + j)) * kv_heads + kh;
          float kv_v = 0.0f, vv_v = 0.0f;
          if (kv_mode == 1) {
            const int g = d >> 5;
            const uint8_t kb = kv.k_codes[kv_idx * 64 + (d >> 1)];
            const int kq = (d & 1) ? ((kb >> 4) & 0x0F) : (kb & 0x0F);
            kv_v = static_cast<float>(kq) * static_cast<float>(kv.k_scales[kv_idx * 8 + g * 2 + 0])
                 + static_cast<float>(kv.k_scales[kv_idx * 8 + g * 2 + 1]);
            const uint8_t vb = kv.v_codes[kv_idx * 64 + (d >> 1)];
            const int vq = (d & 1) ? ((vb >> 4) & 0x0F) : (vb & 0x0F);
            vv_v = static_cast<float>(vq) * static_cast<float>(kv.v_scales[kv_idx * 8 + g * 2 + 0])
                 + static_cast<float>(kv.v_scales[kv_idx * 8 + g * 2 + 1]);
          } else {
            const int8_t kq = static_cast<int8_t>(kv.k_codes[kv_idx * 128 + d]);
            kv_v = static_cast<float>(kq) * static_cast<float>(kv.k_scales[kv_idx]);
            const int8_t vq = static_cast<int8_t>(kv.v_codes[kv_idx * 128 + d]);
            vv_v = static_cast<float>(vq) * static_cast<float>(kv.v_scales[kv_idx]);
          }
          sm_k[e] = bf16(kv_v);
          sm_v[e] = bf16(vv_v);
        }
        sycl::group_barrier(it.get_group());

        for (int j = 0; j < t_cnt; ++j) {
          const int base = j * 128;
          float dot = 0.0f;
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            dot += q0[k] * static_cast<float>(sm_k[base + lane + k * 16]);
            dot += q1[k] * static_cast<float>(sm_k[base + 64 + lane + k * 16]);
          }
          const float sc_val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
          const float m_new = sycl::fmax(m_cur, sc_val);
          const float alpha = (m_cur > -1e29f) ? sycl::exp(m_cur - m_new) : 0.0f;
          const float p = sycl::exp(sc_val - m_new);
          l_cur = l_cur * alpha + p;
          m_cur = m_new;
          #pragma unroll
          for (int k = 0; k < 4; ++k) {
            ov[k]     = ov[k]     * alpha + p * static_cast<float>(sm_v[base + lane + k * 16]);
            ov[k + 4] = ov[k + 4] * alpha + p * static_cast<float>(sm_v[base + 64 + lane + k * 16]);
          }
        }
        sycl::group_barrier(it.get_group());
      }

      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        sc.part_o[ml_idx * 128 + lane + k * 16] = ov[k];
        sc.part_o[ml_idx * 128 + 64 + lane + k * 16] = ov[k + 4];
      }
      if (lane == 0) {
        sc.part_m[ml_idx] = m_cur;
        sc.part_l[ml_idx] = l_cur;
      }
    });
  });

  // Split-KV Stage 2: reduce across ns splits
  const size_t n_wgs2 = static_cast<size_t>(rows) * q_heads;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs2 * 128, 128), [=](sycl::nd_item<1> it) {
      const int rqh = static_cast<int>(it.get_group(0));
      const int d = static_cast<int>(it.get_local_id(0));
      const size_t base = static_cast<size_t>(rqh) * max_sp;
      float m_max = -1e30f;
      for (int sp = 0; sp < ns; ++sp) {
        const float ls = sc.part_l[base + sp];
        if (ls > 0.0f) m_max = sycl::fmax(m_max, sc.part_m[base + sp]);
      }
      float acc = 0.0f;
      float l_tot = 0.0f;
      for (int sp = 0; sp < ns; ++sp) {
        const float ls = sc.part_l[base + sp];
        if (ls > 0.0f) {
          const float w = sycl::exp(sc.part_m[base + sp] - m_max);
          l_tot += ls * w;
          acc += sc.part_o[(base + sp) * 128 + d] * w;
        }
      }
      out_bf16[static_cast<size_t>(rqh) * 128 + d] = bf16((l_tot > 0.0f) ? (acc / l_tot) : 0.0f);
    });
  });
}


namespace esimd = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

template <int KvMode>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, 128> load_kv_vec_esimd(
    const uint8_t *codes, const sycl::half *scales, size_t kv_idx) {
  if constexpr (KvMode == 1) {
    // Asymmetric unsigned INT4 [0..15] per 32 dims: 64 B packed codes + 8 half {scale, min}
    esimd::simd<uint8_t, 64> raw = esimd::block_load<uint8_t, 64>(codes + kv_idx * 64);
    esimd::simd<float, 8> sm = esimd::convert<float>(esimd::block_load<sycl::half, 8>(scales + kv_idx * 8));
    esimd::simd<bf16, 128> out;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const float sc = sm[g * 2 + 0];
      const float mn = sm[g * 2 + 1];
      esimd::simd<uint8_t, 16> rb = raw.select<16, 1>(g * 16);
      esimd::simd<float, 16> lo = esimd::convert<float>(rb & static_cast<uint8_t>(0x0F)) * sc + mn;
      esimd::simd<float, 16> hi = esimd::convert<float>(rb >> 4) * sc + mn;
      esimd::simd<bf16, 32> blk;
      blk.select<16, 2>(0) = esimd::convert<bf16>(lo);
      blk.select<16, 2>(1) = esimd::convert<bf16>(hi);
      out.select<32, 1>(g * 32) = blk;
    }
    return out;
  } else {
    // Symmetric INT8 per 128 dims: 128 B int8 codes + 1 half scale
    const float sc = static_cast<float>(scales[kv_idx]);
    esimd::simd<int8_t, 128> raw = esimd::block_load<int8_t, 128>(reinterpret_cast<const int8_t *>(codes) + kv_idx * 128);
    esimd::simd<bf16, 128> out;
    out.select<64, 1>(0)  = esimd::convert<bf16>(esimd::convert<float>(raw.select<64, 1>(0).read()) * sc);
    out.select<64, 1>(64) = esimd::convert<bf16>(esimd::convert<float>(raw.select<64, 1>(64).read()) * sc);
    return out;
  }
}

// ESIMD XMX dpas<8,8> Pure-NoPE GQA-16 Tiled FlashAttention for Prefill (rows >= 8).
// 1 WG = 16 items = ALL 16 Q heads sharing 1 KV head x 8 Q rows (128x global KV reuse!).
// Uses 24 KB SLM: 8 KB raw K staging + 8 KB K-VNNI2 + 8 KB V-VNNI2 -> 256 dpas<8,8> / tile!
template <int KvMode>
sycl::event launch_nope_gqa_xmx_prefill(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                                        bf16 *out_bf16, int slot, int pos0, int rows, int max_ctx,
                                        int q_heads, int kv_heads) {
  constexpr int kBQ = 8;
  constexpr int kBK = 32;
  constexpr uint32_t kKRawOff = 0;
  constexpr uint32_t kKVnniOff = 8192;
  constexpr uint32_t kVVnniOff = 16384;
  constexpr uint32_t kSlmBytes = 24576;

  const int q_dim = q_heads * 128;
  const int kv_dim = kv_heads * 128;
  const int qkv_stride = q_dim + 2 * kv_dim;
  const float inv_sqrt_d = 0.08838834764831845f;  // 1 / sqrt(128)
  const int n_rb = (rows + kBQ - 1) / kBQ;
  const size_t n_wgs = static_cast<size_t>(n_rb) * kv_heads;
  const uint8_t *k_codes = kv.k_codes;
  const sycl::half *k_scales = kv.k_scales;
  const uint8_t *v_codes = kv.v_codes;
  const sycl::half *v_scales = kv.v_scales;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(n_wgs * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
      esimd::slm_init<kSlmBytes>();
      const int wg = static_cast<int>(it.get_group(0));
      const int lid = static_cast<int>(it.get_local_id(0));  // 0..15 -> Q head offset within GQA-16 group
      const int rb = wg / kv_heads;
      const int kh = wg % kv_heads;
      const int qh = kh * 16 + lid;
      const int r0 = rb * kBQ;
      const int n_r = (r0 + kBQ <= rows) ? kBQ : (rows - r0);
      const int max_seq = ((pos0 + r0 + n_r) <= max_ctx) ? (pos0 + r0 + n_r) : max_ctx;

      // Load 8 Q rows x 128 dims into 8 x [8, 16] bf16 A-operands (pre-scaled by 1/sqrt(128))
      esimd::simd<bf16, 128> Q_reg[8];
      int r_seq[kBQ];
#pragma unroll
      for (int dc = 0; dc < 8; ++dc) Q_reg[dc] = bf16(0.0f);
#pragma unroll
      for (int b = 0; b < kBQ; ++b) {
        if (b < n_r) {
          const int r = r0 + b;
          r_seq[b] = ((pos0 + r + 1) <= max_ctx) ? (pos0 + r + 1) : max_ctx;
          const float *qp = qkv_f32 + static_cast<size_t>(r) * qkv_stride + static_cast<size_t>(qh) * 128;
          esimd::simd<bf16, 64> qlo = esimd::convert<bf16>(esimd::block_load<float, 64>(qp + 0));
          esimd::simd<bf16, 64> qhi = esimd::convert<bf16>(esimd::block_load<float, 64>(qp + 64));
#pragma unroll
          for (int dc = 0; dc < 4; ++dc) {
            Q_reg[dc].select<16, 1>(b * 16)     = qlo.select<16, 1>(dc * 16);
            Q_reg[dc + 4].select<16, 1>(b * 16) = qhi.select<16, 1>(dc * 16);
          }
        } else {
          r_seq[b] = 0;
        }
      }

      esimd::simd<float, 8> m_cur(-1e30f);
      esimd::simd<float, 8> l_cur(0.0f);
      esimd::simd<float, 128> O_reg[8];
#pragma unroll
      for (int dc = 0; dc < 8; ++dc) O_reg[dc] = 0.0f;

      const size_t slot_base = static_cast<size_t>(slot) * max_ctx;
      const int my_sub = lid >> 3;   // 0..1 (for 2 sub-tiles of 16 tokens)
      const int my_pair = lid & 7;   // 0..7 (token pair within sub-tile)
      const int my_dc = lid & 7;     // 0..7 (16-dim chunk for K VNNI2 transpose)

      for (int t0 = 0; t0 < max_seq; t0 += kBK) {
        const int t_cnt = (t0 + kBK <= max_seq) ? kBK : (max_seq - t0);
        const int j0 = lid * 2;
        const int j1 = j0 + 1;

        // 1. Cooperative dequant of 2 adjacent tokens (j0, j1) -> K raw SLM & V VNNI2 SLM!
        esimd::simd<bf16, 128> k0(bf16(0.0f)), k1(bf16(0.0f));
        esimd::simd<bf16, 128> v0(bf16(0.0f)), v1(bf16(0.0f));
        if (j0 < t_cnt) {
          const size_t idx0 = (slot_base + (t0 + j0)) * kv_heads + kh;
          k0 = load_kv_vec_esimd<KvMode>(k_codes, k_scales, idx0);
          v0 = load_kv_vec_esimd<KvMode>(v_codes, v_scales, idx0);
        }
        if (j1 < t_cnt) {
          const size_t idx1 = (slot_base + (t0 + j1)) * kv_heads + kh;
          k1 = load_kv_vec_esimd<KvMode>(k_codes, k_scales, idx1);
          v1 = load_kv_vec_esimd<KvMode>(v_codes, v_scales, idx1);
        }
        esimd::slm_block_store<bf16, 128>(kKRawOff + static_cast<uint32_t>(j0) * 256u, k0);
        esimd::slm_block_store<bf16, 128>(kKRawOff + static_cast<uint32_t>(j1) * 256u, k1);
#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
          esimd::simd<bf16, 32> vv;
          vv.select<16, 2>(0) = v0.select<16, 1>(dc * 16);
          vv.select<16, 2>(1) = v1.select<16, 1>(dc * 16);
          esimd::slm_block_store<bf16, 32>(
              kVVnniOff + static_cast<uint32_t>((my_sub * 8 + dc) * 512 + my_pair * 64), vv);
        }
        esimd::barrier();

        // 2. Cooperative K VNNI2 transpose: item lid handles tile (my_sub, my_dc) [16 tokens x 8 bf16-pairs]
        {
          esimd::simd<uint32_t, 128> kt;
          const uint32_t base_sub = kKRawOff + static_cast<uint32_t>(my_sub * 16) * 256u + static_cast<uint32_t>(my_dc) * 32u;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            esimd::simd<uint32_t, 8> row8 = esimd::slm_block_load<uint32_t, 8>(base_sub + static_cast<uint32_t>(j) * 256u);
#pragma unroll
            for (int kp = 0; kp < 8; ++kp) {
              kt[kp * 16 + j] = row8[kp];
            }
          }
          esimd::slm_block_store<uint32_t, 128>(
              kKVnniOff + static_cast<uint32_t>(my_sub * 8 + my_dc) * 512u, kt);
        }
        esimd::barrier();

        // 3. XMX dpas<8,8> QK^T + online softmax + PV across both 16-token sub-tiles
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int t_sub = t0 + sub * 16;
          if (t_sub >= max_seq) break;

          esimd::simd<float, 128> S(0.0f);
#pragma unroll
          for (int dc = 0; dc < 8; ++dc) {
            esimd::simd<bf16, 256> Kb = esimd::slm_block_load<bf16, 256>(
                kKVnniOff + static_cast<uint32_t>(sub * 8 + dc) * 512u);
            S = xmx::dpas<8, 8, float, float, bf16, bf16>(S, Kb, Q_reg[dc]);
          }
          S *= inv_sqrt_d;

          esimd::simd<int, 16> tok_idx(t_sub, 1);
          esimd::simd<bf16, 128> P_bf16(bf16(0.0f));
#pragma unroll
          for (int b = 0; b < kBQ; ++b) {
            if (b >= n_r) continue;
            auto mask = (tok_idx >= r_seq[b]);
            esimd::simd<float, 16> sr = S.select<16, 1>(b * 16);
            sr.merge(-1e30f, mask);
            const float m_blk = esimd::hmax<float>(sr);
            const float m_prev = m_cur[b];
            const float m_new = (m_blk > m_prev) ? m_blk : m_prev;
            float alpha = 0.0f;
            if (m_prev > -1e29f && m_new > -1e29f) {
              const float dm = m_prev - m_new;
              alpha = (dm < -80.0f) ? 0.0f : esimd::exp(dm);
            }
            esimd::simd<float, 16> df = sr - m_new;
            df.merge(-100.0f, mask);
            esimd::simd<float, 16> pf = esimd::exp(esimd::max<float>(df, -80.0f));
            pf.merge(0.0f, mask | (df < -80.0f));
            l_cur[b] = l_cur[b] * alpha + esimd::reduce<float>(pf, std::plus<>());
            m_cur[b] = m_new;
            P_bf16.select<16, 1>(b * 16) = esimd::convert<bf16>(pf);
            if (alpha != 1.0f) {
#pragma unroll
              for (int dc = 0; dc < 8; ++dc) {
                O_reg[dc].select<16, 1>(b * 16) *= alpha;
              }
            }
          }

#pragma unroll
          for (int dc = 0; dc < 8; ++dc) {
            esimd::simd<bf16, 256> Vb = esimd::slm_block_load<bf16, 256>(
                kVVnniOff + static_cast<uint32_t>(sub * 8 + dc) * 512u);
            O_reg[dc] = xmx::dpas<8, 8, float, float, bf16, bf16>(O_reg[dc], Vb, P_bf16);
          }
        }
        esimd::barrier();
      }

      // 4. Normalize and store output [rows, q_heads, 128] bf16
#pragma unroll
      for (int b = 0; b < kBQ; ++b) {
        if (b >= n_r) continue;
        const float lv = l_cur[b];
        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        bf16 *optr = out_bf16 + (static_cast<size_t>(r0 + b) * q_heads + qh) * 128;
#pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
          esimd::block_store<bf16, 16>(optr + dc * 16,
                                       esimd::convert<bf16>(O_reg[dc].select<16, 1>(b * 16).read() * inv_l));
        }
      }
    });
  });
}

}  // namespace

sycl::event k_nope_gqa_prefill(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                               const AttnSplitScratch &sc, bf16 *out_bf16,
                               int slot, int pos0, int rows, int max_ctx,
                               int q_heads, int kv_heads, int head_dim, int kv_mode,
                               const int32_t *pos0_dev, bool use_xmx) {
  if (use_xmx && !pos0_dev && rows >= 8 && head_dim == 128 && q_heads == kv_heads * 16) {
    return (kv_mode == 1)
               ? launch_nope_gqa_xmx_prefill<1>(q, qkv_f32, kv, out_bf16, slot, pos0, rows, max_ctx, q_heads, kv_heads)
               : launch_nope_gqa_xmx_prefill<0>(q, qkv_f32, kv, out_bf16, slot, pos0, rows, max_ctx, q_heads, kv_heads);
  }
  int ns = 1;
  if (rows <= 4 && sc.part_o && rows <= sc.max_rows) {
    const int seq_est = (pos0_dev ? max_ctx : (pos0 + rows));
    if (pos0_dev) {
      ns = std::min(sc.max_splits, 32);
    } else if (seq_est > 256) {
      ns = std::clamp((seq_est + 255) / 256, 2, sc.max_splits);
    }
  }
  return launch_nope_gqa_split(q, qkv_f32, kv, sc, out_bf16, nullptr, nullptr,
                               slot, pos0, pos0_dev, rows, ns, max_ctx,
                               q_heads, kv_heads, head_dim, kv_mode);
}

sycl::event k_nope_gqa_batch(sycl::queue &q, const float *qkv_f32, const KvLayerBuf &kv,
                             const AttnSplitScratch &sc, bf16 *out_bf16,
                             const int32_t *slot_ids, const int32_t *slot_pos,
                             int n_slots, int max_seq_hint, int max_ctx,
                             int q_heads, int kv_heads, int head_dim, int kv_mode) {
  int ns = 1;
  if (sc.part_o && n_slots <= sc.max_rows && max_seq_hint > 256) {
    ns = std::clamp((max_seq_hint + 255) / 256, 2, sc.max_splits);
  }
  return launch_nope_gqa_split(q, qkv_f32, kv, sc, out_bf16, slot_ids, slot_pos,
                               0, 0, nullptr, n_slots, ns, max_ctx,
                               q_heads, kv_heads, head_dim, kv_mode);
}

}  // namespace xenithium::arch::nemotron_h
