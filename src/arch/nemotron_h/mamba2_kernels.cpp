#include "mamba2_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::nemotron_h {

namespace esimd = sycl::ext::intel::esimd;

sycl::event k_embed_q8_0(sycl::queue &q, const uint8_t *emb_q8, const int32_t *ids,
                         bf16 *out, int rows, int hidden) {
  const int nb = hidden / 32;
  const size_t row_bytes = static_cast<size_t>(nb) * 34;
  constexpr int kWG = 256;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int id = ids[r];
      const uint8_t *src = emb_q8 + static_cast<size_t>(id) * row_bytes;
      bf16 *dst = out + static_cast<size_t>(r) * hidden;
      for (int idx = tid; idx < hidden; idx += kWG) {
        const int b = idx >> 5;
        const int j = idx & 31;
        const uint8_t *blk = src + static_cast<size_t>(b) * 34;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
        const float d = static_cast<float>(sycl::bit_cast<sycl::half>(d_bits));
        const int8_t qv = static_cast<int8_t>(blk[2 + j]);
        dst[idx] = bf16(d * static_cast<float>(qv));
      }
    });
  });
}

class RmsNorm2688EsimdK;
class AddRmsNorm2688EsimdK;

sycl::event k_rmsnorm_bf16(sycl::queue &q, const bf16 *x, const bf16 *w, bf16 *out,
                           int rows, int hidden, float eps) {
  // Fast 1-pass register-cached ESIMD path for Cascade 3 hidden=2688 (8 threads x 336 elems = 2688 exact!)
  if (hidden == 2688 && rows >= 1 && rows <= 32) {
    constexpr int kWG = 8;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<RmsNorm2688EsimdK>(
          sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kWG * sizeof(float)>();
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int off = tid * 336;
            const bf16 *xr = x + static_cast<size_t>(r) * 2688 + off;
            const bf16 *wr = w + off;
            bf16 *yr = out + static_cast<size_t>(r) * 2688 + off;

            esimd::simd<float, 128> f0 = esimd::convert<float>(esimd::block_load<bf16, 128>(xr + 0));
            esimd::simd<float, 128> f1 = esimd::convert<float>(esimd::block_load<bf16, 128>(xr + 128));
            esimd::simd<float, 64> f2 = esimd::convert<float>(esimd::block_load<bf16, 64>(xr + 256));
            esimd::simd<float, 16> f3 = esimd::convert<float>(esimd::block_load<bf16, 16>(xr + 320));

            const float s2 = esimd::reduce<float>(f0 * f0 + f1 * f1, std::plus<>()) +
                             esimd::reduce<float>(f2 * f2, std::plus<>()) +
                             esimd::reduce<float>(f3 * f3, std::plus<>());
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                         esimd::simd<float, 1>(s2));
            esimd::barrier();
            const float tot = esimd::reduce<float>(esimd::slm_block_load<float, 8>(0), std::plus<>());
            const float inv = esimd::rsqrt(tot * (1.0f / 2688.0f) + eps);

            esimd::block_store<bf16, 128>(yr + 0, esimd::convert<bf16>(f0 * inv * esimd::convert<float>(esimd::block_load<bf16, 128>(wr + 0))));
            esimd::block_store<bf16, 128>(yr + 128, esimd::convert<bf16>(f1 * inv * esimd::convert<float>(esimd::block_load<bf16, 128>(wr + 128))));
            esimd::block_store<bf16, 64>(yr + 256, esimd::convert<bf16>(f2 * inv * esimd::convert<float>(esimd::block_load<bf16, 64>(wr + 256))));
            esimd::block_store<bf16, 16>(yr + 320, esimd::convert<bf16>(f3 * inv * esimd::convert<float>(esimd::block_load<bf16, 16>(wr + 320))));
          });
    });
  }
  constexpr int kWG = 256;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const bf16 *xr = x + static_cast<size_t>(r) * hidden;
      bf16 *yr = out + static_cast<size_t>(r) * hidden;

      float s2 = 0.0f;
      for (int i = tid; i < hidden; i += kWG) {
        const float v = static_cast<float>(xr[i]);
        s2 += v * v;
      }
      sm[tid] = s2;
      sycl::group_barrier(it.get_group());
      for (int s = kWG / 2; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        sycl::group_barrier(it.get_group());
      }
      const float inv = sycl::rsqrt(sm[0] / static_cast<float>(hidden) + eps);
      for (int i = tid; i < hidden; i += kWG) {
        yr[i] = bf16(static_cast<float>(xr[i]) * inv * static_cast<float>(w[i]));
      }
    });
  });
}

sycl::event k_add_rmsnorm_bf16(sycl::queue &q, bf16 *h_inout, const float *delta_f32,
                               const bf16 *w, bf16 *norm_out,
                               int rows, int hidden, float eps) {
  if (hidden == 2688 && rows >= 1 && rows <= 32) {
    constexpr int kWG = 8;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<AddRmsNorm2688EsimdK>(
          sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kWG * sizeof(float)>();
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int off = tid * 336;
            bf16 *hr = h_inout + static_cast<size_t>(r) * 2688 + off;
            const float *dr = delta_f32 + static_cast<size_t>(r) * 2688 + off;
            const bf16 *wr = w + off;
            bf16 *yr = norm_out + static_cast<size_t>(r) * 2688 + off;

            esimd::simd<bf16, 128> h0 = esimd::convert<bf16>(esimd::convert<float>(esimd::block_load<bf16, 128>(hr + 0)) + esimd::block_load<float, 128>(dr + 0));
            esimd::simd<bf16, 128> h1 = esimd::convert<bf16>(esimd::convert<float>(esimd::block_load<bf16, 128>(hr + 128)) + esimd::block_load<float, 128>(dr + 128));
            esimd::simd<bf16, 64> h2 = esimd::convert<bf16>(esimd::convert<float>(esimd::block_load<bf16, 64>(hr + 256)) + esimd::block_load<float, 64>(dr + 256));
            esimd::simd<bf16, 16> h3 = esimd::convert<bf16>(esimd::convert<float>(esimd::block_load<bf16, 16>(hr + 320)) + esimd::block_load<float, 16>(dr + 320));

            esimd::block_store<bf16, 128>(hr + 0, h0);
            esimd::block_store<bf16, 128>(hr + 128, h1);
            esimd::block_store<bf16, 64>(hr + 256, h2);
            esimd::block_store<bf16, 16>(hr + 320, h3);

            esimd::simd<float, 128> f0 = esimd::convert<float>(h0);
            esimd::simd<float, 128> f1 = esimd::convert<float>(h1);
            esimd::simd<float, 64> f2 = esimd::convert<float>(h2);
            esimd::simd<float, 16> f3 = esimd::convert<float>(h3);

            const float s2 = esimd::reduce<float>(f0 * f0 + f1 * f1, std::plus<>()) +
                             esimd::reduce<float>(f2 * f2, std::plus<>()) +
                             esimd::reduce<float>(f3 * f3, std::plus<>());
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                         esimd::simd<float, 1>(s2));
            esimd::barrier();
            const float tot = esimd::reduce<float>(esimd::slm_block_load<float, 8>(0), std::plus<>());
            const float inv = esimd::rsqrt(tot * (1.0f / 2688.0f) + eps);

            esimd::block_store<bf16, 128>(yr + 0, esimd::convert<bf16>(f0 * inv * esimd::convert<float>(esimd::block_load<bf16, 128>(wr + 0))));
            esimd::block_store<bf16, 128>(yr + 128, esimd::convert<bf16>(f1 * inv * esimd::convert<float>(esimd::block_load<bf16, 128>(wr + 128))));
            esimd::block_store<bf16, 64>(yr + 256, esimd::convert<bf16>(f2 * inv * esimd::convert<float>(esimd::block_load<bf16, 64>(wr + 256))));
            esimd::block_store<bf16, 16>(yr + 320, esimd::convert<bf16>(f3 * inv * esimd::convert<float>(esimd::block_load<bf16, 16>(wr + 320))));
          });
    });
  }
  k_add_residual_f32(q, h_inout, delta_f32, static_cast<int64_t>(rows) * hidden);
  return k_rmsnorm_bf16(q, h_inout, w, norm_out, rows, hidden, eps);
}

sycl::event k_add_residual_f32(sycl::queue &q, bf16 *dst, const float *add_f32, int64_t n) {
  constexpr size_t kWG = 256;
  const size_t gsize = ((static_cast<size_t>(n) + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const int64_t i = static_cast<int64_t>(it.get_global_linear_id());
      if (i < n) dst[i] = bf16(static_cast<float>(dst[i]) + add_f32[i]);
    });
  });
}

sycl::event k_add_moe_residual(sycl::queue &q, bf16 *dst, const bf16 *routed_bf16,
                               const float *shared_f32, int64_t n) {
  constexpr size_t kWG = 256;
  const size_t gsize = ((static_cast<size_t>(n) + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const int64_t i = static_cast<int64_t>(it.get_global_linear_id());
      if (i < n) {
        dst[i] = bf16(static_cast<float>(dst[i]) + static_cast<float>(routed_bf16[i]) + shared_f32[i]);
      }
    });
  });
}

sycl::event k_relu2_f32_to_bf16(sycl::queue &q, const float *in, bf16 *out, int64_t n) {
  constexpr size_t kWG = 256;
  const size_t gsize = ((static_cast<size_t>(n) + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const int64_t i = static_cast<int64_t>(it.get_global_linear_id());
      if (i < n) {
        const float v = in[i];
        out[i] = bf16(v > 0.0f ? (v * v) : 0.0f);
      }
    });
  });
}

class Bf16GemmF32Esimd1K;
class Bf16GemmF32Esimd4K;

sycl::event k_bf16_gemm_f32(sycl::queue &q, const bf16 *x, const bf16 *w, float *y, int M, int N, int K) {
  // Ultra-fast ESIMD router GEMM: 128 WGs x 16 threads = 2,048 threads (100% B70 saturation!),
  // 128-byte coalesced BF16 block loads, zero register spills (4 named accumulators per WG).
  if (M == 1 && (K % 64) == 0 && N > 0) {
    constexpr int kWG = 16;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Bf16GemmF32Esimd1K>(
          sycl::nd_range<1>(static_cast<size_t>(N) * kWG, kWG),
          [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kWG * sizeof(float)>();
            const int c = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const bf16 *wr = w + static_cast<size_t>(c) * K;
            esimd::simd<float, 64> acc(0.0f);
            for (int k = tid * 64; k < K; k += kWG * 64) {
              esimd::simd<float, 64> wv = esimd::convert<float>(esimd::block_load<bf16, 64>(wr + k));
              esimd::simd<float, 64> xv = esimd::convert<float>(esimd::block_load<bf16, 64>(x + k));
              acc += xv * wv;
            }
            const float part = esimd::reduce<float>(acc, std::plus<>());
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                         esimd::simd<float, 1>(part));
            esimd::barrier();
            if (tid == 0) {
              y[c] = esimd::reduce<float>(esimd::slm_block_load<float, 16>(0), std::plus<>());
            }
          });
    });
  }
  if (M >= 2 && M <= 32 && (K % 64) == 0 && N > 0) {
    constexpr int kWG = 16;
    const int n_rg = (M + 3) / 4;
    return q.submit([&](sycl::handler &h) {
      h.parallel_for<Bf16GemmF32Esimd4K>(
          sycl::nd_range<2>({static_cast<size_t>(n_rg), static_cast<size_t>(N) * kWG}, {1, kWG}),
          [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
            esimd::slm_init<kWG * 4 * sizeof(float)>();
            const int rg = static_cast<int>(it.get_group(0));
            const int c = static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));
            const int r0 = rg * 4;
            const int r1 = (r0 + 1 < M) ? (r0 + 1) : r0;
            const int r2 = (r0 + 2 < M) ? (r0 + 2) : r0;
            const int r3 = (r0 + 3 < M) ? (r0 + 3) : r0;
            const bf16 *wr = w + static_cast<size_t>(c) * K;
            const bf16 *x0 = x + static_cast<size_t>(r0) * K;
            const bf16 *x1 = x + static_cast<size_t>(r1) * K;
            const bf16 *x2 = x + static_cast<size_t>(r2) * K;
            const bf16 *x3 = x + static_cast<size_t>(r3) * K;
            esimd::simd<float, 64> a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f);
            for (int k = tid * 64; k < K; k += kWG * 64) {
              esimd::simd<float, 64> wv = esimd::convert<float>(esimd::block_load<bf16, 64>(wr + k));
              a0 += esimd::convert<float>(esimd::block_load<bf16, 64>(x0 + k)) * wv;
              a1 += esimd::convert<float>(esimd::block_load<bf16, 64>(x1 + k)) * wv;
              a2 += esimd::convert<float>(esimd::block_load<bf16, 64>(x2 + k)) * wv;
              a3 += esimd::convert<float>(esimd::block_load<bf16, 64>(x3 + k)) * wv;
            }
            esimd::simd<float, 4> p;
            p[0] = esimd::reduce<float>(a0, std::plus<>());
            p[1] = esimd::reduce<float>(a1, std::plus<>());
            p[2] = esimd::reduce<float>(a2, std::plus<>());
            p[3] = esimd::reduce<float>(a3, std::plus<>());
            esimd::slm_block_store<float, 4>(static_cast<uint32_t>(tid * 16), p);
            esimd::barrier();
            if (tid == 0) {
              esimd::simd<float, 4> tot = esimd::slm_block_load<float, 4>(0);
#pragma unroll
              for (int t = 1; t < kWG; ++t) {
                tot += esimd::slm_block_load<float, 4>(static_cast<uint32_t>(t * 16));
              }
              y[static_cast<size_t>(r0) * N + c] = tot[0];
              if (r0 + 1 < M) y[static_cast<size_t>(r0 + 1) * N + c] = tot[1];
              if (r0 + 2 < M) y[static_cast<size_t>(r0 + 2) * N + c] = tot[2];
              if (r0 + 3 < M) y[static_cast<size_t>(r0 + 3) * N + c] = tot[3];
            }
          });
    });
  }
  constexpr int kSgPerWg = 8;
  constexpr int kWG = kSgPerWg * 16;
  const size_t total_sg = static_cast<size_t>(M) * N;
  const size_t n_wgs = (total_sg + kSgPerWg - 1) / kSgPerWg;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(n_wgs * kWG, kWG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          auto sg = it.get_sub_group();
          const size_t gid = static_cast<size_t>(it.get_group(0)) * kSgPerWg + sg.get_group_linear_id();
          if (gid >= total_sg) return;
          const int r = static_cast<int>(gid / N);
          const int c = static_cast<int>(gid % N);
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const bf16 *xr = x + static_cast<size_t>(r) * K;
          const bf16 *wr = w + static_cast<size_t>(c) * K;
          float acc = 0.0f;
          for (int k = lane; k < K; k += 16) {
            acc += static_cast<float>(xr[k]) * static_cast<float>(wr[k]);
          }
          const float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
          if (lane == 0) y[gid] = tot;
        });
  });
}

sycl::event k_mamba2_conv1d_silu_prefill(sycl::queue &q, const float *in_proj_f32,
                                         const bf16 *conv_w, const bf16 *conv_b,
                                         bf16 *conv_state, float *xbc_act_f32,
                                         int rows, int d_inner, int conv_dim, int in_proj_dim) {
  constexpr size_t kWG = 256;
  const size_t gsize = ((static_cast<size_t>(conv_dim) + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const int c = static_cast<int>(it.get_global_linear_id());
      if (c >= conv_dim) return;
      const float w0 = static_cast<float>(conv_w[c * 4 + 0]);
      const float w1 = static_cast<float>(conv_w[c * 4 + 1]);
      const float w2 = static_cast<float>(conv_w[c * 4 + 2]);
      const float w3 = static_cast<float>(conv_w[c * 4 + 3]);
      const float bias = conv_b ? static_cast<float>(conv_b[c]) : 0.0f;
      float s0 = static_cast<float>(conv_state[0 * conv_dim + c]);
      float s1 = static_cast<float>(conv_state[1 * conv_dim + c]);
      float s2 = static_cast<float>(conv_state[2 * conv_dim + c]);
      for (int t = 0; t < rows; ++t) {
        const float cur = static_cast<float>(bf16(in_proj_f32[static_cast<size_t>(t) * in_proj_dim + d_inner + c]));
        const float u = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur + bias;
        const float act = u / (1.0f + sycl::exp(-u));
        xbc_act_f32[static_cast<size_t>(t) * conv_dim + c] = act;
        s0 = s1;
        s1 = s2;
        s2 = cur;
      }
      conv_state[0 * conv_dim + c] = bf16(s0);
      conv_state[1 * conv_dim + c] = bf16(s1);
      conv_state[2 * conv_dim + c] = bf16(s2);
    });
  });
}

sycl::event k_mamba2_conv1d_silu_batch(sycl::queue &q, const float *in_proj_f32,
                                       const bf16 *conv_w, const bf16 *conv_b,
                                       bf16 *conv_states_base, const int32_t *slot_ids,
                                       float *xbc_act_f32,
                                       int n_slots, int d_inner, int conv_dim, int in_proj_dim) {
  constexpr size_t kWG = 256;
  const size_t total = static_cast<size_t>(n_slots) * conv_dim;
  const size_t gsize = ((total + kWG - 1) / kWG) * kWG;
  const size_t slot_stride = static_cast<size_t>(3) * conv_dim;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const size_t gid = it.get_global_linear_id();
      if (gid >= total) return;
      const int bi = static_cast<int>(gid / conv_dim);
      const int c = static_cast<int>(gid % conv_dim);
      const int sl = slot_ids[bi];
      bf16 *st = conv_states_base + static_cast<size_t>(sl) * slot_stride;
      const float s0 = static_cast<float>(st[0 * conv_dim + c]);
      const float s1 = static_cast<float>(st[1 * conv_dim + c]);
      const float s2 = static_cast<float>(st[2 * conv_dim + c]);
      const float cur = static_cast<float>(bf16(in_proj_f32[static_cast<size_t>(bi) * in_proj_dim + d_inner + c]));
      const float w0 = static_cast<float>(conv_w[c * 4 + 0]);
      const float w1 = static_cast<float>(conv_w[c * 4 + 1]);
      const float w2 = static_cast<float>(conv_w[c * 4 + 2]);
      const float w3 = static_cast<float>(conv_w[c * 4 + 3]);
      const float bias = conv_b ? static_cast<float>(conv_b[c]) : 0.0f;
      const float u = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur + bias;
      xbc_act_f32[static_cast<size_t>(bi) * conv_dim + c] = u / (1.0f + sycl::exp(-u));
      st[0 * conv_dim + c] = bf16(s1);
      st[1 * conv_dim + c] = bf16(s2);
      st[2 * conv_dim + c] = bf16(cur);
    });
  });
}

// Register-resident FP32-state ESIMD Mamba-2 SSM for single-slot prefill (T tokens, d_state == 128).
// Each ESIMD thread owns one (head, d) -> 64*64 = 4,096 threads = 100% GPU occupancy!
sycl::event k_mamba2_ssm_esimd_prefill(sycl::queue &q, const float *in_proj_f32,
                                       const float *xbc_act_f32,
                                       const float *A_neg, const float *D_vec, const float *dt_bias,
                                       float *ssm_state, float *y_f32,
                                       int rows, int n_heads, int head_dim, int d_state,
                                       int n_groups, int in_proj_dim, float dt_min) {
  if (d_state != 128) throw std::invalid_argument("k_mamba2_ssm_esimd_prefill requires d_state == 128");
  const int d_inner = n_heads * head_dim;
  const int conv_dim = d_inner + 2 * n_groups * d_state;
  const int heads_per_group = n_heads / n_groups;
  const int dt_col0 = d_inner + conv_dim;
  const size_t total = static_cast<size_t>(n_heads) * head_dim;  // 4096
  constexpr size_t kWG = 16;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(total, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int idx = static_cast<int>(it.get_global_linear_id());
          const int hd = idx / head_dim;
          const int g = hd / heads_per_group;

          const float a_val = A_neg[hd];
          const float d_val = D_vec[hd];
          const float dtb = dt_bias[hd];
          float *st_ptr = ssm_state + static_cast<size_t>(idx) * 128;

          esimd::simd<float, 32> s0 = esimd::block_load<float, 32>(st_ptr + 0);
          esimd::simd<float, 32> s1 = esimd::block_load<float, 32>(st_ptr + 32);
          esimd::simd<float, 32> s2 = esimd::block_load<float, 32>(st_ptr + 64);
          esimd::simd<float, 32> s3 = esimd::block_load<float, 32>(st_ptr + 96);

          for (int t = 0; t < rows; ++t) {
            const float dt_raw = in_proj_f32[static_cast<size_t>(t) * in_proj_dim + dt_col0 + hd];
            const float u_dt = dt_raw + dtb;
            float dt;
            if (u_dt > 20.0f) {
              dt = u_dt;
            } else if (u_dt < -4.0f) {
              const float e = (u_dt < -80.0f) ? 0.0f : esimd::exp(u_dt);
              dt = e * (1.0f - e * (0.5f - e * (1.0f / 3.0f)));
            } else {
              dt = esimd::log(1.0f + esimd::exp(u_dt));
            }
            if (dt < dt_min) dt = dt_min;
            const float log_dA = dt * a_val;
            float dA = (log_dA < -80.0f) ? 0.0f : esimd::exp(log_dA);
            if (dA > 1.0f) dA = 1.0f;

            const float *xbc = xbc_act_f32 + static_cast<size_t>(t) * conv_dim;
            const float x_hd = xbc[idx];
            const float dtx = dt * x_hd;
            const float *B_ptr = xbc + d_inner + static_cast<size_t>(g) * 128;
            const float *C_ptr = xbc + d_inner + static_cast<size_t>(n_groups + g) * 128;

            s0 = s0 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 0);
            s1 = s1 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 32);
            s2 = s2 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 64);
            s3 = s3 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 96);

            esimd::simd<float, 32> acc = s0 * esimd::block_load<float, 32>(C_ptr + 0)
                                       + s1 * esimd::block_load<float, 32>(C_ptr + 32)
                                       + s2 * esimd::block_load<float, 32>(C_ptr + 64)
                                       + s3 * esimd::block_load<float, 32>(C_ptr + 96);
            const float yv = esimd::reduce<float>(acc, std::plus<>()) + d_val * x_hd;
            y_f32[static_cast<size_t>(t) * d_inner + idx] = yv;
          }

          esimd::block_store<float, 32>(st_ptr + 0, s0);
          esimd::block_store<float, 32>(st_ptr + 32, s1);
          esimd::block_store<float, 32>(st_ptr + 64, s2);
          esimd::block_store<float, 32>(st_ptr + 96, s3);
        });
  });
}

sycl::event k_mamba2_ssm_esimd_batch(sycl::queue &q, const float *in_proj_f32,
                                     const float *xbc_act_f32,
                                     const float *A_neg, const float *D_vec, const float *dt_bias,
                                     float *ssm_states_base, const int32_t *slot_ids,
                                     float *y_f32,
                                     int n_slots, int n_heads, int head_dim, int d_state,
                                     int n_groups, int in_proj_dim, float dt_min) {
  if (d_state != 128) throw std::invalid_argument("k_mamba2_ssm_esimd_batch requires d_state == 128");
  const int d_inner = n_heads * head_dim;
  const int conv_dim = d_inner + 2 * n_groups * d_state;
  const int heads_per_group = n_heads / n_groups;
  const int dt_col0 = d_inner + conv_dim;
  const size_t slot_elems = static_cast<size_t>(d_inner) * 128;
  const size_t total = static_cast<size_t>(n_slots) * d_inner;
  constexpr size_t kWG = 16;

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(total, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const size_t gid = it.get_global_linear_id();
          const int bi = static_cast<int>(gid / d_inner);
          const int idx = static_cast<int>(gid % d_inner);
          const int sl = slot_ids[bi];
          const int hd = idx / head_dim;
          const int g = hd / heads_per_group;

          const float dt_raw = in_proj_f32[static_cast<size_t>(bi) * in_proj_dim + dt_col0 + hd];
          const float u_dt = dt_raw + dt_bias[hd];
          float dt;
          if (u_dt > 20.0f) {
            dt = u_dt;
          } else if (u_dt < -4.0f) {
            const float e = (u_dt < -80.0f) ? 0.0f : esimd::exp(u_dt);
            dt = e * (1.0f - e * (0.5f - e * (1.0f / 3.0f)));
          } else {
            dt = esimd::log(1.0f + esimd::exp(u_dt));
          }
          if (dt < dt_min) dt = dt_min;
          const float log_dA = dt * A_neg[hd];
          float dA = (log_dA < -80.0f) ? 0.0f : esimd::exp(log_dA);
          if (dA > 1.0f) dA = 1.0f;

          const float *xbc = xbc_act_f32 + static_cast<size_t>(bi) * conv_dim;
          const float x_hd = xbc[idx];
          const float dtx = dt * x_hd;
          const float *B_ptr = xbc + d_inner + static_cast<size_t>(g) * 128;
          const float *C_ptr = xbc + d_inner + static_cast<size_t>(n_groups + g) * 128;
          float *st_ptr = ssm_states_base + static_cast<size_t>(sl) * slot_elems + static_cast<size_t>(idx) * 128;

          esimd::simd<float, 32> s0 = esimd::block_load<float, 32>(st_ptr + 0) * dA + dtx * esimd::block_load<float, 32>(B_ptr + 0);
          esimd::simd<float, 32> s1 = esimd::block_load<float, 32>(st_ptr + 32) * dA + dtx * esimd::block_load<float, 32>(B_ptr + 32);
          esimd::simd<float, 32> s2 = esimd::block_load<float, 32>(st_ptr + 64) * dA + dtx * esimd::block_load<float, 32>(B_ptr + 64);
          esimd::simd<float, 32> s3 = esimd::block_load<float, 32>(st_ptr + 96) * dA + dtx * esimd::block_load<float, 32>(B_ptr + 96);

          esimd::block_store<float, 32>(st_ptr + 0, s0);
          esimd::block_store<float, 32>(st_ptr + 32, s1);
          esimd::block_store<float, 32>(st_ptr + 64, s2);
          esimd::block_store<float, 32>(st_ptr + 96, s3);

          esimd::simd<float, 32> acc = s0 * esimd::block_load<float, 32>(C_ptr + 0)
                                     + s1 * esimd::block_load<float, 32>(C_ptr + 32)
                                     + s2 * esimd::block_load<float, 32>(C_ptr + 64)
                                     + s3 * esimd::block_load<float, 32>(C_ptr + 96);
          y_f32[static_cast<size_t>(bi) * d_inner + idx] =
              esimd::reduce<float>(acc, std::plus<>()) + D_vec[hd] * x_hd;
        });
  });
}

sycl::event k_mamba2_gated_rmsnorm(sycl::queue &q, const float *y_f32, const float *in_proj_f32,
                                   const bf16 *norm_w, bf16 *out_bf16,
                                   int rows, int d_inner, int n_groups, int in_proj_dim, float eps) {
  const int group_size = d_inner / n_groups;  // 512
  constexpr int kWG = 256;
  const size_t n_wgs = static_cast<size_t>(rows) * n_groups;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> sm(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(n_wgs * kWG, kWG), [=](sycl::nd_item<1> it) {
      const int wg = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int r = wg / n_groups;
      const int g = wg % n_groups;
      const int base = g * group_size;
      const float *yr = y_f32 + static_cast<size_t>(r) * d_inner + base;
      const float *zr = in_proj_f32 + static_cast<size_t>(r) * in_proj_dim + base;
      const bf16 *wr = norm_w + base;
      bf16 *orow = out_bf16 + static_cast<size_t>(r) * d_inner + base;

      if (group_size == 2 * kWG) {
        // Fast path: 2 elements/thread cached in registers -> 50% fewer exp() & global reads!
        const int i0 = tid;
        const int i1 = tid + kWG;
        const float z0 = static_cast<float>(bf16(zr[i0]));
        const float z1 = static_cast<float>(bf16(zr[i1]));
        const float yg0 = yr[i0] * (z0 / (1.0f + sycl::exp(-z0)));
        const float yg1 = yr[i1] * (z1 / (1.0f + sycl::exp(-z1)));
        sm[tid] = yg0 * yg0 + yg1 * yg1;
        sycl::group_barrier(it.get_group());
        for (int s = kWG / 2; s > 0; s >>= 1) {
          if (tid < s) sm[tid] += sm[tid + s];
          sycl::group_barrier(it.get_group());
        }
        const float inv = sycl::rsqrt(sm[0] / static_cast<float>(group_size) + eps);
        orow[i0] = bf16((yg0 * inv) * static_cast<float>(wr[i0]));
        orow[i1] = bf16((yg1 * inv) * static_cast<float>(wr[i1]));
        return;
      }

      float s2 = 0.0f;
      for (int i = tid; i < group_size; i += kWG) {
        const float z = static_cast<float>(bf16(zr[i]));
        const float yg = yr[i] * (z / (1.0f + sycl::exp(-z)));
        s2 += yg * yg;
      }
      sm[tid] = s2;
      sycl::group_barrier(it.get_group());
      for (int s = kWG / 2; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        sycl::group_barrier(it.get_group());
      }
      const float inv = sycl::rsqrt(sm[0] / static_cast<float>(group_size) + eps);
      for (int i = tid; i < group_size; i += kWG) {
        const float z = static_cast<float>(bf16(zr[i]));
        const float yg = yr[i] * (z / (1.0f + sycl::exp(-z)));
        orow[i] = bf16((yg * inv) * static_cast<float>(wr[i]));
      }
    });
  });
}


sycl::event k_add_residual_bf16(sycl::queue &q, bf16 *dst, const bf16 *add_bf16, int64_t n) {
  const size_t wg = 256;
  const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
  return q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
    const int64_t idx = static_cast<int64_t>(it.get_global_id(0));
    if (idx < n) dst[idx] = bf16(static_cast<float>(dst[idx]) + static_cast<float>(add_bf16[idx]));
  });
}

sycl::event k_sum_routed_shared_f32(sycl::queue &q, const bf16 *routed_bf16,
                                    const float *shared_f32, float *out_f32, int64_t n) {
  constexpr size_t kWG = 256;
  const size_t gsize = ((static_cast<size_t>(n) + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const int64_t i = static_cast<int64_t>(it.get_global_linear_id());
      if (i < n) out_f32[i] = static_cast<float>(routed_bf16[i]) + shared_f32[i];
    });
  });
}

sycl::event k_mamba2_conv1d_silu_spec(sycl::queue &q, const float *in_proj_f32,
                                      const bf16 *conv_w, const bf16 *conv_b,
                                      const bf16 *conv_state, bf16 *conv_ver_log,
                                      float *xbc_act_f32,
                                      int rows, int d_inner, int conv_dim, int in_proj_dim) {
  constexpr size_t kWG = 256;
  const size_t gsize = ((static_cast<size_t>(conv_dim) + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(gsize, kWG), [=](sycl::nd_item<1> it) {
      const int c = static_cast<int>(it.get_global_linear_id());
      if (c >= conv_dim) return;
      const float w0 = static_cast<float>(conv_w[c * 4 + 0]);
      const float w1 = static_cast<float>(conv_w[c * 4 + 1]);
      const float w2 = static_cast<float>(conv_w[c * 4 + 2]);
      const float w3 = static_cast<float>(conv_w[c * 4 + 3]);
      const float bias = conv_b ? static_cast<float>(conv_b[c]) : 0.0f;
      float s0 = static_cast<float>(conv_state[0 * conv_dim + c]);
      float s1 = static_cast<float>(conv_state[1 * conv_dim + c]);
      float s2 = static_cast<float>(conv_state[2 * conv_dim + c]);
      for (int t = 0; t < rows; ++t) {
        const bf16 cur_b = bf16(in_proj_f32[static_cast<size_t>(t) * in_proj_dim + d_inner + c]);
        conv_ver_log[static_cast<size_t>(t) * conv_dim + c] = cur_b;
        const float cur = static_cast<float>(cur_b);
        const float u = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur + bias;
        xbc_act_f32[static_cast<size_t>(t) * conv_dim + c] = u / (1.0f + sycl::exp(-u));
        s0 = s1;
        s1 = s2;
        s2 = cur;
      }
    });
  });
}

sycl::event k_mamba2_ssm_esimd_spec(sycl::queue &q, const float *in_proj_f32,
                                    const float *xbc_act_f32,
                                    const float *A_neg, const float *D_vec, const float *dt_bias,
                                    const float *ssm_state,
                                    float *dt_ver_log, float *xbc_ver_log, float *y_f32,
                                    int rows, int n_heads, int head_dim, int d_state,
                                    int n_groups, int in_proj_dim, float dt_min) {
  if (d_state != 128) throw std::invalid_argument("k_mamba2_ssm_esimd_spec requires d_state == 128");
  const int d_inner = n_heads * head_dim;
  const int conv_dim = d_inner + 2 * n_groups * d_state;
  const int heads_per_group = n_heads / n_groups;
  const int dt_col0 = d_inner + conv_dim;
  const size_t total = static_cast<size_t>(n_heads) * head_dim;
  constexpr size_t kWG = 16;

  // Save xbc_act into per-layer verify log only if caller passed a distinct buffer.
  // Pass xbc_ver_log == nullptr when xbc_act_f32 is already that layer's persistent mamba_xbc_ver buffer.
  if (xbc_ver_log != nullptr) {
    const size_t n_cp = static_cast<size_t>(rows) * conv_dim;
    constexpr size_t kCpWG = 256;
    const size_t g_cp = ((n_cp + kCpWG - 1) / kCpWG) * kCpWG;
    q.parallel_for(sycl::nd_range<1>(g_cp, kCpWG), [=](sycl::nd_item<1> it) {
      const size_t i = it.get_global_linear_id();
      if (i < n_cp) xbc_ver_log[i] = xbc_act_f32[i];
    });
  }

  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(total, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int idx = static_cast<int>(it.get_global_linear_id());
          const int hd = idx / head_dim;
          const int d_in_h = idx % head_dim;
          const int g = hd / heads_per_group;

          const float a_val = A_neg[hd];
          const float d_val = D_vec[hd];
          const float dtb = dt_bias[hd];
          const float *st_ptr = ssm_state + static_cast<size_t>(idx) * 128;

          esimd::simd<float, 32> s0 = esimd::block_load<float, 32>(st_ptr + 0);
          esimd::simd<float, 32> s1 = esimd::block_load<float, 32>(st_ptr + 32);
          esimd::simd<float, 32> s2 = esimd::block_load<float, 32>(st_ptr + 64);
          esimd::simd<float, 32> s3 = esimd::block_load<float, 32>(st_ptr + 96);

          for (int t = 0; t < rows; ++t) {
            const float dt_raw = in_proj_f32[static_cast<size_t>(t) * in_proj_dim + dt_col0 + hd];
            const float u_dt = dt_raw + dtb;
            float dt;
            if (u_dt > 20.0f) {
              dt = u_dt;
            } else if (u_dt < -4.0f) {
              const float e = (u_dt < -80.0f) ? 0.0f : esimd::exp(u_dt);
              dt = e * (1.0f - e * (0.5f - e * (1.0f / 3.0f)));
            } else {
              dt = esimd::log(1.0f + esimd::exp(u_dt));
            }
            if (dt < dt_min) dt = dt_min;
            if (d_in_h == 0) dt_ver_log[static_cast<size_t>(t) * n_heads + hd] = dt;
            const float log_dA = dt * a_val;
            float dA = (log_dA < -80.0f) ? 0.0f : esimd::exp(log_dA);
            if (dA > 1.0f) dA = 1.0f;

            const float *xbc = xbc_act_f32 + static_cast<size_t>(t) * conv_dim;
            const float x_hd = xbc[idx];
            const float dtx = dt * x_hd;
            const float *B_ptr = xbc + d_inner + static_cast<size_t>(g) * 128;
            const float *C_ptr = xbc + d_inner + static_cast<size_t>(n_groups + g) * 128;

            s0 = s0 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 0);
            s1 = s1 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 32);
            s2 = s2 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 64);
            s3 = s3 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 96);

            esimd::simd<float, 32> acc = s0 * esimd::block_load<float, 32>(C_ptr + 0)
                                       + s1 * esimd::block_load<float, 32>(C_ptr + 32)
                                       + s2 * esimd::block_load<float, 32>(C_ptr + 64)
                                       + s3 * esimd::block_load<float, 32>(C_ptr + 96);
            y_f32[static_cast<size_t>(t) * d_inner + idx] =
                esimd::reduce<float>(acc, std::plus<>()) + d_val * x_hd;
          }
        });
  });
}

sycl::event k_mamba2_commit_spec(sycl::queue &q,
                                 const bf16 *conv_ver_log, const float *dt_ver_log,
                                 const float *xbc_ver_log, const float *A_neg,
                                 bf16 *conv_state, float *ssm_state,
                                 int keep, int n_heads, int head_dim, int d_state, int n_groups) {
  if (d_state != 128) throw std::invalid_argument("k_mamba2_commit_spec requires d_state == 128");
  const int d_inner = n_heads * head_dim;
  const int conv_dim = d_inner + 2 * n_groups * d_state;
  const int heads_per_group = n_heads / n_groups;

  // 1. Advance conv_state by exact `keep` tokens
  constexpr size_t kCWG = 256;
  const size_t cg = ((static_cast<size_t>(conv_dim) + kCWG - 1) / kCWG) * kCWG;
  q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(cg, kCWG), [=](sycl::nd_item<1> it) {
      const int c = static_cast<int>(it.get_global_linear_id());
      if (c >= conv_dim) return;
      bf16 s0 = conv_state[0 * conv_dim + c];
      bf16 s1 = conv_state[1 * conv_dim + c];
      bf16 s2 = conv_state[2 * conv_dim + c];
      for (int t = 0; t < keep; ++t) {
        s0 = s1;
        s1 = s2;
        s2 = conv_ver_log[static_cast<size_t>(t) * conv_dim + c];
      }
      conv_state[0 * conv_dim + c] = s0;
      conv_state[1 * conv_dim + c] = s1;
      conv_state[2 * conv_dim + c] = s2;
    });
  });

  // 2. Advance FP32 ssm_state by exact `keep` tokens in registers (bit-exact!)
  const size_t total = static_cast<size_t>(n_heads) * head_dim;
  constexpr size_t kWG = 16;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(total, kWG),
        [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
          const int idx = static_cast<int>(it.get_global_linear_id());
          const int hd = idx / head_dim;
          const int g = hd / heads_per_group;
          const float a_val = A_neg[hd];
          float *st_ptr = ssm_state + static_cast<size_t>(idx) * 128;

          esimd::simd<float, 32> s0 = esimd::block_load<float, 32>(st_ptr + 0);
          esimd::simd<float, 32> s1 = esimd::block_load<float, 32>(st_ptr + 32);
          esimd::simd<float, 32> s2 = esimd::block_load<float, 32>(st_ptr + 64);
          esimd::simd<float, 32> s3 = esimd::block_load<float, 32>(st_ptr + 96);

          for (int t = 0; t < keep; ++t) {
            const float dt = dt_ver_log[static_cast<size_t>(t) * n_heads + hd];
            const float log_dA = dt * a_val;
            float dA = (log_dA < -80.0f) ? 0.0f : esimd::exp(log_dA);
            if (dA > 1.0f) dA = 1.0f;
            const float *xbc = xbc_ver_log + static_cast<size_t>(t) * conv_dim;
            const float dtx = dt * xbc[idx];
            const float *B_ptr = xbc + d_inner + static_cast<size_t>(g) * 128;
            s0 = s0 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 0);
            s1 = s1 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 32);
            s2 = s2 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 64);
            s3 = s3 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 96);
          }

          esimd::block_store<float, 32>(st_ptr + 0, s0);
          esimd::block_store<float, 32>(st_ptr + 32, s1);
          esimd::block_store<float, 32>(st_ptr + 64, s2);
          esimd::block_store<float, 32>(st_ptr + 96, s3);
        });
  });
}

struct MambaCommitAllArgs {
  const float *const *d_dt_ver;
  const float *const *d_xbc_ver;
  const float *const *d_A_neg;
  float *const *d_ssm_st;
  size_t ssm_slot_elems;
  size_t xbc_ver_slot;
  size_t dt_ver_slot;
  int n_mamba;
  int slot;
  int keep;
  int n_heads;
  int head_dim;
  int d_inner;
  int conv_dim;
  int heads_per_group;
};

class MambaCommitAllConvK;
class MambaCommitAllSsmK;

sycl::event k_mamba2_commit_all_layers(sycl::queue &q,
                                       const bf16 *const *d_conv_ver, const float *const *d_dt_ver,
                                       const float *const *d_xbc_ver, const float *const *d_A_neg,
                                       bf16 *const *d_conv_st, float *const *d_ssm_st,
                                       int n_mamba, int slot, int keep,
                                       size_t conv_slot_elems, size_t ssm_slot_elems,
                                       size_t conv_ver_slot, size_t dt_ver_slot, size_t xbc_ver_slot,
                                       int n_heads, int head_dim, int d_state, int n_groups) {
  if (d_state != 128) throw std::invalid_argument("k_mamba2_commit_all_layers requires d_state == 128");
  const int d_inner = n_heads * head_dim;
  const int conv_dim = d_inner + 2 * n_groups * d_state;
  const int heads_per_group = n_heads / n_groups;

  // 1. Batched conv_state advance across all n_mamba layers in 1 2D launch (zero integer divide/mod!)
  constexpr size_t kCWG = 256;
  const size_t cg = ((static_cast<size_t>(conv_dim) + kCWG - 1) / kCWG) * kCWG;
  q.submit([&](sycl::handler &h) {
    h.parallel_for<MambaCommitAllConvK>(
        sycl::nd_range<2>({static_cast<size_t>(n_mamba), cg}, {1, kCWG}),
        [=](sycl::nd_item<2> it) {
      const int m = static_cast<int>(it.get_group(0));
      const int c = static_cast<int>(it.get_global_id(1));
      if (c >= conv_dim) return;
      bf16 *conv_state = d_conv_st[m] + static_cast<size_t>(slot) * conv_slot_elems;
      const bf16 *conv_ver_log = d_conv_ver[m] + static_cast<size_t>(slot) * conv_ver_slot;
      bf16 s0 = conv_state[0 * conv_dim + c];
      bf16 s1 = conv_state[1 * conv_dim + c];
      bf16 s2 = conv_state[2 * conv_dim + c];
      for (int t = 0; t < keep; ++t) {
        s0 = s1;
        s1 = s2;
        s2 = conv_ver_log[static_cast<size_t>(t) * conv_dim + c];
      }
      conv_state[0 * conv_dim + c] = s0;
      conv_state[1 * conv_dim + c] = s1;
      conv_state[2 * conv_dim + c] = s2;
    });
  });

  // 2. Batched FP32 ssm_state advance across all n_mamba layers in 1 ESIMD launch (94,208 threads!)
  MambaCommitAllArgs a{d_dt_ver, d_xbc_ver, d_A_neg, d_ssm_st,
                       ssm_slot_elems, xbc_ver_slot, dt_ver_slot,
                       n_mamba, slot, keep, n_heads, head_dim, d_inner, conv_dim, heads_per_group};
  constexpr size_t kWG = 16;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for<MambaCommitAllSsmK>(
        sycl::nd_range<2>({static_cast<size_t>(n_mamba), static_cast<size_t>(d_inner)}, {1, kWG}),
        [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
          const int m = static_cast<int>(it.get_group(0));
          const int idx = static_cast<int>(it.get_global_id(1));
          const int hd = idx / a.head_dim;
          const int g = hd / a.heads_per_group;

          const float a_val = a.d_A_neg[m][hd];
          const float *dt_ver_log = a.d_dt_ver[m] + static_cast<size_t>(a.slot) * a.dt_ver_slot;
          const float *xbc_ver_log = a.d_xbc_ver[m] + static_cast<size_t>(a.slot) * a.xbc_ver_slot;
          float *st_ptr = a.d_ssm_st[m] + static_cast<size_t>(a.slot) * a.ssm_slot_elems + static_cast<size_t>(idx) * 128;

          esimd::simd<float, 32> s0 = esimd::block_load<float, 32>(st_ptr + 0);
          esimd::simd<float, 32> s1 = esimd::block_load<float, 32>(st_ptr + 32);
          esimd::simd<float, 32> s2 = esimd::block_load<float, 32>(st_ptr + 64);
          esimd::simd<float, 32> s3 = esimd::block_load<float, 32>(st_ptr + 96);

          for (int t = 0; t < a.keep; ++t) {
            const float dt = dt_ver_log[static_cast<size_t>(t) * a.n_heads + hd];
            const float log_dA = dt * a_val;
            float dA = (log_dA < -80.0f) ? 0.0f : esimd::exp(log_dA);
            if (dA > 1.0f) dA = 1.0f;
            const float *xbc = xbc_ver_log + static_cast<size_t>(t) * a.conv_dim;
            const float dtx = dt * xbc[idx];
            const float *B_ptr = xbc + a.d_inner + static_cast<size_t>(g) * 128;
            s0 = s0 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 0);
            s1 = s1 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 32);
            s2 = s2 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 64);
            s3 = s3 * dA + dtx * esimd::block_load<float, 32>(B_ptr + 96);
          }

          esimd::block_store<float, 32>(st_ptr + 0, s0);
          esimd::block_store<float, 32>(st_ptr + 32, s1);
          esimd::block_store<float, 32>(st_ptr + 64, s2);
          esimd::block_store<float, 32>(st_ptr + 96, s3);
        });
  });
}

}  // namespace xenithium::arch::nemotron_h
