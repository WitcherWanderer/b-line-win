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

sycl::event k_rmsnorm_bf16(sycl::queue &q, const bf16 *x, const bf16 *w, bf16 *out,
                           int rows, int hidden, float eps) {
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

sycl::event k_bf16_gemm_f32(sycl::queue &q, const bf16 *x, const bf16 *w, float *y, int M, int N, int K) {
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

  // Save xbc_act into per-layer verify log via pure kernel (100% SYCL-graph capturable)
  {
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

}  // namespace xenithium::arch::nemotron_h
