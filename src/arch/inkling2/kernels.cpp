#include "kernels.hpp"

#include <cmath>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>

namespace xenithium::arch::inkling2 {

namespace esimd = sycl::ext::intel::esimd;

namespace {

inline float fp16_bits_to_f32(uint16_t h) {
  sycl::half hf;
  hf = sycl::bit_cast<sycl::half>(h);
  return static_cast<float>(hf);
}

// 64-point orthogonal Walsh-Hadamard transform (exact 1/8 scaling, zero spill in registers).
[[maybe_unused]] SYCL_ESIMD_FUNCTION inline esimd::simd<float, 64> wht64_esimd(esimd::simd<float, 64> v) {
  auto stage = [](esimd::simd<float, 64> x, int stride) {
    esimd::simd<float, 64> y;
    for (int base = 0; base < 64; base += stride * 2) {
      for (int i = 0; i < stride; ++i) {
        const float a = x[base + i];
        const float b = x[base + i + stride];
        y[base + i] = a + b;
        y[base + i + stride] = a - b;
      }
    }
    return y;
  };
  v = stage(v, 1);
  v = stage(v, 2);
  v = stage(v, 4);
  v = stage(v, 8);
  v = stage(v, 16);
  v = stage(v, 32);
  return v * 0.125f;
}

}  // namespace

sycl::event k_embed_q8_norm(sycl::queue &q, const int32_t *ids, const uint8_t *emb_q8, const bf16 *norm_w,
                            bf16 *out, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  const int nb = hidden / 32;
  const size_t row_bytes = static_cast<size_t>(nb) * 34;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const int32_t id = ids[r];
      const uint8_t *src = emb_q8 + static_cast<size_t>(id) * row_bytes;
      float ssq = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const int b = c >> 5;
        const int j = c & 31;
        const uint8_t *bp = src + b * 34;
        const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float d = fp16_bits_to_f32(d_bits);
        const int8_t qv = static_cast<int8_t>(bp[2 + j]);
        const float x = d * static_cast<float>(qv);
        ssq += x * x;
      }
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      bf16 *dst = out + static_cast<size_t>(r) * hidden;
      for (int c = tid; c < hidden; c += kWG) {
        const int b = c >> 5;
        const int j = c & 31;
        const uint8_t *bp = src + b * 34;
        const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float d = fp16_bits_to_f32(d_bits);
        const int8_t qv = static_cast<int8_t>(bp[2 + j]);
        const float x = d * static_cast<float>(qv);
        dst[c] = bf16(x * rstd * static_cast<float>(norm_w[c]));
      }
    });
  });
}

sycl::event k_rmsnorm_bf16(sycl::queue &q, const bf16 *x, const bf16 *w, bf16 *out, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int r = static_cast<int>(it.get_group(0));
      const int tid = static_cast<int>(it.get_local_id(0));
      const bf16 *xr = x + static_cast<size_t>(r) * hidden;
      bf16 *yr = out + static_cast<size_t>(r) * hidden;
      float ssq = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const float v = static_cast<float>(xr[c]);
        ssq += v * v;
      }
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      for (int c = tid; c < hidden; c += kWG) {
        yr[c] = bf16(static_cast<float>(xr[c]) * rstd * static_cast<float>(w[c]));
      }
    });
  });
}

sycl::event k_attn_res(sycl::queue &q, const bf16 *stack, int n_stack, int stack_stride_elems,
                       const bf16 *last, const bf16 *addend, const float *queries, int n_q,
                       const bf16 *norm_w, bf16 *out_bf16, float *out_f32,
                       int rows, int hidden, float eps, bool normalize_values) {
  // Max sources = n_stack + 1 <= 8 (max_blocks = 4 in Inkling-2-Mini).
  constexpr int kWG = 128;
  constexpr int kMaxSrc = 12;
  const int n_src = n_stack + 1;
  const int total_groups = rows * n_q;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    sycl::local_accessor<float, 1> s_dot(sycl::range<1>(kMaxSrc), h);
    sycl::local_accessor<float, 1> s_rstd(sycl::range<1>(kMaxSrc), h);
    sycl::local_accessor<float, 1> s_wt(sycl::range<1>(kMaxSrc), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total_groups) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g = static_cast<int>(it.get_group(0));
      const int qid = g % n_q;
      const int t = g / n_q;
      const int tid = static_cast<int>(it.get_local_id(0));
      const float *qrow = queries + static_cast<size_t>(qid) * hidden;
      const size_t toff = static_cast<size_t>(t) * hidden;

      auto load_src = [&](int s, int c) -> float {
        if (s < n_stack) return static_cast<float>(stack[static_cast<size_t>(s) * stack_stride_elems + toff + c]);
        float v = last ? static_cast<float>(last[toff + c]) : 0.0f;
        if (addend) v += static_cast<float>(addend[toff + c]);
        return v;
      };

      // Pass 1: per-source rstd and dot(q, x)
      for (int s = 0; s < n_src; ++s) {
        float ssq = 0.0f;
        float dp = 0.0f;
        for (int c = tid; c < hidden; c += kWG) {
          const float x = load_src(s, c);
          ssq += x * x;
          dp += qrow[c] * x;
        }
        smem[tid] = ssq;
        sycl::group_barrier(it.get_group());
        for (int k = kWG / 2; k > 0; k >>= 1) {
          if (tid < k) smem[tid] += smem[tid + k];
          sycl::group_barrier(it.get_group());
        }
        const float rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
        smem[tid] = dp;
        sycl::group_barrier(it.get_group());
        for (int k = kWG / 2; k > 0; k >>= 1) {
          if (tid < k) smem[tid] += smem[tid + k];
          sycl::group_barrier(it.get_group());
        }
        if (tid == 0) {
          s_rstd[s] = rstd;
          s_dot[s] = smem[0] * rstd;
        }
        sycl::group_barrier(it.get_group());
      }

      if (tid == 0) {
        float mx = s_dot[0];
        for (int s = 1; s < n_src; ++s) mx = sycl::fmax(mx, s_dot[s]);
        float sum_p = 0.0f;
        for (int s = 0; s < n_src; ++s) {
          const float p = sycl::exp(s_dot[s] - mx);
          s_wt[s] = p;
          sum_p += p;
        }
        const float inv_sum = 1.0f / sum_p;
        for (int s = 0; s < n_src; ++s) {
          float w = s_wt[s] * inv_sum;
          if (normalize_values) w *= s_rstd[s];
          s_wt[s] = w;
        }
      }
      sycl::group_barrier(it.get_group());

      const bool do_norm = (norm_w != nullptr && out_bf16 != nullptr);
      const size_t out_off = (static_cast<size_t>(qid) * rows + t) * hidden;
      if (!do_norm) {
        for (int c = tid; c < hidden; c += kWG) {
          float acc = 0.0f;
          for (int s = 0; s < n_src; ++s) acc += s_wt[s] * load_src(s, c);
          out_f32[out_off + c] = acc;
        }
      } else {
        float ssq = 0.0f;
        for (int c = tid; c < hidden; c += kWG) {
          float acc = 0.0f;
          for (int s = 0; s < n_src; ++s) acc += s_wt[s] * load_src(s, c);
          ssq += acc * acc;
        }
        smem[tid] = ssq;
        sycl::group_barrier(it.get_group());
        for (int k = kWG / 2; k > 0; k >>= 1) {
          if (tid < k) smem[tid] += smem[tid + k];
          sycl::group_barrier(it.get_group());
        }
        const float out_rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
        const bf16 *nw = norm_w + static_cast<size_t>(qid) * hidden;
        for (int c = tid; c < hidden; c += kWG) {
          float acc = 0.0f;
          for (int s = 0; s < n_src; ++s) acc += s_wt[s] * load_src(s, c);
          out_bf16[out_off + c] = bf16(acc * out_rstd * static_cast<float>(nw[c]));
        }
      }
    });
  });
}

sycl::event k_ctrl_pair_rmsnorm(sycl::queue &q, const float *dest, bool dest_broadcast,
                                const float *msg, bf16 *pair_out, int S, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  const int total = S * rows;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g = static_cast<int>(it.get_group(0));
      const int s = g / rows;
      const int t = g % rows;
      const int tid = static_cast<int>(it.get_local_id(0));
      const float *dptr = dest + (static_cast<size_t>(dest_broadcast ? 0 : s) * rows + t) * hidden;
      const float *mptr = msg + (static_cast<size_t>(s) * rows + t) * hidden;
      bf16 *optr = pair_out + (static_cast<size_t>(s) * rows + t) * (2 * hidden);

      float ssq_d = 0.0f, ssq_m = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const float dv = dptr[c];
        const float mv = mptr[c];
        ssq_d += dv * dv;
        ssq_m += mv * mv;
      }
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq_d, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq_m, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rm = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      for (int c = tid; c < hidden; c += kWG) {
        optr[c] = bf16(dptr[c] * rd);
        optr[hidden + c] = bf16(mptr[c] * rm);
      }
    });
  });
}

sycl::event k_ctrl_blend_rmsnorm(sycl::queue &q, const float *dest, bool dest_broadcast,
                                 const float *msg, const float *gain_forget, const bf16 *norm_w,
                                 bool norm_broadcast, bf16 *out, int S, int rows, int hidden, float eps) {
  constexpr int kWG = 128;
  const int total = S * rows;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(kWG), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int g = static_cast<int>(it.get_group(0));
      const int s = g / rows;
      const int t = g % rows;
      const int tid = static_cast<int>(it.get_local_id(0));
      const float *dptr = dest + (static_cast<size_t>(dest_broadcast ? 0 : s) * rows + t) * hidden;
      const float *mptr = msg + (static_cast<size_t>(s) * rows + t) * hidden;
      const float *gf = gain_forget + (static_cast<size_t>(s) * rows + t) * (2 * hidden);
      const bf16 *nw = norm_w + static_cast<size_t>(norm_broadcast ? 0 : s) * hidden;
      bf16 *optr = out + (static_cast<size_t>(s) * rows + t) * hidden;

      float ssq = 0.0f;
      for (int c = tid; c < hidden; c += kWG) {
        const float gn = sycl::tanh(gf[c]);
        const float fg = sycl::tanh(gf[hidden + c]);
        const float b = (1.0f - fg) * dptr[c] + gn * mptr[c];
        ssq += b * b;
      }
      {
        auto sg = it.get_sub_group();
        const float sg_sum = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) smem[sg.get_group_linear_id()] = sg_sum;
        sycl::group_barrier(it.get_group());
        if (tid == 0) {
          float tot = 0.0f;
          for (int w = 0; w < kWG / 16; ++w) tot += smem[w];
          smem[0] = tot;
        }
        sycl::group_barrier(it.get_group());
      }
      const float rstd = sycl::rsqrt(smem[0] / static_cast<float>(hidden) + eps);
      for (int c = tid; c < hidden; c += kWG) {
        const float gn = sycl::tanh(gf[c]);
        const float fg = sycl::tanh(gf[hidden + c]);
        const float b = (1.0f - fg) * dptr[c] + gn * mptr[c];
        optr[c] = bf16(b * rstd * static_cast<float>(nw[c]));
      }
    });
  });
}

sycl::event k_sconv_static(sycl::queue &q, const bf16 *x, const bf16 *w, const bf16 *hist_in, bf16 *hist_out,
                           const bf16 *res, const bf16 *addend, bf16 *out,
                           int rows, int C, int pos0_val, bool update_hist, const int32_t *pos0_dev, const float *x_f32) {
  // Static W=4 conv: oldest tap first (w[c,0]*x[t-3] + w[c,1]*x[t-2] + w[c,2]*x[t-1] + w[c,3]*x[t] + x[t]) * 5^-0.5.
  // hist stores last 3 previous inputs at circular indices (pos & 3): hist[(pos & 3) * C + c].
  constexpr float kScale = 0.44721359549995793f;  // 5^-0.5
  constexpr int kWG = 128;
  const int n_grp = (C + kWG - 1) / kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_grp) * kWG, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int c = static_cast<int>(it.get_global_id(0));
      if (c >= C) return;
      const float w0 = static_cast<float>(w[c * 4 + 0]);
      const float w1 = static_cast<float>(w[c * 4 + 1]);
      const float w2 = static_cast<float>(w[c * 4 + 2]);
      const float w3 = static_cast<float>(w[c * 4 + 3]);

      const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
      // Load 3 prior taps before pos0
      float h3 = (pos0 >= 3) ? static_cast<float>(hist_in[static_cast<size_t>((pos0 - 3) & 3) * C + c]) : 0.0f;
      float h2 = (pos0 >= 2) ? static_cast<float>(hist_in[static_cast<size_t>((pos0 - 2) & 3) * C + c]) : 0.0f;
      float h1 = (pos0 >= 1) ? static_cast<float>(hist_in[static_cast<size_t>((pos0 - 1) & 3) * C + c]) : 0.0f;

      for (int t = 0; t < rows; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c;
        const bf16 cur_b = x_f32 ? bf16(x_f32[off]) : x[off];
        const float cur = static_cast<float>(cur_b);
        const float conv = (w0 * h3 + w1 * h2 + w2 * h1 + w3 * cur + cur) * kScale;
        bf16 y_b = bf16(conv);
        if (addend) {
          float acc = static_cast<float>(addend[off]);
          if (res) acc = static_cast<float>(res[off]) + acc;
          y_b = bf16(acc + static_cast<float>(y_b));
        }
        out[off] = y_b;
        if (update_hist) {
          hist_out[static_cast<size_t>((pos0 + t) & 3) * C + c] = cur_b;
        }
        h3 = h2;
        h2 = h1;
        h1 = cur;
      }
    });
  });
}

sycl::event k_attn_kv_sconv_norm(sycl::queue &q, const bf16 *k_in, const bf16 *v_in,
                                 const bf16 *wk, const bf16 *wv,
                                 const float *dyn_k, const float *dyn_v,
                                 const bf16 *k_hist_in, bf16 *k_hist_out,
                                 const bf16 *v_hist_in, bf16 *v_hist_out,
                                 bf16 *k_out, bf16 *v_out,
                                 int rows, int kv_heads, int head_dim, int pos0_val,
                                 float qk_clip, float eps, bool update_hist, const int32_t *pos0_dev, const float *k_in_f32, const float *v_in_f32, int stride_f32, int k_col_off, int v_col_off) {
  // One WG per (is_v, kv_head) of size head_dim (128). Loops sequentially over t=0..rows-1 in registers!
  // Static: oldest-first scaled by 5^-0.5; Dynamic: newest-first (static_w[l,c] + dyn[t,h,l]) scaled by 9^-0.5 = 1/3.
  const int C = kv_heads * head_dim;
  const bool is_dyn = (dyn_k != nullptr);
  const float scale = is_dyn ? (1.0f / 3.0f) : 0.44721359549995793f;
  const int n_groups = 2 * kv_heads;
  return q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> smem(sycl::range<1>(128), h);
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_groups) * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int gid = static_cast<int>(it.get_group(0));
      const bool is_v = (gid >= kv_heads);
      const int head = is_v ? (gid - kv_heads) : gid;
      const int d = static_cast<int>(it.get_local_id(0));
      const int c = head * head_dim + d;

      const bf16 *xin = is_v ? v_in : k_in;
      const bf16 *wp = is_v ? wv : wk;
      const float *dp = is_v ? dyn_v : dyn_k;
      const bf16 *hin = is_v ? v_hist_in : k_hist_in;
      bf16 *hout = is_v ? v_hist_out : k_hist_out;
      bf16 *yout = is_v ? v_out : k_out;

      float sw0, sw1, sw2, sw3;
      if (is_dyn) {
        // static_w shape [4, C], newest tap first (l=0 is x[t], l=1 is x[t-1], l=2 is x[t-2], l=3 is x[t-3])
        sw0 = static_cast<float>(wp[0 * C + c]);
        sw1 = static_cast<float>(wp[1 * C + c]);
        sw2 = static_cast<float>(wp[2 * C + c]);
        sw3 = static_cast<float>(wp[3 * C + c]);
      } else {
        // weight shape [C, 4], oldest tap first
        sw0 = static_cast<float>(wp[c * 4 + 0]);
        sw1 = static_cast<float>(wp[c * 4 + 1]);
        sw2 = static_cast<float>(wp[c * 4 + 2]);
        sw3 = static_cast<float>(wp[c * 4 + 3]);
      }

      const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
      float h3 = (pos0 >= 3) ? static_cast<float>(hin[static_cast<size_t>((pos0 - 3) & 3) * C + c]) : 0.0f;
      float h2 = (pos0 >= 2) ? static_cast<float>(hin[static_cast<size_t>((pos0 - 2) & 3) * C + c]) : 0.0f;
      float h1 = (pos0 >= 1) ? static_cast<float>(hin[static_cast<size_t>((pos0 - 1) & 3) * C + c]) : 0.0f;

      for (int t = 0; t < rows; ++t) {
        const size_t off = static_cast<size_t>(t) * C + c;
        const float *fsrc = is_v ? v_in_f32 : k_in_f32;
        const int fcol = is_v ? v_col_off : k_col_off;
        const bf16 cur_b = fsrc ? bf16(fsrc[static_cast<size_t>(t) * (stride_f32 > 0 ? stride_f32 : C) + fcol + c]) : xin[off];
        const float cur = static_cast<float>(cur_b);
        float conv = 0.0f;
        if (is_dyn) {
          const float *dt = dp + (static_cast<size_t>(t) * kv_heads + head) * 4;
          conv = ((sw0 + dt[0]) * cur + (sw1 + dt[1]) * h1 + (sw2 + dt[2]) * h2 + (sw3 + dt[3]) * h3 + cur) * scale;
        } else {
          conv = (sw0 * h3 + sw1 * h2 + sw2 * h1 + sw3 * cur + cur) * scale;
        }
        // Round conv output to bf16 before K-clip / V-norm (exact match to ops/sconv.py:794!)
        const float y = static_cast<float>(bf16(conv));
        smem[d] = y * y;
        sycl::group_barrier(it.get_group());
        for (int s = 64; s > 0; s >>= 1) {
          if (d < s) smem[d] += smem[d + s];
          sycl::group_barrier(it.get_group());
        }
        const float ssq = smem[0];
        float yf = y;
        if (is_v) {
          yf = y * sycl::rsqrt(ssq / static_cast<float>(head_dim) + eps);
        } else {
          const float nrm = (ssq > 0.0f) ? sycl::sqrt(ssq) : 0.0f;
          const float sc = sycl::fmin(qk_clip / (nrm + eps), 1.0f);
          yf = y * sc;
        }
        yout[off] = bf16(yf);
        if (update_hist) {
          hout[static_cast<size_t>((pos0 + t) & 3) * C + c] = cur_b;
        }
        h3 = h2;
        h2 = h1;
        h1 = cur;
      }
    });
  });
}

sycl::event k_attn_qr_prologue(sycl::queue &q, const float *q_in, const float *r_in,
                               const bf16 *q_scale, const bf16 *r_scale, const bf16 *rel_proj,
                               bf16 *q_out, bf16 *rel_out,
                               int rows, int heads, int head_dim, int d_rel, int rel_extent,
                               int pos0_val, float qk_clip, float rel_clip, float eps,
                               bool is_global, int n_floor, float alpha, const int32_t *pos0_dev, int q_stride) {
  (void)head_dim; (void)d_rel;
  // 8 WGs per (row, head) -> rows * 128 WGs (100% GPU occupancy even at rows=1!).
  // WG slice s=0 also computes clipped Q (128 elems); ALL 8 slices compute 128 contiguous rel_logits cols!
  if (rows <= 0 || rel_extent <= 0) return {};
  const int n_slices = (rel_extent + 127) / 128;
  const int total_wgs = rows * heads * n_slices;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(total_wgs) * 128, 128),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
          auto sg = it.get_sub_group();
          const int g = static_cast<int>(it.get_group(0));
          const int sl = g % n_slices;
          const int rh = g / n_slices;
          const int t = rh / heads;
          const int hd = rh % heads;
          const int d = static_cast<int>(it.get_local_id(0));
          const int lane = static_cast<int>(sg.get_local_linear_id());

          const int pos0 = pos0_dev ? pos0_dev[0] : pos0_val;
          const int qst = (q_stride > 0) ? q_stride : (heads * 128);
          float tau = 1.0f;
          if (is_global) {
            const float ratio = sycl::fmax(static_cast<float>(pos0 + t + 1) / static_cast<float>(n_floor), 1.0f);
            tau = 1.0f + alpha * sycl::log(ratio);
          }

          // Slice 0 computes clipped Q (16 lanes x 8 elems via subgroup-16 reduce -> ZERO barriers!)
          if (sl == 0 && d < 16) {
            const size_t qin_off = static_cast<size_t>(t) * qst + static_cast<size_t>(hd) * 128 + lane * 8;
            const size_t qoff = (static_cast<size_t>(t) * heads + hd) * 128 + lane * 8;
            float qv[8];
            float ssq = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              qv[j] = q_in[qin_off + j] * static_cast<float>(q_scale[hd * 128 + lane * 8 + j]);
              ssq += qv[j] * qv[j];
            }
            const float tot = sycl::reduce_over_group(sg, ssq, sycl::plus<float>());
            const float qn = (tot > 0.0f) ? sycl::sqrt(tot) : 0.0f;
            const float sc = sycl::fmin(qk_clip / (qn + eps), 1.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              float qc = qv[j] * sc;
              if (is_global) qc = static_cast<float>(bf16(qc)) * tau;
              q_out[qoff + j] = bf16(qc);
            }
          }

          // Every subgroup computes clipped r_buf[16] in registers via subgroup-16 (ZERO SLM, ZERO barriers!)
          const size_t roff = (static_cast<size_t>(t) * heads + hd) * 16;
          const float rv = r_in[roff + lane] * static_cast<float>(r_scale[hd * 16 + lane]);
          const float r_ssq = sycl::reduce_over_group(sg, rv * rv, sycl::plus<float>());
          const float rn = (r_ssq > 0.0f) ? sycl::sqrt(r_ssq) : 0.0f;
          float rc = rv * sycl::fmin(rel_clip / (rn + eps), 1.0f);
          if (is_global) rc = static_cast<float>(bf16(rc)) * tau;
          const float r_q = static_cast<float>(bf16(rc));

          const int e = sl * 128 + d;
          if (e < rel_extent) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              const float ri = sycl::group_broadcast(sg, r_q, static_cast<size_t>(i));
              acc += ri * static_cast<float>(rel_proj[static_cast<size_t>(i) * rel_extent + e]);
            }
            rel_out[(static_cast<size_t>(t) * heads + hd) * rel_extent + e] = bf16(acc);
          }
        });
  });
}

sycl::event k_f32_to_bf16(sycl::queue &q, const float *in, bf16 *out, int64_t n) {
  constexpr int kWG = 256;
  const size_t g = static_cast<size_t>((n + kWG - 1) / kWG) * kWG;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(g, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t i = static_cast<int64_t>(it.get_global_id(0));
      if (i < n) out[i] = bf16(in[i]);
    });
  });
}

sycl::event k_softcap_logits(sycl::queue &q, float *logits, int rows, int vocab, int unpadded_vocab, float cap) {
  constexpr int kWG = 256;
  const int64_t total = static_cast<int64_t>(rows) * vocab;
  const size_t g = static_cast<size_t>((total + kWG - 1) / kWG) * kWG;
  const float inv_cap = 1.0f / cap;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(g, kWG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t idx = static_cast<int64_t>(it.get_global_id(0));
      if (idx >= total) return;
      const int col = static_cast<int>(idx % vocab);
      if (col >= unpadded_vocab) {
        logits[idx] = -1e30f;
      } else {
        logits[idx] = cap * sycl::tanh(logits[idx] * inv_cap);
      }
    });
  });
}

sycl::event k_bf16_gemm_f32(sycl::queue &q, const bf16 *x, const bf16 *w, float *y, int M, int N, int K) {
  // Clean subgroup-16 GEMV/GEMM for small exact BF16 matrices (routers, sinks, dynamic conv proj, wr_du).
  constexpr int kSG = 16;
  const int64_t total = static_cast<int64_t>(M) * N;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * kSG, kSG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t out_idx = static_cast<int64_t>(it.get_group(0));
      const int m = static_cast<int>(out_idx / N);
      const int n = static_cast<int>(out_idx % N);
      const int lane = static_cast<int>(it.get_local_id(0));
      const bf16 *xr = x + static_cast<size_t>(m) * K;
      const bf16 *wr = w + static_cast<size_t>(n) * K;
      float acc = 0.0f;
      for (int k = lane; k < K; k += kSG) {
        acc += static_cast<float>(xr[k]) * static_cast<float>(wr[k]);
      }
      const float sum = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
      if (lane == 0) y[out_idx] = sum;
    });
  });
}

sycl::event k_q8_0_gemm_f32(sycl::queue &q, const bf16 *x, const uint8_t *w_q8, float *y, int M, int N, int K) {
  // Exact block-32 Q8_0 GEMM with subgroup-16 reduction (L2 uncached streaming via plain reads on BMG).
  constexpr int kSG = 16;
  const int nb = K / 32;
  const size_t rb = static_cast<size_t>(nb) * 34;
  const int64_t total = static_cast<int64_t>(M) * N;
  return q.submit([&](sycl::handler &h) {
    h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total) * kSG, kSG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
      const int64_t out_idx = static_cast<int64_t>(it.get_group(0));
      const int m = static_cast<int>(out_idx / N);
      const int n = static_cast<int>(out_idx % N);
      const int lane = static_cast<int>(it.get_local_id(0));
      const bf16 *xr = x + static_cast<size_t>(m) * K;
      const uint8_t *wr = w_q8 + static_cast<size_t>(n) * rb;
      float acc = 0.0f;
      for (int b = lane; b < nb; b += kSG) {
        const uint8_t *bp = wr + b * 34;
        const uint16_t d_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        const float d = fp16_bits_to_f32(d_bits);
        const int base = b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 32; ++j) {
          bsum += static_cast<float>(xr[base + j]) * static_cast<float>(static_cast<int8_t>(bp[2 + j]));
        }
        acc += d * bsum;
      }
      const float sum = sycl::reduce_over_group(it.get_sub_group(), acc, sycl::plus<float>());
      if (lane == 0) y[out_idx] = sum;
    });
  });
}

}  // namespace xenithium::arch::inkling2
