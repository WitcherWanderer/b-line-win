#include "xenithium/arch/dory2/host_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>

namespace xenithium::arch::dory2 {

float bf16_bits_to_f32(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

uint16_t f32_to_bf16_bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(float));
  // Round-to-nearest-even (IEEE-754)
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float round_bf16(float f) { return bf16_bits_to_f32(f32_to_bf16_bits(f)); }

namespace {

inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus_f32(float x, float threshold = 20.0f) {
  if (x > threshold) return x;
  return std::log1p(std::exp(x));
}

// Reads raw bytes of a tensor from its safetensors shard.
std::vector<uint8_t> read_tensor_bytes(const model::Checkpoint &ck, const model::TensorInfo &ti) {
  const auto &shard = ck.shards().at(ti.shard);
  std::ifstream in(shard.path, std::ios::binary);
  if (!in) throw std::runtime_error("dory2: cannot open shard " + shard.path);
  in.seekg(static_cast<std::streamoff>(ti.offset), std::ios::beg);
  std::vector<uint8_t> buf(ti.bytes);
  if (!in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(ti.bytes))) {
    throw std::runtime_error("dory2: short read on tensor " + ti.name);
  }
  return buf;
}

std::vector<float> load_f32_vec(const model::Checkpoint &ck, const std::string &name) {
  const auto &ti = ck.at(name);
  const auto raw = read_tensor_bytes(ck, ti);
  const size_t n = static_cast<size_t>(ti.numel());
  std::vector<float> out(n);
  if (ti.dtype == model::DType::bf16) {
    const auto *src = reinterpret_cast<const uint16_t *>(raw.data());
    for (size_t i = 0; i < n; ++i) out[i] = bf16_bits_to_f32(src[i]);
  } else if (ti.dtype == model::DType::f32) {
    std::memcpy(out.data(), raw.data(), n * sizeof(float));
  } else {
    throw std::runtime_error("dory2: unsupported vector dtype for " + name);
  }
  return out;
}

HostMatrix load_matrix(const model::Checkpoint &ck, const std::string &name) {
  HostMatrix m;
  if (const auto *q8 = ck.find(name + ".q8")) {
    const auto &sc = ck.at(name + ".s");
    if (q8->shape.size() != 2 || q8->dtype != model::DType::i8 || sc.dtype != model::DType::bf16) {
      throw std::runtime_error("dory2: invalid q8_0 tensor " + name);
    }
    m.fmt = WeightFormat::q8_0;
    m.rows = static_cast<int>(q8->shape[0]);
    m.cols = static_cast<int>(q8->shape[1]);
    const auto qraw = read_tensor_bytes(ck, *q8);
    const auto sraw = read_tensor_bytes(ck, sc);
    const size_t exp_q = static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols);
    const size_t exp_s = static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols / 32) * 2;
    if (m.cols % 32 != 0 || qraw.size() != exp_q || sraw.size() != exp_s) {
      throw std::runtime_error("dory2: q8_0 byte size mismatch for " + name);
    }
    m.q8.resize(exp_q);
    std::memcpy(m.q8.data(), qraw.data(), exp_q);
    m.scale.resize(exp_s / 2);
    std::memcpy(m.scale.data(), sraw.data(), exp_s);
    return m;
  }
  if (const auto *w4 = ck.find(name + ".w4")) {
    const auto &sc = ck.at(name + ".s");
    if (w4->shape.size() != 2 || w4->dtype != model::DType::u8 || sc.dtype != model::DType::bf16) {
      throw std::runtime_error("dory2: invalid w4_g32 tensor " + name);
    }
    m.fmt = WeightFormat::w4_g32;
    m.rows = static_cast<int>(w4->shape[0]);
    m.cols = static_cast<int>(w4->shape[1]) * 2;
    const auto wraw = read_tensor_bytes(ck, *w4);
    const auto sraw = read_tensor_bytes(ck, sc);
    const size_t exp_w = static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols / 2);
    const size_t exp_s = static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols / 32) * 2;
    if (m.cols % 32 != 0 || wraw.size() != exp_w || sraw.size() != exp_s) {
      throw std::runtime_error("dory2: w4_g32 byte size mismatch for " + name);
    }
    m.w4 = std::move(wraw);
    m.scale.resize(exp_s / 2);
    std::memcpy(m.scale.data(), sraw.data(), exp_s);
    return m;
  }
  const auto &ti = ck.at(name);
  if (ti.shape.size() != 2 || ti.dtype != model::DType::bf16) {
    throw std::runtime_error("dory2: expected 2D BF16 matrix for " + name);
  }
  m.fmt = WeightFormat::bf16;
  m.rows = static_cast<int>(ti.shape[0]);
  m.cols = static_cast<int>(ti.shape[1]);
  const auto raw = read_tensor_bytes(ck, ti);
  const size_t exp_b = static_cast<size_t>(m.rows) * static_cast<size_t>(m.cols) * 2;
  if (raw.size() != exp_b) {
    throw std::runtime_error("dory2: bf16 byte size mismatch for " + name);
  }
  m.bf16.resize(exp_b / 2);
  std::memcpy(m.bf16.data(), raw.data(), exp_b);
  return m;
}

float dot_row_bf16(const uint16_t *w, const float *x, int cols) {
  float acc = 0.0f;
  for (int c = 0; c < cols; ++c) acc += bf16_bits_to_f32(w[c]) * x[c];
  return acc;
}

float dot_row_q8(const int8_t *q, const uint16_t *s, const float *x, int cols) {
  float acc = 0.0f;
  const int ng = cols / 32;
  for (int g = 0; g < ng; ++g) {
    const float sc = bf16_bits_to_f32(s[g]);
    float gacc = 0.0f;
    const int base = g * 32;
    for (int i = 0; i < 32; ++i) gacc += static_cast<float>(q[base + i]) * x[base + i];
    acc += gacc * sc;
  }
  return acc;
}

float dot_row_w4(const uint8_t *w4, const uint16_t *s, const float *x, int cols) {
  float acc = 0.0f;
  const int ng = cols / 32;
  for (int g = 0; g < ng; ++g) {
    const float sc = bf16_bits_to_f32(s[g]);
    float gacc = 0.0f;
    const int base = g * 32;
    const int pbase = g * 16;
    for (int j = 0; j < 16; ++j) {
      const uint8_t b = w4[pbase + j];
      const int q0 = static_cast<int>(b & 0x0Fu) - 8;
      const int q1 = static_cast<int>(b >> 4) - 8;
      gacc += static_cast<float>(q0) * x[base + 2 * j] + static_cast<float>(q1) * x[base + 2 * j + 1];
    }
    acc += gacc * sc;
  }
  return acc;
}

void matmul_parallel(const HostMatrix &w, const float *bias, const float *x, float *y, int T, int n_threads) {
  const int R = w.rows;
  const int C = w.cols;
  const int groups = C / 32;
  const int half_c = C / 2;
  auto worker = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      const float bv = bias ? bias[r] : 0.0f;
      if (w.fmt == WeightFormat::bf16) {
        const uint16_t *wr = w.bf16.data() + static_cast<size_t>(r) * C;
        for (int t = 0; t < T; ++t) {
          y[static_cast<size_t>(t) * R + r] = round_bf16(dot_row_bf16(wr, x + static_cast<size_t>(t) * C, C) + bv);
        }
      } else if (w.fmt == WeightFormat::q8_0) {
        const int8_t *qr = w.q8.data() + static_cast<size_t>(r) * C;
        const uint16_t *sr = w.scale.data() + static_cast<size_t>(r) * groups;
        for (int t = 0; t < T; ++t) {
          y[static_cast<size_t>(t) * R + r] = round_bf16(dot_row_q8(qr, sr, x + static_cast<size_t>(t) * C, C) + bv);
        }
      } else {
        const uint8_t *w4r = w.w4.data() + static_cast<size_t>(r) * half_c;
        const uint16_t *sr = w.scale.data() + static_cast<size_t>(r) * groups;
        for (int t = 0; t < T; ++t) {
          y[static_cast<size_t>(t) * R + r] = round_bf16(dot_row_w4(w4r, sr, x + static_cast<size_t>(t) * C, C) + bv);
        }
      }
    }
  };
  const int threads = std::max(1, std::min(n_threads, (R + 31) / 32));
  if (threads <= 1 || static_cast<int64_t>(R) * C * T < 131072) {
    worker(0, R);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(threads);
  const int chunk = (R + threads - 1) / threads;
  for (int ti = 0; ti < threads; ++ti) {
    const int r0 = ti * chunk;
    const int r1 = std::min(R, r0 + chunk);
    if (r0 < r1) pool.emplace_back(worker, r0, r1);
  }
  for (auto &th : pool) th.join();
}

void lookup_embed_row(const HostMatrix &emb, int token_id, float *out) {
  if (token_id < 0 || token_id >= emb.rows) {
    throw std::runtime_error("dory2: token_id out of vocab range");
  }
  const int C = emb.cols;
  if (emb.fmt == WeightFormat::bf16) {
    const uint16_t *src = emb.bf16.data() + static_cast<size_t>(token_id) * C;
    for (int c = 0; c < C; ++c) out[c] = bf16_bits_to_f32(src[c]);
  } else if (emb.fmt == WeightFormat::q8_0) {
    dequant_q8_0_row(emb.q8.data() + static_cast<size_t>(token_id) * C,
                     emb.scale.data() + static_cast<size_t>(token_id) * (C / 32), out, C);
  } else {
    dequant_w4_g32_row(emb.w4.data() + static_cast<size_t>(token_id) * (C / 2),
                       emb.scale.data() + static_cast<size_t>(token_id) * (C / 32), out, C);
  }
}

}  // namespace

void sinusoidal_embedding(float value, int dim, std::vector<float> &out) {
  const int half = dim / 2;
  out.resize(dim);
  const float log100 = std::log(100.0f);
  for (int i = 0; i < half; ++i) {
    const float freq = std::exp(-log100 * static_cast<float>(i) / static_cast<float>(half));
    const float arg = value * freq * 100.0f;
    out[i] = round_bf16(std::cos(arg));
    out[half + i] = round_bf16(std::sin(arg));
  }
}

void rms_norm_f32(const float *x, const float *w, float *out, int n, float eps) {
  float ss = 0.0f;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  const float rstd = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i) out[i] = round_bf16(x[i] * rstd * w[i]);
}

void gated_group_rms_norm_f32(const float *x, const float *z, const float *w, float *out,
                              int n, int group_size, float eps) {
  const int groups = n / group_size;
  for (int g = 0; g < groups; ++g) {
    const int base = g * group_size;
    float ss = 0.0f;
    for (int i = 0; i < group_size; ++i) {
      const float y = x[base + i] * silu_f32(z[base + i]);
      out[base + i] = y;
      ss += y * y;
    }
    const float rstd = 1.0f / std::sqrt(ss / static_cast<float>(group_size) + eps);
    for (int i = 0; i < group_size; ++i) {
      out[base + i] = round_bf16(out[base + i] * rstd * w[base + i]);
    }
  }
}

void dequant_q8_0_row(const int8_t *q8, const uint16_t *s_bf16, float *out, int cols) {
  const int ng = cols / 32;
  for (int g = 0; g < ng; ++g) {
    const float sc = bf16_bits_to_f32(s_bf16[g]);
    const int base = g * 32;
    for (int i = 0; i < 32; ++i) out[base + i] = static_cast<float>(q8[base + i]) * sc;
  }
}

void dequant_w4_g32_row(const uint8_t *w4, const uint16_t *s_bf16, float *out, int cols) {
  const int ng = cols / 32;
  for (int g = 0; g < ng; ++g) {
    const float sc = bf16_bits_to_f32(s_bf16[g]);
    const int base = g * 32;
    const int pbase = g * 16;
    for (int j = 0; j < 16; ++j) {
      const uint8_t b = w4[pbase + j];
      out[base + 2 * j] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sc;
      out[base + 2 * j + 1] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sc;
    }
  }
}

void linear_host(const HostMatrix &w, const float *bias, const float *x, float *y, int rows_x) {
  matmul_parallel(w, bias, x, y, rows_x, 1);
}

void gdp_recurrence_token(const float *conv_out_row, const float *b_row, const float *a_row,
                          const float *A_log, const float *dt_bias,
                          float *ssm_state, float *out_row,
                          int M, int H, int HV, int K, int V) {
  const int vdim = HV * V;
  const int kdim = H * K;
  const int rep = HV / H;
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(K));

  // Pre-normalize keys (M x H x K) and query (H x K) once across value heads.
  std::vector<float> k_norm(static_cast<size_t>(M) * kdim);
  for (int s = 0; s < M; ++s) {
    const float *k_src = conv_out_row + M * vdim + s * kdim;
    float *k_dst = k_norm.data() + s * kdim;
    for (int hk = 0; hk < H; ++hk) {
      float ss = 0.0f;
      for (int j = 0; j < K; ++j) ss += k_src[hk * K + j] * k_src[hk * K + j];
      const float inv = 1.0f / std::sqrt(ss + 1e-6f);
      for (int j = 0; j < K; ++j) k_dst[hk * K + j] = k_src[hk * K + j] * inv;
    }
  }
  std::vector<float> q_norm(kdim);
  const float *q_src = conv_out_row + M * vdim + M * kdim;
  for (int hk = 0; hk < H; ++hk) {
    float ss = 0.0f;
    for (int j = 0; j < K; ++j) ss += q_src[hk * K + j] * q_src[hk * K + j];
    const float inv = q_scale / std::sqrt(ss + 1e-6f);
    for (int j = 0; j < K; ++j) q_norm[hk * K + j] = q_src[hk * K + j] * inv;
  }

  for (int hv = 0; hv < HV; ++hv) {
    const int hk = hv / rep;
    float *S = ssm_state + static_cast<size_t>(hv) * V * K;
    // Decay on sub-step 0 only
    const float g = -std::exp(A_log[hv]) * softplus_f32(a_row[hv] + dt_bias[hv], 20.0f);
    const float decay = std::exp(g);
    for (int i = 0; i < V * K; ++i) S[i] *= decay;

    // M Householder rank-1 updates
    for (int s = 0; s < M; ++s) {
      const float *vs = conv_out_row + s * vdim + hv * V;
      const float *ks = k_norm.data() + s * kdim + hk * K;
      const float beta = sigmoid_f32(b_row[s * HV + hv]);
      for (int vi = 0; vi < V; ++vi) {
        float *Srow = S + vi * K;
        float pred = 0.0f;
        for (int ki = 0; ki < K; ++ki) pred += Srow[ki] * ks[ki];
        const float delta = (vs[vi] - pred) * beta;
        for (int ki = 0; ki < K; ++ki) Srow[ki] += delta * ks[ki];
      }
    }

    // Readout after last Householder step
    const float *qh = q_norm.data() + hk * K;
    float *oh = out_row + hv * V;
    for (int vi = 0; vi < V; ++vi) {
      const float *Srow = S + vi * K;
      float acc = 0.0f;
      for (int ki = 0; ki < K; ++ki) acc += Srow[ki] * qh[ki];
      oh[vi] = round_bf16(acc);
    }
  }
}

HostModel HostModel::load(const std::string &model_dir) {
  HostModel m;
  const auto mc = model::ModelConfig::load(model_dir);
  m.cfg_ = Config::parse(mc);
  const auto ck = model::Checkpoint::open(model_dir, false);
  const unsigned hw = std::thread::hardware_concurrency();
  m.n_threads_ = static_cast<int>(std::min<unsigned>(32u, std::max<unsigned>(1u, hw)));

  m.embed_tokens_ = load_matrix(ck, "model.embed_tokens.weight");
  m.lm_head_ = load_matrix(ck, "lm_head.weight");
  m.norm_f_ = load_f32_vec(ck, "model.norm_f.weight");
  m.seam_entry_norm_ = load_f32_vec(ck, "model.loop_seam.entry_norm.weight");
  m.state_update_proj_ = load_matrix(ck, "model.state_update.proj.weight");
  m.state_update_bias_ = load_f32_vec(ck, "model.state_update.proj.bias");
  m.state_update_base_alpha_raw_ = load_f32_vec(ck, "model.state_update.base_alpha_raw");
  if (m.embed_tokens_.rows != m.cfg_.vocab || m.embed_tokens_.cols != m.cfg_.hidden ||
      m.lm_head_.rows != m.cfg_.vocab || m.lm_head_.cols != m.cfg_.hidden ||
      static_cast<int>(m.norm_f_.size()) != m.cfg_.hidden) {
    throw std::runtime_error("dory2: embed_tokens/lm_head/norm_f shape mismatch vs config.json");
  }

  // Load loop conditioner & loop seam projection weights once to precompute the 14-row tables.
  const auto lc_w0 = load_matrix(ck, "model.loop_conditioner.mlp.0.weight");
  const auto lc_b0 = load_f32_vec(ck, "model.loop_conditioner.mlp.0.bias");
  const auto lc_w2 = load_matrix(ck, "model.loop_conditioner.mlp.2.weight");
  const auto lc_b2 = load_f32_vec(ck, "model.loop_conditioner.mlp.2.bias");

  const auto seam_eg_w = load_matrix(ck, "model.loop_seam.entry_gamma.weight");
  const auto seam_eg_b = load_f32_vec(ck, "model.loop_seam.entry_gamma.bias");
  const auto seam_eb_w = load_matrix(ck, "model.loop_seam.entry_beta.weight");
  const auto seam_eb_b = load_f32_vec(ck, "model.loop_seam.entry_beta.bias");
  const auto seam_xg_w = load_matrix(ck, "model.loop_seam.exit_gate.weight");
  const auto seam_xg_b = load_f32_vec(ck, "model.loop_seam.exit_gate.bias");
  HostMatrix seam_im_w;
  std::vector<float> seam_im_b;
  if (m.cfg_.loop_input_mixing) {
    seam_im_w = load_matrix(ck, "model.loop_seam.input_mix.weight");
    seam_im_b = load_f32_vec(ck, "model.loop_seam.input_mix.bias");
  }

  const int kmax = m.cfg_.loop_conditioning_max_loops;
  const int cdim = m.cfg_.loop_conditioning_hidden_size;
  const int Hdim = m.cfg_.hidden;
  const int total_rows = m.cfg_.loop_table_rows();
  std::vector<std::vector<float>> cond_vecs(total_rows, std::vector<float>(cdim));
  m.seam_table_.resize(total_rows);

  for (int k = 1; k <= kmax; ++k) {
    const float budget = static_cast<float>(std::min(k, kmax)) / static_cast<float>(kmax);
    for (int step = 0; step <= k; ++step) {
      const int row = Config::loop_table_row(k, step);
      const float progress = (step < k) ? (static_cast<float>(step + 1) / static_cast<float>(k)) : 1.0f;
      std::vector<float> ep, eb;
      sinusoidal_embedding(progress, cdim, ep);
      sinusoidal_embedding(budget, cdim, eb);
      std::vector<float> inp(2 * cdim);
      std::memcpy(inp.data(), ep.data(), cdim * sizeof(float));
      std::memcpy(inp.data() + cdim, eb.data(), cdim * sizeof(float));

      std::vector<float> h0(cdim);
      linear_host(lc_w0, lc_b0.data(), inp.data(), h0.data(), 1);
      for (int i = 0; i < cdim; ++i) h0[i] = round_bf16(silu_f32(h0[i]));
      linear_host(lc_w2, lc_b2.data(), h0.data(), cond_vecs[row].data(), 1);

      auto &sr = m.seam_table_[row];
      sr.entry_scale.resize(Hdim);
      sr.entry_shift.resize(Hdim);
      sr.exit_gate.resize(Hdim);
      linear_host(seam_eg_w, seam_eg_b.data(), cond_vecs[row].data(), sr.entry_scale.data(), 1);
      linear_host(seam_eb_w, seam_eb_b.data(), cond_vecs[row].data(), sr.entry_shift.data(), 1);
      linear_host(seam_xg_w, seam_xg_b.data(), cond_vecs[row].data(), sr.exit_gate.data(), 1);
      const float prior = (step == 0) ? 1.0f : 0.0f;
      for (int i = 0; i < Hdim; ++i) {
        sr.entry_scale[i] = round_bf16(1.0f + sr.entry_scale[i]);
        sr.exit_gate[i] = round_bf16(prior + sr.exit_gate[i]);
      }
      if (m.cfg_.loop_input_mixing) {
        sr.input_mix.resize(Hdim);
        linear_host(seam_im_w, seam_im_b.data(), cond_vecs[row].data(), sr.input_mix.data(), 1);
      }
    }
  }

  m.layers_.resize(m.cfg_.layers);
  for (int li = 0; li < m.cfg_.layers; ++li) {
    auto &lw = m.layers_[li];
    const std::string p = "model.layers." + std::to_string(li);
    lw.norm = load_f32_vec(ck, p + ".norm.weight");

    if (m.cfg_.is_conditioned(li)) {
      const std::string lc = p + ".loop_conditioning";
      const auto gw = load_matrix(ck, lc + ".gamma_head.weight");
      const auto gb = load_f32_vec(ck, lc + ".gamma_head.bias");
      const auto bw = load_matrix(ck, lc + ".beta_head.weight");
      const auto bb = load_f32_vec(ck, lc + ".beta_head.bias");
      const auto xw = load_matrix(ck, lc + ".gate_head.weight");
      const auto xb = load_f32_vec(ck, lc + ".gate_head.bias");
      HostMatrix agw;
      std::vector<float> agb;
      if (m.cfg_.loop_adapter_rank > 0) {
        lw.lc_down = load_matrix(ck, lc + ".down_proj.weight");
        lw.lc_up = load_matrix(ck, lc + ".up_proj.weight");
        agw = load_matrix(ck, lc + ".adapter_gate.weight");
        agb = load_f32_vec(ck, lc + ".adapter_gate.bias");
      }
      lw.lc_table.resize(total_rows);
      for (int row = 0; row < total_rows; ++row) {
        auto &cr = lw.lc_table[row];
        cr.scale.resize(Hdim);
        cr.shift.resize(Hdim);
        cr.gate.resize(Hdim);
        linear_host(gw, gb.data(), cond_vecs[row].data(), cr.scale.data(), 1);
        linear_host(bw, bb.data(), cond_vecs[row].data(), cr.shift.data(), 1);
        linear_host(xw, xb.data(), cond_vecs[row].data(), cr.gate.data(), 1);
        for (int i = 0; i < Hdim; ++i) {
          cr.scale[i] = round_bf16(1.0f + cr.scale[i]);
          cr.gate[i] = round_bf16(1.0f + cr.gate[i]);
        }
        if (m.cfg_.loop_adapter_rank > 0) {
          cr.adapter_gate.resize(m.cfg_.loop_adapter_rank);
          linear_host(agw, agb.data(), cond_vecs[row].data(), cr.adapter_gate.data(), 1);
        }
      }
    }

    const std::string mx = p + ".mixer";
    if (m.cfg_.layer_kinds[li] == LayerKind::mlp) {
      lw.mlp_up = load_matrix(ck, mx + ".up_proj.weight");
      lw.mlp_down = load_matrix(ck, mx + ".down_proj.weight");
    } else if (m.cfg_.layer_kinds[li] == LayerKind::full_attention) {
      lw.attn_q = load_matrix(ck, mx + ".q_proj.weight");
      lw.attn_k = load_matrix(ck, mx + ".k_proj.weight");
      lw.attn_v = load_matrix(ck, mx + ".v_proj.weight");
      lw.attn_o = load_matrix(ck, mx + ".o_proj.weight");
    } else {
      lw.gdp_q = load_matrix(ck, mx + ".q_proj.weight");
      lw.gdp_k = load_matrix(ck, mx + ".k_proj.weight");
      lw.gdp_v = load_matrix(ck, mx + ".v_proj.weight");
      lw.gdp_z = load_matrix(ck, mx + ".z_proj.weight");
      lw.gdp_a = load_matrix(ck, mx + ".a_proj.weight");
      lw.gdp_b = load_matrix(ck, mx + ".b_proj.weight");
      lw.gdp_out = load_matrix(ck, mx + ".out_proj.weight");
      lw.gdp_conv_w = load_f32_vec(ck, mx + ".conv1d.weight");
      lw.gdp_A_log = load_f32_vec(ck, mx + ".A_log");
      lw.gdp_dt_bias = load_f32_vec(ck, mx + ".dt_bias");
      lw.gdp_norm_w = load_f32_vec(ck, mx + ".norm.weight");
    }
  }
  return m;
}

void HostModel::matmul(const HostMatrix &w, const float *bias, const float *x, float *y, int T) const {
  matmul_parallel(w, bias, x, y, T, n_threads_);
}

void HostModel::run_mlp(const float *h, float *m, int T, const LayerWeights &lw) const {
  const int inter = cfg_.intermediate_size;
  std::vector<float> up(static_cast<size_t>(T) * inter);
  matmul(lw.mlp_up, nullptr, h, up.data(), T);
  for (float &v : up) {
    const float r = v > 0.0f ? v : 0.0f;
    v = round_bf16(r * r);
  }
  matmul(lw.mlp_down, nullptr, up.data(), m, T);
}

void HostModel::run_attn(const float *h, float *m, int T, int li, int loop_slot,
                         HostState &state, int pos, const LayerWeights &lw) const {
  const int nh = cfg_.num_attention_heads;
  const int nkv = cfg_.num_key_value_heads;
  const int hd = cfg_.head_dim;
  const int qdim = nh * hd;
  const int kvdim = nkv * hd;
  const int rep = nh / nkv;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  std::vector<float> q(static_cast<size_t>(T) * qdim);
  std::vector<float> k_new(static_cast<size_t>(T) * kvdim);
  std::vector<float> v_new(static_cast<size_t>(T) * kvdim);
  matmul(lw.attn_q, nullptr, h, q.data(), T);
  matmul(lw.attn_k, nullptr, h, k_new.data(), T);
  matmul(lw.attn_v, nullptr, h, v_new.data(), T);

  const int eff_slot = (state.kv_mode == KvMode::last_loop && cfg_.is_recurrent_layer(li)) ? 0 : loop_slot;
  auto &kv = state.kv[li * 16 + eff_slot];
  const bool shared_last_loop = (state.kv_mode == KvMode::last_loop && cfg_.is_recurrent_layer(li));
  if (pos < 0 || (pos > 0 && (shared_last_loop ? (pos > kv.len) : (pos != kv.len)))) {
    throw std::runtime_error("dory2: invalid pos for KV cache update");
  }
  if (pos == 0) {
    kv.k = k_new;
    kv.v = v_new;
    kv.len = T;
  } else {
    kv.k.resize(static_cast<size_t>(pos + T) * kvdim);
    kv.v.resize(static_cast<size_t>(pos + T) * kvdim);
    std::memcpy(kv.k.data() + static_cast<size_t>(pos) * kvdim, k_new.data(),
                static_cast<size_t>(T) * kvdim * sizeof(float));
    std::memcpy(kv.v.data() + static_cast<size_t>(pos) * kvdim, v_new.data(),
                static_cast<size_t>(T) * kvdim * sizeof(float));
    kv.len = pos + T;
  }

  const int S = kv.len;
  std::vector<float> attn_out(static_cast<size_t>(T) * qdim, 0.0f);
  std::vector<float> scores(S);

  for (int t = 0; t < T; ++t) {
    const int max_s = pos + t;
    for (int head = 0; head < nh; ++head) {
      const int kvh = head / rep;
      const float *qrow = q.data() + static_cast<size_t>(t) * qdim + head * hd;
      float max_sc = -std::numeric_limits<float>::infinity();
      for (int s = 0; s <= max_s; ++s) {
        const float *krow = kv.k.data() + static_cast<size_t>(s) * kvdim + kvh * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; ++d) dot += qrow[d] * krow[d];
        scores[s] = dot * scale;
        if (scores[s] > max_sc) max_sc = scores[s];
      }
      float sum_exp = 0.0f;
      for (int s = 0; s <= max_s; ++s) {
        scores[s] = std::exp(scores[s] - max_sc);
        sum_exp += scores[s];
      }
      const float inv = 1.0f / sum_exp;
      float *orow = attn_out.data() + static_cast<size_t>(t) * qdim + head * hd;
      for (int d = 0; d < hd; ++d) orow[d] = 0.0f;
      for (int s = 0; s <= max_s; ++s) {
        const float p = scores[s] * inv;
        const float *vrow = kv.v.data() + static_cast<size_t>(s) * kvdim + kvh * hd;
        for (int d = 0; d < hd; ++d) orow[d] += p * vrow[d];
      }
      for (int d = 0; d < hd; ++d) orow[d] = round_bf16(orow[d]);
    }
  }
  matmul(lw.attn_o, nullptr, attn_out.data(), m, T);
}

void HostModel::run_gdp(const float *h, float *m, int T, int li, int loop_slot,
                        HostState &state, const LayerWeights &lw) const {
  const int M = cfg_.linear_num_householder;
  const int H = cfg_.linear_num_key_heads;
  const int HV = cfg_.linear_num_value_heads;
  const int K = cfg_.linear_key_head_dim;
  const int V = cfg_.linear_value_head_dim;
  const int vdim = cfg_.gdp_value_dim();
  const int kdim = cfg_.gdp_key_dim();
  const int conv_dim = cfg_.gdp_conv_dim();
  const int cw = cfg_.linear_conv_kernel_dim;

  std::vector<float> v_all(static_cast<size_t>(T) * M * vdim);
  std::vector<float> k_all(static_cast<size_t>(T) * M * kdim);
  std::vector<float> q_all(static_cast<size_t>(T) * kdim);
  std::vector<float> z_all(static_cast<size_t>(T) * vdim);
  std::vector<float> b_all(static_cast<size_t>(T) * M * HV);
  std::vector<float> a_all(static_cast<size_t>(T) * HV);

  matmul(lw.gdp_v, nullptr, h, v_all.data(), T);
  matmul(lw.gdp_k, nullptr, h, k_all.data(), T);
  matmul(lw.gdp_q, nullptr, h, q_all.data(), T);
  matmul(lw.gdp_z, nullptr, h, z_all.data(), T);
  matmul(lw.gdp_b, nullptr, h, b_all.data(), T);
  matmul(lw.gdp_a, nullptr, h, a_all.data(), T);

  // Assemble mixed = [v, k, q] per token
  std::vector<float> mixed(static_cast<size_t>(T) * conv_dim);
  for (int t = 0; t < T; ++t) {
    float *dst = mixed.data() + static_cast<size_t>(t) * conv_dim;
    std::memcpy(dst, v_all.data() + static_cast<size_t>(t) * M * vdim, M * vdim * sizeof(float));
    std::memcpy(dst + M * vdim, k_all.data() + static_cast<size_t>(t) * M * kdim, M * kdim * sizeof(float));
    std::memcpy(dst + M * vdim + M * kdim, q_all.data() + static_cast<size_t>(t) * kdim, kdim * sizeof(float));
  }

  auto &gs = state.gdp[li * 16 + loop_slot];
  if (gs.conv.empty()) {
    gs.conv.assign(static_cast<size_t>(conv_dim) * (cw - 1), 0.0f);
    gs.ssm.assign(static_cast<size_t>(HV) * V * K, 0.0f);
  }

  // Causal depthwise conv1d (kernel=cw) + SiLU
  std::vector<float> conv_out(static_cast<size_t>(T) * conv_dim);
  for (int t = 0; t < T; ++t) {
    const float *xcur = mixed.data() + static_cast<size_t>(t) * conv_dim;
    float *ycur = conv_out.data() + static_cast<size_t>(t) * conv_dim;
    for (int c = 0; c < conv_dim; ++c) {
      float *hist = gs.conv.data() + static_cast<size_t>(c) * (cw - 1);
      const float *wrow = lw.gdp_conv_w.data() + static_cast<size_t>(c) * cw;
      float acc = 0.0f;
      for (int k = 0; k < cw - 1; ++k) acc += hist[k] * wrow[k];
      acc += xcur[c] * wrow[cw - 1];
      ycur[c] = silu_f32(acc);
      for (int k = 0; k < cw - 2; ++k) hist[k] = hist[k + 1];
      hist[cw - 2] = xcur[c];
    }
  }

  std::vector<float> ssm_out(static_cast<size_t>(T) * vdim);
  for (int t = 0; t < T; ++t) {
    gdp_recurrence_token(conv_out.data() + static_cast<size_t>(t) * conv_dim,
                         b_all.data() + static_cast<size_t>(t) * M * HV,
                         a_all.data() + static_cast<size_t>(t) * HV,
                         lw.gdp_A_log.data(), lw.gdp_dt_bias.data(),
                         gs.ssm.data(),
                         ssm_out.data() + static_cast<size_t>(t) * vdim,
                         M, H, HV, K, V);
  }

  std::vector<float> normed(static_cast<size_t>(T) * vdim);
  const int gsize = cfg_.gdp_norm_group_size();
  for (int t = 0; t < T; ++t) {
    gated_group_rms_norm_f32(ssm_out.data() + static_cast<size_t>(t) * vdim,
                             z_all.data() + static_cast<size_t>(t) * vdim,
                             lw.gdp_norm_w.data(),
                             normed.data() + static_cast<size_t>(t) * vdim,
                             vdim, gsize, cfg_.rms_eps);
  }
  matmul(lw.gdp_out, nullptr, normed.data(), m, T);
}

void HostModel::run_layer(std::vector<float> &x, int T, int li, int loop_slot, HostState &state,
                          int pos, const SublayerCondRow *cond) const {
  const int H = cfg_.hidden;
  const auto &lw = layers_[li];
  std::vector<float> h(static_cast<size_t>(T) * H);
  for (int t = 0; t < T; ++t) {
    rms_norm_f32(x.data() + static_cast<size_t>(t) * H, lw.norm.data(),
                 h.data() + static_cast<size_t>(t) * H, H, cfg_.rms_eps);
  }
  if (cond != nullptr) {
    for (int t = 0; t < T; ++t) {
      float *hr = h.data() + static_cast<size_t>(t) * H;
      for (int i = 0; i < H; ++i) hr[i] = round_bf16(cond->scale[i] * hr[i] + cond->shift[i]);
    }
    if (cfg_.loop_adapter_rank > 0) {
      const int R = cfg_.loop_adapter_rank;
      std::vector<float> down(static_cast<size_t>(T) * R);
      std::vector<float> up(static_cast<size_t>(T) * H);
      matmul(lw.lc_down, nullptr, h.data(), down.data(), T);
      for (int t = 0; t < T; ++t) {
        float *dr = down.data() + static_cast<size_t>(t) * R;
        for (int r = 0; r < R; ++r) dr[r] = round_bf16(cond->adapter_gate[r] * dr[r]);
      }
      matmul(lw.lc_up, nullptr, down.data(), up.data(), T);
      for (size_t i = 0; i < h.size(); ++i) h[i] = round_bf16(h[i] + up[i]);
    }
  }
  std::vector<float> m(static_cast<size_t>(T) * H);
  if (cfg_.layer_kinds[li] == LayerKind::mlp) {
    run_mlp(h.data(), m.data(), T, lw);
  } else if (cfg_.layer_kinds[li] == LayerKind::full_attention) {
    run_attn(h.data(), m.data(), T, li, loop_slot, state, pos, lw);
  } else {
    run_gdp(h.data(), m.data(), T, li, loop_slot, state, lw);
  }
  if (cond != nullptr) {
    for (int t = 0; t < T; ++t) {
      float *mr = m.data() + static_cast<size_t>(t) * H;
      float *xr = x.data() + static_cast<size_t>(t) * H;
      for (int i = 0; i < H; ++i) xr[i] = round_bf16(xr[i] + round_bf16(mr[i] * cond->gate[i]));
    }
  } else {
    for (size_t i = 0; i < x.size(); ++i) x[i] = round_bf16(x[i] + m[i]);
  }
}

std::vector<float> HostModel::forward(const std::vector<int> &tokens, HostState &state,
                                      int pos, int num_loops, HostTaps *taps) const {
  if (tokens.empty()) throw std::runtime_error("dory2::HostModel::forward: empty tokens");
  if (num_loops < 1 || num_loops > cfg_.loop_conditioning_max_loops) {
    throw std::runtime_error("dory2::HostModel::forward: num_loops out of range");
  }
  const int T = static_cast<int>(tokens.size());
  const int H = cfg_.hidden;

  std::vector<float> h(static_cast<size_t>(T) * H);
  for (int t = 0; t < T; ++t) {
    lookup_embed_row(embed_tokens_, tokens[t], h.data() + static_cast<size_t>(t) * H);
  }

  auto save_tap = [&](std::vector<float> &dst, const std::vector<float> &src) {
    dst.assign(src.begin() + static_cast<ptrdiff_t>(T - 1) * H, src.end());
  };

  // 1. Prelude (layers 0 .. n_input_layers - 1)
  for (int li = 0; li < cfg_.n_input_layers; ++li) {
    run_layer(h, T, li, 0, state, pos, nullptr);
    if (taps) {
      if (li == 0) save_tap(taps->after_L0, h);
      if (li == 5) save_tap(taps->after_L5, h);
      if (li == cfg_.n_input_layers - 1) save_tap(taps->after_L13, h);
    }
  }

  // 2. Recurrent core (layers n_input .. n_input + n_rec - 1) x num_loops
  const std::vector<float> input_h = h;
  std::vector<float> cur_state = h;
  std::vector<float> loop_input(static_cast<size_t>(T) * H);
  std::vector<float> su_logits(static_cast<size_t>(T) * H);

  for (int step = 0; step < num_loops; ++step) {
    const int row = Config::loop_table_row(num_loops, step);
    const auto &seam = seam_table_[row];
    for (size_t i = 0; i < loop_input.size(); ++i) {
      loop_input[i] = round_bf16(cur_state[i] + input_h[i]);
    }
    std::vector<float> x = loop_input;
    if (step > 0) {
      for (int t = 0; t < T; ++t) {
        std::vector<float> en(H);
        rms_norm_f32(loop_input.data() + static_cast<size_t>(t) * H, seam_entry_norm_.data(),
                     en.data(), H, cfg_.rms_eps);
        float *xr = x.data() + static_cast<size_t>(t) * H;
        const float *ihr = input_h.data() + static_cast<size_t>(t) * H;
        for (int i = 0; i < H; ++i) {
          float v = seam.entry_scale[i] * en[i] + seam.entry_shift[i];
          if (cfg_.loop_input_mixing) v += seam.input_mix[i] * ihr[i];
          xr[i] = round_bf16(v);
        }
      }
    }
    for (int li = cfg_.n_input_layers; li < cfg_.n_input_layers + cfg_.n_recurrent_layers; ++li) {
      run_layer(x, T, li, step, state, pos, &layers_[li].lc_table[row]);
    }
    // StateUpdate + Seam exit
    matmul(state_update_proj_, state_update_bias_.data(), loop_input.data(), su_logits.data(), T);
    for (int t = 0; t < T; ++t) {
      float *sr = cur_state.data() + static_cast<size_t>(t) * H;
      const float *xr = x.data() + static_cast<size_t>(t) * H;
      const float *lr = su_logits.data() + static_cast<size_t>(t) * H;
      for (int i = 0; i < H; ++i) {
        const float beta = sigmoid_f32(lr[i]) * softplus_f32(state_update_base_alpha_raw_[i]);
        const float ns = round_bf16(sr[i] + beta * (xr[i] - sr[i]));
        sr[i] = round_bf16(sr[i] + seam.exit_gate[i] * (ns - sr[i]));
      }
    }
    if (taps) {
      if (step == 0) save_tap(taps->after_loop0_state, cur_state);
      if (step == num_loops - 1) save_tap(taps->after_loop_final_state, cur_state);
    }
  }

  // 3. Coda (layers n_input + n_rec .. layers - 1) conditioned on step == num_loops
  const int coda_row = Config::loop_table_row(num_loops, num_loops);
  h = std::move(cur_state);
  for (int li = cfg_.n_input_layers + cfg_.n_recurrent_layers; li < cfg_.layers; ++li) {
    run_layer(h, T, li, 0, state, pos, &layers_[li].lc_table[coda_row]);
  }

  // 4. Final RMSNorm + lm_head on last token
  std::vector<float> last_norm(H);
  rms_norm_f32(h.data() + static_cast<size_t>(T - 1) * H, norm_f_.data(), last_norm.data(), H, cfg_.rms_eps);
  if (taps) taps->after_norm_f = last_norm;

  std::vector<float> logits(cfg_.vocab);
  // Compute lm_head in full FP32 without final BF16 rounding of logits
  const int V = cfg_.vocab;
  const int C = lm_head_.cols;
  const int groups = C / 32;
  const int half_c = C / 2;
  auto lm_worker = [&](int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
      if (lm_head_.fmt == WeightFormat::bf16) {
        logits[r] = dot_row_bf16(lm_head_.bf16.data() + static_cast<size_t>(r) * C, last_norm.data(), C);
      } else if (lm_head_.fmt == WeightFormat::q8_0) {
        logits[r] = dot_row_q8(lm_head_.q8.data() + static_cast<size_t>(r) * C,
                               lm_head_.scale.data() + static_cast<size_t>(r) * groups, last_norm.data(), C);
      } else {
        logits[r] = dot_row_w4(lm_head_.w4.data() + static_cast<size_t>(r) * half_c,
                               lm_head_.scale.data() + static_cast<size_t>(r) * groups, last_norm.data(), C);
      }
    }
  };
  const int threads = std::max(1, std::min(n_threads_, 32));
  std::vector<std::thread> pool;
  pool.reserve(threads);
  const int chunk = (V + threads - 1) / threads;
  for (int ti = 0; ti < threads; ++ti) {
    const int r0 = ti * chunk;
    const int r1 = std::min(V, r0 + chunk);
    if (r0 < r1) pool.emplace_back(lm_worker, r0, r1);
  }
  for (auto &th : pool) th.join();
  return logits;
}

void pack_dory2_q8_vnni(const int8_t *q8, const uint16_t *sc, int rows, int cols,
                        std::vector<int8_t> &q8_out, std::vector<uint16_t> &sc_out) {
  if (rows <= 0 || cols <= 0 || (rows % 16) != 0 || (cols % 32) != 0) {
    throw std::invalid_argument("pack_dory2_q8_vnni: requires rows%16==0 && cols%32==0");
  }
  const int ntiles = rows / 16;
  const int ng = cols / 32;
  q8_out.resize(static_cast<size_t>(rows) * cols);
  sc_out.resize(static_cast<size_t>(rows) * ng);
  for (int g = 0; g < ng; ++g) {
    for (int t = 0; t < ntiles; ++t) {
      uint16_t *sdst = sc_out.data() + (static_cast<size_t>(g) * ntiles + t) * 16;
      int8_t *bdst0 = q8_out.data() + ((static_cast<size_t>(g) * ntiles + t) * 2 + 0) * 256;
      int8_t *bdst1 = bdst0 + 256;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = t * 16 + lane;
        sdst[lane] = sc[static_cast<size_t>(r) * ng + g];
        const int8_t *src = q8 + static_cast<size_t>(r) * cols + static_cast<size_t>(g) * 32;
        for (int kp = 0; kp < 8; ++kp) {
          bdst0[kp * 32 + lane * 2 + 0] = src[kp * 2 + 0];
          bdst0[kp * 32 + lane * 2 + 1] = src[kp * 2 + 1];
          bdst1[kp * 32 + lane * 2 + 0] = src[16 + kp * 2 + 0];
          bdst1[kp * 32 + lane * 2 + 1] = src[16 + kp * 2 + 1];
        }
      }
    }
  }
}

void pack_dory2_w4_vnni(const uint8_t *w4, const uint16_t *sc, int rows, int cols,
                        std::vector<uint8_t> &w4_out, std::vector<uint16_t> &sc_out) {
  if (rows <= 0 || cols <= 0 || (rows % 16) != 0 || (cols % 32) != 0) {
    throw std::invalid_argument("pack_dory2_w4_vnni: requires rows%16==0 && cols%32==0");
  }
  const int ntiles = rows / 16;
  const int ng = cols / 32;
  const int half_cols = cols / 2;
  w4_out.resize(static_cast<size_t>(rows) * half_cols);
  sc_out.resize(static_cast<size_t>(rows) * ng);
  for (int g = 0; g < ng; ++g) {
    for (int t = 0; t < ntiles; ++t) {
      uint16_t *sdst = sc_out.data() + (static_cast<size_t>(g) * ntiles + t) * 16;
      uint8_t *bdst0 = w4_out.data() + ((static_cast<size_t>(g) * ntiles + t) * 2 + 0) * 128;
      uint8_t *bdst1 = bdst0 + 128;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = t * 16 + lane;
        sdst[lane] = sc[static_cast<size_t>(r) * ng + g];
        const uint8_t *src = w4 + static_cast<size_t>(r) * half_cols + static_cast<size_t>(g) * 16;
        for (int kp = 0; kp < 8; ++kp) {
          bdst0[kp * 16 + lane] = src[kp];
          bdst1[kp * 16 + lane] = src[8 + kp];
        }
      }
    }
  }
}

void pack_dory2_bf16_vnni(const uint16_t *bf, int rows, int cols, std::vector<uint16_t> &bf_out) {
  if (rows <= 0 || cols <= 0 || (rows % 16) != 0 || (cols % 32) != 0) {
    throw std::invalid_argument("pack_dory2_bf16_vnni: requires rows%16==0 && cols%32==0");
  }
  const int ntiles = rows / 16;
  const int ng = cols / 32;
  bf_out.resize(static_cast<size_t>(rows) * cols);
  for (int g = 0; g < ng; ++g) {
    for (int t = 0; t < ntiles; ++t) {
      uint16_t *bdst0 = bf_out.data() + ((static_cast<size_t>(g) * ntiles + t) * 2 + 0) * 256;
      uint16_t *bdst1 = bdst0 + 256;
      for (int lane = 0; lane < 16; ++lane) {
        const int r = t * 16 + lane;
        const uint16_t *src = bf + static_cast<size_t>(r) * cols + static_cast<size_t>(g) * 32;
        for (int kp = 0; kp < 8; ++kp) {
          bdst0[kp * 32 + lane * 2 + 0] = src[kp * 2 + 0];
          bdst0[kp * 32 + lane * 2 + 1] = src[kp * 2 + 1];
          bdst1[kp * 32 + lane * 2 + 0] = src[16 + kp * 2 + 0];
          bdst1[kp * 32 + lane * 2 + 1] = src[16 + kp * 2 + 1];
        }
      }
    }
  }
}

}  // namespace xenithium::arch::dory2
