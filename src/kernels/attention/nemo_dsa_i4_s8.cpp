// B-Line, built on Niluthon's Xenithium (Apache-2.0).
// 128-GRF Zero-Spill kTile=32 Full-s8x8 (BOTH Q@K^T AND P@V!) Direct-Register INT4 DSA Prefill Attention.
// - Q@K^T: 4x s8x8 DPAS per 32 keys (156 TFLOP/s, zero per-element K float dequant!).
// - Softmax: 1 barrier per 32 keys (2x fewer barriers & 2x fewer O *= alpha rescales vs kTile=16!).
// - P@V:   4x s8x8 DPAS per 32 keys (156 TFLOP/s, 2x faster than bf16 DPAS; zero per-element V float dequant!).
#include "xenithium/kernels/attention/nemo_dsa_xmx.hpp"

#include <sycl/ext/intel/esimd.hpp>

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <algorithm>
#include <limits>

#include "attention/topk_wg.hpp"

namespace xenithium::kernels::nemo_dsa {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kDsaDim = 256;
constexpr int kDsaTop = 2048;
constexpr int kDsaPartial = kDsaDim + 2;
constexpr float kScaleLog2e = (1.0f / 16.0f) * 1.4426950408889634f;

class NemoAttendI4S8T32K;
class NemoAttendI4S8RedK;

template <class T, int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<T, N> sld(uint32_t off) {
  constexpr int P = 256 / static_cast<int>(sizeof(T));
  if constexpr (N <= P) {
    return esimd::slm_block_load<T, N>(off);
  } else {
    esimd::simd<T, N> v;
#pragma unroll
    for (int k = 0; k < N / P; ++k)
      v.template select<P, 1>(k * P) = esimd::slm_block_load<T, P>(off + static_cast<uint32_t>(k * 256));
    return v;
  }
}

template <class T, int N>
SYCL_ESIMD_FUNCTION inline void sst(uint32_t off, esimd::simd<T, N> v) {
  constexpr int P = 256 / static_cast<int>(sizeof(T));
  if constexpr (N <= P) {
    esimd::slm_block_store<T, N>(off, v);
  } else {
#pragma unroll
    for (int k = 0; k < N / P; ++k)
      esimd::slm_block_store<T, P>(off + static_cast<uint32_t>(k * 256), v.template select<P, 1>(k * P));
  }
}

SYCL_ESIMD_FUNCTION inline esimd::simd<int8_t, 64> unpack_i4_64_i8(esimd::simd<uint8_t, 32> raw) {
  const esimd::simd<int8_t, 32> lo = esimd::simd<int8_t, 32>((raw & uint8_t(15)) ^ uint8_t(8)) - int8_t(8);
  const esimd::simd<int8_t, 32> hi = esimd::simd<int8_t, 32>(((raw >> 4) & uint8_t(15)) ^ uint8_t(8)) - int8_t(8);
  esimd::simd<int8_t, 64> out;
  out.template select<32, 2>(0) = lo;
  out.template select<32, 2>(1) = hi;
  return out;
}

}  // namespace

void attend_i4_s8_128(sycl::queue &q, const float *query, KvView kv, const int32_t *selected, int pos_imm,
                      int lh, int rows, int nsplit, float *partials, bf16 *result_bf16) {
  constexpr int kNW = 4;
  constexpr int kDPT = kDsaDim / kNW;  // 64 dims per thread
  constexpr int kDB = kDPT / 16;       // 4 output blocks of 16 dims
  const int h_groups = (lh + 7) / 8;
  const uint8_t *k_base = static_cast<const uint8_t *>(kv.keys);
  const uint8_t *v_base = static_cast<const uint8_t *>(kv.values);
  const bf16 *ks_base = static_cast<const bf16 *>(kv.ks);
  const bf16 *vs_base = static_cast<const bf16 *>(kv.vs);
  const size_t base_off = kv.base_off;
  const size_t n_wg = static_cast<size_t>(rows) * static_cast<size_t>(h_groups) * static_cast<size_t>(nsplit);

  q.parallel_for<NemoAttendI4S8T32K>(
      sycl::nd_range<1>(n_wg * kNW, kNW), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        // Double-buffered 2 x (4 w x 256 float) = 8192 B SLM for 32-key score partials -> 1 barrier per 32 keys!
        esimd::slm_init<8192>();

        const int wg = static_cast<int>(it.get_group(0));
        const int w = static_cast<int>(it.get_local_id(0));
        const int sp = wg % nsplit;
        const int rhg = wg / nsplit;
        const int hg = rhg % h_groups;
        const int row = rhg / h_groups;
        const int h0 = hg * 8;
        const int h_cnt = (lh - h0 < 8) ? (lh - h0) : 8;
        const int d0 = w * kDPT;
        const size_t w_byte = static_cast<size_t>(w) * 32u;

        const int count = selected ? kDsaTop : (pos_imm + row + 1);
        const int tiles_total = (count + 31) / 32;
        const int tile_beg = (sp * tiles_total) / nsplit;
        const int tile_end = ((sp + 1) * tiles_total) / nsplit;

        // Quantize Q[8 heads][64 dims] -> Qs_i8[2 db][8 h][32 d] (8 GRFs) + q_sc[8]
        esimd::simd<int8_t, 512> Qs_i8(0);
        esimd::simd<float, 8> q_sc(0.f);
#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh < h_cnt) {
            const float *qp = query + (static_cast<size_t>(row) * lh + h0 + hh) * kDsaDim + d0;
            const esimd::simd<float, 64> qf = esimd::block_load<float, 64>(qp);
            const float amax = esimd::hmax<float>(esimd::abs(qf));
            if (amax > 0.f) {
              const float sc = amax * (1.f / 127.f);
              const float inv = esimd::div_ieee(127.f, amax);
              q_sc[hh] = sc;
              esimd::simd<float, 64> qt = esimd::rnde<float, 64>(qf * inv);
              qt = esimd::max(esimd::min(qt, 127.f), -127.f);
              esimd::simd<int8_t, 64> q8(qt);
              Qs_i8.template select<32, 1>(0 * 256 + hh * 32) = q8.template select<32, 1>(0);
              Qs_i8.template select<32, 1>(1 * 256 + hh * 32) = q8.template select<32, 1>(32);
            }
          }
        }

        esimd::simd<float, kDB * 128> O(0.f);  // 32 GRFs
        esimd::simd<float, 8> m_state(-std::numeric_limits<float>::infinity());
        esimd::simd<float, 8> l_state(0.f);
        const esimd::simd<int32_t, 32> lane_i(0, 1);
        const int32_t *sel_row = selected ? (selected + static_cast<size_t>(row) * (kDsaTop + 1)) : nullptr;

        for (int tl = tile_beg; tl < tile_end; ++tl) {
          const int t0 = tl * 32;
          const int n_valid = (count - t0 < 32) ? (count - t0) : 32;

          esimd::simd<int32_t, 32> idx;
          if (sel_row) {
            if (n_valid == 32) {
              idx = esimd::block_load<int32_t, 32>(sel_row + t0);
            } else {
              idx = 0;
              for (int k = 0; k < n_valid; ++k)
                idx[k] = sel_row[t0 + k];
            }
          } else {
            idx = lane_i + t0;
          }

          // 1. Q @ K^T for 32 keys (2 halves of 16 keys -> 4 s8x8 DPAS total, 16 GRFs reused across halves!)
          const uint32_t s_base = static_cast<uint32_t>((tl & 1) * 4096);
          esimd::simd<float, 256> sp_all(0.f);  // [8 h][32 k]
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int h_off = half * 16;
            const int nv_h = (n_valid - h_off > 16) ? 16 : ((n_valid > h_off) ? (n_valid - h_off) : 0);
            esimd::simd<uint32_t, 256> k_vnni_u32(0u);
            esimd::simd<float, 16> sc_k(0.f);
            if (nv_h == 16) {
#pragma unroll
              for (int g4 = 0; g4 < 4; ++g4) {
                const int tk0 = g4 * 4;
                const size_t tp0 = base_off + static_cast<size_t>(idx[h_off + tk0 + 0]);
                const size_t tp1 = base_off + static_cast<size_t>(idx[h_off + tk0 + 1]);
                const size_t tp2 = base_off + static_cast<size_t>(idx[h_off + tk0 + 2]);
                const size_t tp3 = base_off + static_cast<size_t>(idx[h_off + tk0 + 3]);
                const auto r0 = esimd::block_load<uint8_t, 32>(k_base + tp0 * 128u + w_byte);
                const auto r1 = esimd::block_load<uint8_t, 32>(k_base + tp1 * 128u + w_byte);
                const auto r2 = esimd::block_load<uint8_t, 32>(k_base + tp2 * 128u + w_byte);
                const auto r3 = esimd::block_load<uint8_t, 32>(k_base + tp3 * 128u + w_byte);
                sc_k[tk0 + 0] = static_cast<float>(ks_base[tp0 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 1] = static_cast<float>(ks_base[tp1 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 2] = static_cast<float>(ks_base[tp2 * 4u + static_cast<size_t>(w)]);
                sc_k[tk0 + 3] = static_cast<float>(ks_base[tp3 * 4u + static_cast<size_t>(w)]);
                auto pack_one = [&](esimd::simd<uint8_t, 32> raw, int tk) SYCL_ESIMD_FUNCTION {
                  esimd::simd<int8_t, 64> ki8 = unpack_i4_64_i8(raw);
                  auto ku = ki8.template bit_cast_view<uint32_t>().read();
                  k_vnni_u32.template select<8, 16>(0 * 128 + tk) = ku.template select<8, 1>(0);
                  k_vnni_u32.template select<8, 16>(1 * 128 + tk) = ku.template select<8, 1>(8);
                };
                pack_one(r0, tk0 + 0);
                pack_one(r1, tk0 + 1);
                pack_one(r2, tk0 + 2);
                pack_one(r3, tk0 + 3);
              }
            } else if (nv_h > 0) {
#pragma unroll
              for (int tk = 0; tk < 16; ++tk) {
                if (tk < nv_h) {
                  const size_t tp = base_off + static_cast<size_t>(idx[h_off + tk]);
                  const auto raw = esimd::block_load<uint8_t, 32>(k_base + tp * 128u + w_byte);
                  sc_k[tk] = static_cast<float>(ks_base[tp * 4u + static_cast<size_t>(w)]);
                  esimd::simd<int8_t, 64> ki8 = unpack_i4_64_i8(raw);
                  auto ku = ki8.template bit_cast_view<uint32_t>().read();
                  k_vnni_u32.template select<8, 16>(0 * 128 + tk) = ku.template select<8, 1>(0);
                  k_vnni_u32.template select<8, 16>(1 * 128 + tk) = ku.template select<8, 1>(8);
                }
              }
            }
            esimd::simd<int32_t, 128> sp_i32(0);
#pragma unroll
            for (int db = 0; db < 2; ++db) {
              esimd::simd<uint32_t, 128> kv_db = k_vnni_u32.template select<128, 1>(db * 128);
              esimd::simd<int8_t, 512> B = kv_db.template bit_cast_view<int8_t>().read();
              sp_i32 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                  sp_i32, B, Qs_i8.template select<256, 1>(db * 256).read());
            }
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
              sp_all.template select<16, 1>(hh * 32 + h_off) =
                  esimd::simd<float, 16>(sp_i32.template select<16, 1>(hh * 16)) * (sc_k * float(q_sc[hh]));
          }
          sst<float, 256>(s_base + static_cast<uint32_t>(w * 1024), sp_all);
          esimd::barrier();  // ONLY 1 BARRIER PER 32 KEYS!

          // 2. Load sc_v[32] & online softmax over 32 keys -> quantize P*sc_v to P_i8[8 h][32 k] (4 GRFs) + p_sc[8]!
          esimd::simd<float, 32> sc_v(0.f);
          if (n_valid == 32) {
#pragma unroll
            for (int tk = 0; tk < 32; ++tk)
              sc_v[tk] = static_cast<float>(vs_base[(base_off + static_cast<size_t>(idx[tk])) * 4u + static_cast<size_t>(w)]);
          } else {
#pragma unroll
            for (int tk = 0; tk < 32; ++tk)
              if (tk < n_valid)
                sc_v[tk] = static_cast<float>(vs_base[(base_off + static_cast<size_t>(idx[tk])) * 4u + static_cast<size_t>(w)]);
          }

          esimd::simd<float, 256> S =
              (sld<float, 256>(s_base + 0) + sld<float, 256>(s_base + 1024) +
               sld<float, 256>(s_base + 2048) + sld<float, 256>(s_base + 3072)) * kScaleLog2e;
          const esimd::simd_mask<32> vm = lane_i < n_valid;
          esimd::simd<int8_t, 256> P_i8(0);
          esimd::simd<float, 8> p_sc(0.f);
#pragma unroll
          for (int hh = 0; hh < 8; ++hh) {
            esimd::simd<float, 32> sh = S.template select<32, 1>(hh * 32);
            if (n_valid < 32)
              sh.merge(esimd::simd<float, 32>(-std::numeric_limits<float>::infinity()), !vm);
            const float mt = esimd::hmax<float, float, 32>(sh);
            if (mt > -1e30f) {
              const float m_old = float(m_state[hh]);
              const float m_new = (m_old > mt) ? m_old : mt;
              const float alpha = (m_old > -1e30f) ? esimd::exp2(esimd::simd<float, 1>(m_old - m_new))[0] : 0.f;
              esimd::simd<float, 32> p = esimd::exp2(sh - m_new);
              if (n_valid < 32)
                p.merge(esimd::simd<float, 32>(0.f), !vm);
              const float l_tile = esimd::reduce<float>(p, std::plus<>{});
              m_state[hh] = m_new;
              l_state[hh] = float(l_state[hh]) * alpha + l_tile;
#pragma unroll
              for (int db = 0; db < kDB; ++db)
                O.template select<16, 1>(db * 128 + hh * 16) *= alpha;
              const esimd::simd<float, 32> pv = p * sc_v;
              const float pamax = esimd::hmax<float>(esimd::abs(pv));
              if (pamax > 0.f) {
                p_sc[hh] = pamax * (1.f / 127.f);
                const float invp = esimd::div_ieee(127.f, pamax);
                esimd::simd<float, 32> pq = esimd::rnde<float, 32>(pv * invp);
                pq = esimd::max(esimd::min(pq, 127.f), -127.f);
                P_i8.template select<32, 1>(hh * 32) = esimd::simd<int8_t, 32>(pq);
              }
            }
          }

          // 3. Batched 4-way V load -> VNNI int8 [4 db][8 k4][16 n][4 k_in] (32 GRFs) -> 4 s8x8 DPAS (156 TFLOP/s!!)!
          esimd::simd<int8_t, kDB * 512> Vb_i8(0);
          if (n_valid == 32) {
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
              const int tk0 = k4 * 4;
              const size_t tp0 = base_off + static_cast<size_t>(idx[tk0 + 0]);
              const size_t tp1 = base_off + static_cast<size_t>(idx[tk0 + 1]);
              const size_t tp2 = base_off + static_cast<size_t>(idx[tk0 + 2]);
              const size_t tp3 = base_off + static_cast<size_t>(idx[tk0 + 3]);
              const auto r0 = esimd::block_load<uint8_t, 32>(v_base + tp0 * 128u + w_byte);
              const auto r1 = esimd::block_load<uint8_t, 32>(v_base + tp1 * 128u + w_byte);
              const auto r2 = esimd::block_load<uint8_t, 32>(v_base + tp2 * 128u + w_byte);
              const auto r3 = esimd::block_load<uint8_t, 32>(v_base + tp3 * 128u + w_byte);
              esimd::simd<int8_t, 64> v0 = unpack_i4_64_i8(r0);
              esimd::simd<int8_t, 64> v1 = unpack_i4_64_i8(r1);
              esimd::simd<int8_t, 64> v2 = unpack_i4_64_i8(r2);
              esimd::simd<int8_t, 64> v3 = unpack_i4_64_i8(r3);
#pragma unroll
              for (int db = 0; db < kDB; ++db) {
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 0) = v0.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 1) = v1.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 2) = v2.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 3) = v3.template select<16, 1>(db * 16);
              }
            }
          } else {
#pragma unroll
            for (int k4 = 0; k4 < 8; ++k4) {
              const int tk0 = k4 * 4;
              esimd::simd<int8_t, 64> v0(0), v1(0), v2(0), v3(0);
              if (tk0 + 0 < n_valid) v0 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 0])) * 128u + w_byte));
              if (tk0 + 1 < n_valid) v1 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 1])) * 128u + w_byte));
              if (tk0 + 2 < n_valid) v2 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 2])) * 128u + w_byte));
              if (tk0 + 3 < n_valid) v3 = unpack_i4_64_i8(esimd::block_load<uint8_t, 32>(v_base + (base_off + static_cast<size_t>(idx[tk0 + 3])) * 128u + w_byte));
#pragma unroll
              for (int db = 0; db < kDB; ++db) {
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 0) = v0.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 1) = v1.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 2) = v2.template select<16, 1>(db * 16);
                Vb_i8.template select<16, 4>(db * 512 + k4 * 64 + 3) = v3.template select<16, 1>(db * 16);
              }
            }
          }
#pragma unroll
          for (int db = 0; db < kDB; ++db) {
            esimd::simd<int32_t, 128> oc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(
                esimd::simd<int32_t, 128>(0), Vb_i8.template select<512, 1>(db * 512).read(), P_i8);
#pragma unroll
            for (int hh = 0; hh < 8; ++hh)
              O.template select<16, 1>(db * 128 + hh * 16) +=
                  esimd::simd<float, 16>(oc.template select<16, 1>(hh * 16)) * float(p_sc[hh]);
          }
        }

#pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
          if (hh >= h_cnt)
            break;
          esimd::simd<float, kDPT> oh;
#pragma unroll
          for (int db = 0; db < kDB; ++db)
            oh.template select<16, 1>(db * 16) = O.template select<16, 1>(db * 128 + hh * 16);
          const int head_idx = row * lh + h0 + hh;
          if (nsplit == 1) {
            const float inv_l = (float(l_state[hh]) > 0.f) ? (1.0f / float(l_state[hh])) : 0.f;
            esimd::block_store<bf16, kDPT>(result_bf16 + static_cast<size_t>(head_idx) * kDsaDim + d0,
                                           esimd::simd<bf16, kDPT>(oh * inv_l));
          } else {
            float *part = partials + static_cast<size_t>(head_idx * nsplit + sp) * kDsaPartial;
            esimd::block_store<float, kDPT>(part + d0, oh);
            if (w == 0) {
              part[kDsaDim] = float(m_state[hh]) * 0.6931471805599453f;
              part[kDsaDim + 1] = float(l_state[hh]);
            }
          }
        }
      });

  if (nsplit == 1)
    return;

  q.parallel_for<NemoAttendI4S8RedK>(sycl::range<1>(static_cast<size_t>(rows) * lh * kDsaDim), [=](sycl::id<1> id) {
    const size_t i = id[0];
    const float *p = partials + (i / kDsaDim) * static_cast<size_t>(nsplit) * kDsaPartial;
    float maximum = -std::numeric_limits<float>::infinity();
    for (int s = 0; s < nsplit; ++s)
      if (p[s * kDsaPartial + kDsaDim + 1] > 0.f)
        maximum = sycl::fmax(maximum, p[s * kDsaPartial + kDsaDim]);
    float sum = 0.f, denom = 0.f;
    for (int s = 0; s < nsplit; ++s, p += kDsaPartial) {
      if (p[kDsaDim + 1] > 0.f) {
        const float a = sycl::exp(p[kDsaDim] - maximum);
        sum += a * p[i % kDsaDim];
        denom += a * p[kDsaDim + 1];
      }
    }
    result_bf16[i] = bf16(denom > 0.f ? (sum / denom) : 0.f);
  });
}


namespace {

constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;

class NemoIdxFp8128K;
class NemoSelectBm128K;

// Bit-exact 256/256 pure-uint16_t FP8 E4M3 -> BF16 conversion (zero float/uint32 widening!).
// Normal (e > 0): sign16 | ((e + 120) << 7) | (m << 4). NaN (e==15, m==7) -> 0.
// Subnormal (e == 0): exact BF16 representation of m * 2^-9 with sign bit preserved.
template <int N>
SYCL_ESIMD_FUNCTION inline esimd::simd<bf16, N> fp8_e4m3_to_bf16_vec(esimd::simd<uint8_t, N> b) {
  const esimd::simd<uint16_t, N> u(b);
  const esimd::simd<uint16_t, N> sign16 = (u & uint16_t(0x80u)) << 8;
  const esimd::simd<uint16_t, N> exp = (u >> 3) & uint16_t(0x0Fu);
  const esimd::simd<uint16_t, N> mant = u & uint16_t(0x07u);

  esimd::simd<uint16_t, N> res = sign16 | ((exp + uint16_t(120u)) << 7) | (mant << 4);

  // Subnormals (exp == 0): m=0->0, 1->0x3B00, 2..3->0x3B80|((m-2)<<6), 4..7->0x3C00|((m-4)<<5)
  esimd::simd<uint16_t, N> sub = uint16_t(0x3C00u) | ((mant - uint16_t(4u)) << 5);
  sub.merge(uint16_t(0x3B80u) | ((mant - uint16_t(2u)) << 6), mant < uint16_t(4u));
  sub.merge(esimd::simd<uint16_t, N>(0x3B00u), mant == uint16_t(1u));
  sub.merge(esimd::simd<uint16_t, N>(0u), mant == uint16_t(0u));

  res.merge(sign16 | sub, exp == uint16_t(0u));
  res.merge(esimd::simd<uint16_t, N>(0u), (exp == uint16_t(15u)) & (mant == uint16_t(7u)));
  return res.template bit_cast_view<bf16>().read();
}

}  // namespace

// 128-GRF Zero-Spill FP8 Indexer Scoring (2x EU occupancy vs 256-GRF, 16 BF16 DPAS vs 32, pure uint16 FP8->BF16!)
void index_scores_fp8_128(sycl::queue &q, const float *query, const uint8_t *keys, const float *weights,
                          uint32_t *ranks, uint32_t *block_max, int pos_imm, int rows, int stride, int bm_stride) {
  if (rows <= 0)
    return;
  constexpr int kQTile = 32;
  constexpr int kKBlock = 256;
  constexpr int kThreads = 8;
  const int max_tok = pos_imm + rows;
  const int n_qtiles = (rows + kQTile - 1) / kQTile;
  const int n_kblocks = (max_tok + kKBlock - 1) / kKBlock;
  const size_t n_wg = static_cast<size_t>(n_qtiles) * static_cast<size_t>(n_kblocks);

  q.parallel_for<NemoIdxFp8128K>(
      sycl::nd_range<1>(n_wg * kThreads, kThreads), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        constexpr uint32_t kSlmRaw = 0;
        constexpr uint32_t kSlmVnni = 4096;
        esimd::slm_init<8192>();

        const int wg = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int kb_id = wg / n_qtiles;
        const int qt_id = wg % n_qtiles;
        const int r_tile0 = qt_id * kQTile;
        const int r_base = r_tile0 + tid * 4;
        const int t_blk = kb_id * kKBlock;
        const int qtile_end_r = (r_tile0 + kQTile < rows) ? (r_tile0 + kQTile) : rows;
        const int qtile_max_tok = pos_imm + qtile_end_r;

        if (t_blk >= qtile_max_tok)
          return;

        // 4 query rows x 4 idx heads x 128 dims -> 64 GRFs (fits 128-GRF with 2x EU occupancy!)
        esimd::simd<bf16, 8 * 128> Q0h, Q1h;
        esimd::simd<float, 16> Wreg;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const int rc = (r_base + rr < rows) ? (r_base + rr) : (rows - 1);
          const float *wp = weights + static_cast<size_t>(rc) * kIdxHeads;
          Wreg.template select<4, 1>(rr * 4) = esimd::block_load<float, 4>(wp);
#pragma unroll
          for (int hh = 0; hh < kIdxHeads; ++hh) {
            const float *qp = query + (static_cast<size_t>(rc) * kIdxHeads + hh) * kIdxDim;
            esimd::simd<bf16, kIdxDim> qbh;
            qbh.template select<64, 1>(0) = esimd::simd<bf16, 64>(esimd::block_load<float, 64>(qp));
            qbh.template select<64, 1>(64) = esimd::simd<bf16, 64>(esimd::block_load<float, 64>(qp + 64));
#pragma unroll
            for (int kb = 0; kb < 8; ++kb) {
              if (rr < 2)
                Q0h.template select<16, 1>(kb * 128 + (rr * kIdxHeads + hh) * 16) = qbh.template select<16, 1>(kb * 16);
              else
                Q1h.template select<16, 1>(kb * 128 + ((rr - 2) * kIdxHeads + hh) * 16) = qbh.template select<16, 1>(kb * 16);
            }
          }
        }

        const esimd::simd<int32_t, 16> lane_i(0, 1);
        const esimd::simd<uint32_t, 16> scatter_off(0u, 4u);

        for (int ks = 0; ks < 16; ++ks) {
          const int t0 = t_blk + ks * 16;
          if (t0 >= qtile_max_tok)
            break;

#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const int tk = t0 + tid * 2 + kk;
            esimd::simd<bf16, kIdxDim> kbv(bf16(0.f));
            if (tk < max_tok) {
              const auto raw = esimd::block_load<uint8_t, kIdxDim>(keys + static_cast<size_t>(tk) * kIdxDim);
              kbv = fp8_e4m3_to_bf16_vec<kIdxDim>(raw);
            }
            sst<bf16, kIdxDim>(kSlmRaw + static_cast<uint32_t>((tid * 2 + kk) * kIdxDim * 2), kbv);
          }
          esimd::barrier();

          {
            esimd::simd<uint32_t, 128> vnni;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
              const auto row_u32 =
                  esimd::slm_block_load<uint32_t, 8>(kSlmRaw + static_cast<uint32_t>(n * 256 + tid * 32));
              vnni.template select<8, 16>(n) = row_u32;
            }
            sst<uint32_t, 128>(kSlmVnni + static_cast<uint32_t>(tid * 512), vnni);
          }
          esimd::barrier();

          esimd::simd<float, 128> acc0(0.f), acc1(0.f);
#pragma unroll
          for (int kb = 0; kb < 8; ++kb) {
            const esimd::simd<bf16, 256> B = sld<bf16, 256>(kSlmVnni + static_cast<uint32_t>(kb * 512));
            acc0 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc0, B, Q0h.template select<128, 1>(kb * 128).read());
            acc1 = xmx::dpas<8, 8, float, float, bf16, bf16>(acc1, B, Q1h.template select<128, 1>(kb * 128).read());
          }

#pragma unroll
          for (int rr = 0; rr < 4; ++rr) {
            const int r = r_base + rr;
            if (r >= rows)
              continue;
            const int count = pos_imm + r + 1;
            if (t0 >= count)
              continue;
            const int base_off = (rr & 1) * 64;
            auto &A = (rr < 2) ? acc0 : acc1;
            esimd::simd<float, 16> s =
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 0), 0.f) * float(Wreg[rr * 4 + 0]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 16), 0.f) * float(Wreg[rr * 4 + 1]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 32), 0.f) * float(Wreg[rr * 4 + 2]) +
                esimd::max<float, 16>(A.template select<16, 1>(base_off + 48), 0.f) * float(Wreg[rr * 4 + 3]);

            esimd::simd<uint32_t, 16> bits = s.template bit_cast_view<uint32_t>().read();
            bits.merge(esimd::simd<uint32_t, 16>(0u), s == 0.f);
            esimd::simd<uint32_t, 16> rank = bits ^ 0x80000000u;
            rank.merge(~bits, (bits >> 31) != 0u);

            uint32_t *dst = ranks + static_cast<size_t>(r) * stride + t0;
            if (t0 + 16 <= count) {
              esimd::block_store<uint32_t, 16>(dst, rank);
              if (block_max)
                block_max[static_cast<size_t>(r) * bm_stride + (t0 >> 4)] = esimd::hmax<uint32_t, uint32_t, 16>(rank);
            } else {
              const esimd::simd_mask<16> vm = (t0 + lane_i) < count;
              esimd::scatter<uint32_t, 16>(dst, scatter_off, rank, vm);
              if (block_max) {
                rank.merge(esimd::simd<uint32_t, 16>(0u), !vm);
                block_max[static_cast<size_t>(r) * bm_stride + (t0 >> 4)] = esimd::hmax<uint32_t, uint32_t, 16>(rank);
              }
            }
          }
        }
      });
}

// 128-GRF exact block-max Top-2048 selector (2x hardware thread occupancy vs XL 256-GRF!)
void select_tokens_bm_128(sycl::queue &q, const uint32_t *ranks, const uint32_t *block_max, int32_t *selected,
                          int pos_imm, int rows, int stride, int bm_stride) {
  if (rows <= 0)
    return;
  namespace tk = xenithium::kernels::topk;
  constexpr int kMaxSurv = 4096;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<uint32_t> hist(512, h);
    sycl::local_accessor<int32_t> scratch(8, h);
    sycl::local_accessor<int32_t> surv_tiles(kMaxSurv, h);
    h.parallel_for<NemoSelectBm128K>(
        sycl::nd_range<1>(static_cast<size_t>(rows) * tk::kSelItems, tk::kSelItems), [=](sycl::nd_item<1> it) {
          const auto grp = it.get_group();
          const int li = static_cast<int>(it.get_local_id(0));
          const int L = tk::kSelItems;
          const int r = static_cast<int>(it.get_group_linear_id());
          const int count = pos_imm + r + 1;
          int32_t *dst = selected + static_cast<size_t>(r) * (kDsaTop + 1);
          const uint32_t *row_ranks = ranks + static_cast<size_t>(r) * stride;

          if (!block_max || count <= 8192) {
            tk::topk_wg<true>(
                it, {&hist[0], &scratch[0]}, count, [](int) { return true; },
                [=](int i) { return row_ranks[i]; }, [](int i) { return i; }, kDsaTop, dst, dst + kDsaTop);
            return;
          }

          const int n_tiles = (count + 15) >> 4;
          const uint32_t *bm_row = block_max + static_cast<size_t>(r) * bm_stride;
          uint32_t kmax = 0u, kmin = 0xFFFFFFFFu;
          for (int tl = li; tl < n_tiles; tl += L) {
            const uint32_t v = bm_row[tl];
            kmax = v > kmax ? v : kmax;
            kmin = v < kmin ? v : kmin;
          }
          kmax = sycl::reduce_over_group(grp, kmax, sycl::maximum<uint32_t>());
          kmin = sycl::reduce_over_group(grp, kmin, sycl::minimum<uint32_t>());
          uint32_t T_tile = kmax;
          const uint32_t diff = kmax ^ kmin;
          if (diff != 0u && n_tiles > kDsaTop) {
            int left = 32 - sycl::clz(diff);
            uint32_t prefix = left == 32 ? 0u : ((kmax >> left) << left);
            int need = kDsaTop;
            for (int i = li; i < 512; i += L)
              hist[i] = 0u;
            sycl::group_barrier(grp);
            int buf = 0;
            bool stop = false;
            while (left > 0) {
              const int wdt = left < 8 ? left : 8;
              const int shift = left - wdt;
              const uint32_t dmask = (1u << wdt) - 1u;
              const uint32_t himask = left == 32 ? 0u : ~((1u << left) - 1u);
              uint32_t *H = &hist[buf * 256];
              uint32_t *Hn = &hist[(buf ^ 1) * 256];
              int32_t *S = &scratch[buf * 4];
              for (int tl = li; tl < n_tiles; tl += L) {
                const uint32_t k = bm_row[tl];
                if ((k & himask) == prefix)
                  sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                   sycl::access::address_space::local_space>(H[(k >> shift) & dmask])
                      .fetch_add(1u);
              }
              sycl::group_barrier(grp);
              const auto sg = it.get_sub_group();
              if (sg.get_group_linear_id() == 0) {
                tk::digit_from_top(sg, H, dmask, need, S);
              } else {
                for (int i = li - 32; i >= 0 && i < 256; i += L - 32)
                  Hn[i] = 0u;
              }
              sycl::group_barrier(grp);
              need -= S[1];
              prefix |= static_cast<uint32_t>(S[0]) << shift;
              left = shift;
              stop = S[2] != 0;
              buf ^= 1;
              if (stop)
                break;
            }
            T_tile = (stop && left > 0) ? (prefix - 1u) : prefix;
          } else if (n_tiles <= kDsaTop) {
            T_tile = 0u;
          }

          const int per = (n_tiles + L - 1) / L;
          const int t_beg = std::min(n_tiles, li * per);
          const int t_end = std::min(n_tiles, t_beg + per);
          int my_cnt = 0;
          for (int tl = t_beg; tl < t_end; ++tl)
            my_cnt += (bm_row[tl] >= T_tile) ? 1 : 0;
          const int off = sycl::exclusive_scan_over_group(grp, my_cnt, sycl::plus<int>());
          const int n_surv = sycl::reduce_over_group(grp, my_cnt, sycl::plus<int>());

          if (n_surv > 0 && n_surv <= kMaxSurv) {
            int o = off;
            for (int tl = t_beg; tl < t_end; ++tl)
              if (bm_row[tl] >= T_tile)
                surv_tiles[o++] = tl;
            sycl::group_barrier(grp);
            const int n_cand = n_surv * 16;
            tk::topk_wg<true>(
                it, {&hist[0], &scratch[0]}, n_cand,
                [=](int i) { return (surv_tiles[i >> 4] * 16 + (i & 15)) < count; },
                [=](int i) { return row_ranks[surv_tiles[i >> 4] * 16 + (i & 15)]; },
                [=](int i) { return surv_tiles[i >> 4] * 16 + (i & 15); }, kDsaTop, dst, dst + kDsaTop);
          } else {
            tk::topk_wg<true>(
                it, {&hist[0], &scratch[0]}, count,
                [=](int i) { return bm_row[i >> 4] >= T_tile; },
                [=](int i) { return row_ranks[i]; }, [](int i) { return i; }, kDsaTop, dst, dst + kDsaTop);
          }
        });
  });
}

}  // namespace xenithium::kernels::nemo_dsa
