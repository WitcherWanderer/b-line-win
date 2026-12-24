// SPDX-License-Identifier: Apache-2.0
// Host unit tests + optional CPU/GPU golden PyTorch BF16 parity harness for DeepSeekV41VisionEncoder.
#include "xenithium/vision/ds41_vision.hpp"

#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "xenithium/util/json.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char *msg) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", msg);
  }
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void compute_metrics(const std::vector<uint16_t> &got_bf16, const std::vector<float> &ref_f32,
                     double &cos_sim, double &max_abs, double &rel_l2) {
  double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
  max_abs = 0.0;
  const size_t n = std::min(got_bf16.size(), ref_f32.size());
  for (size_t i = 0; i < n; ++i) {
    const double a = static_cast<double>(bf16_to_f32(got_bf16[i]));
    const double b = static_cast<double>(ref_f32[i]);
    dot += a * b;
    na += a * a;
    nb += b * b;
    const double d = std::fabs(a - b);
    diff2 += d * d;
    if (d > max_abs) max_abs = d;
  }
  cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
  rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : 0.0;
}

std::vector<float> read_f32(const std::string &path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("cannot open " + path);
  const size_t sz = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<float> v(sz / sizeof(float));
  ifs.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(sz));
  return v;
}

std::vector<uint8_t> read_u8(const std::string &path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("cannot open " + path);
  const size_t sz = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0);
  std::vector<uint8_t> v(sz);
  ifs.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(sz));
  return v;
}

void run_unit_tests() {
  using namespace xenithium::vision;
  Ds41VisionConfig cfg;

  // 1. Exact grid planning vs DeepSeek-V4.1 MIT image_processor.py
  {
    auto g0 = plan_ds41_image_grid(420, 420, cfg);
    check(g0.n_vit_h == 39 && g0.n_vit_w == 39 && g0.n_llm_h == 13 && g0.n_llm_w == 13,
          "grid 420x420 -> 39x39 vit / 13x13 llm");

    auto g1 = plan_ds41_image_grid(640, 360, cfg);
    check(g1.n_vit_h == 30 && g1.n_vit_w == 52 && g1.n_llm_h == 10 && g1.n_llm_w == 18,
          "grid 640x360 -> 30x52 vit / 10x18 llm");

    auto g2 = plan_ds41_image_grid(200, 300, cfg);
    check(g2.n_vit_h == 48 && g2.n_vit_w == 32 && g2.n_llm_h == 16 && g2.n_llm_w == 11,
          "grid 200x300 (min_pixels upscale) -> 48x32 vit / 16x11 llm");

    auto g3 = plan_ds41_image_grid(4000, 3000, cfg);
    check(g3.total_span_tokens() <= cfg.max_image_tokens && g3.n_vit_h > 0 && g3.n_vit_w > 0,
          "grid 4000x3000 downscales within max_image_tokens=1024");

    auto g4 = plan_ds41_image_grid(5000, 50, cfg);
    check(g4.total_span_tokens() <= cfg.max_image_tokens && g4.n_llm_h >= 1,
          "grid 5000x50 ultra-wide fits max_image_tokens");

    auto g5 = plan_ds41_image_grid(50, 5000, cfg);
    check(g5.total_span_tokens() <= cfg.max_image_tokens && g5.n_llm_w >= 1,
          "grid 50x5000 ultra-tall fits max_image_tokens");
  }

  // 2. Exact 2D NeoX RoPE tables
  {
    std::vector<float> cs, sn;
    build_ds41_rope_2d(4, 5, 64, 10000.0f, cs, sn);
    check(cs.size() == 20u * 32u && sn.size() == 20u * 32u, "rope_2d size = 20*32");
    // Patch (0, 0): all cos=1, sin=0
    bool p0_ok = true;
    for (int i = 0; i < 32; ++i) {
      if (std::fabs(cs[i] - 1.0f) > 1e-6f || std::fabs(sn[i]) > 1e-6f) p0_ok = false;
    }
    check(p0_ok, "rope_2d patch (0,0) identity");
    // Patch (1, 0): first 16 freqs rotated by 1*inv_freq, second 16 freqs (W=0) identity
    const size_t p10 = 5u * 32u;
    check(std::fabs(cs[p10 + 0] - std::cos(1.0f)) < 1e-6f && std::fabs(sn[p10 + 0] - std::sin(1.0f)) < 1e-6f,
          "rope_2d H-axis freq[0] at (1,0)");
    check(std::fabs(cs[p10 + 16] - 1.0f) < 1e-6f && std::fabs(sn[p10 + 16]) < 1e-6f,
          "rope_2d W-axis freq[0] identity at (1,0)");
    // Patch (0, 1): first 16 freqs identity, second 16 freqs rotated by 1*inv_freq
    const size_t p01 = 1u * 32u;
    check(std::fabs(cs[p01 + 0] - 1.0f) < 1e-6f && std::fabs(sn[p01 + 0]) < 1e-6f,
          "rope_2d H-axis freq[0] identity at (0,1)");
    check(std::fabs(cs[p01 + 16] - std::cos(1.0f)) < 1e-6f && std::fabs(sn[p01 + 16] - std::sin(1.0f)) < 1e-6f,
          "rope_2d W-axis freq[0] at (0,1)");
  }

  // 3. Exact 3x3 channel-major zero-padded unfold (F.pad + F.unfold)
  {
    const int nh = 4, nw = 5, C = 2, r = 3;
    std::vector<float> in(static_cast<size_t>(nh * nw * C), 0.0f);
    for (int h = 0; h < nh; ++h) {
      for (int w = 0; w < nw; ++w) {
        in[(h * nw + w) * C + 0] = static_cast<float>(h * 10 + w + 1);
        in[(h * nw + w) * C + 1] = static_cast<float>(100 + h * 10 + w + 1);
      }
    }
    std::vector<float> out;
    int lh = 0, lw = 0;
    unfold_ds41_3x3_f32(in.data(), nh, nw, C, r, out, lh, lw);
    check(lh == 2 && lw == 2 && out.size() == static_cast<size_t>(4 * C * 9), "unfold 4x5 -> 2x2 grid");
    // Block (0, 0): dr=1, dc=2 -> (ih=1, iw=2), ch=0 -> 13.0f, ch=1 -> 113.0f
    check(out[0 * 18 + 0 * 9 + (1 * 3 + 2)] == 13.0f, "unfold (0,0) ch0 dr=1,dc=2");
    check(out[0 * 18 + 1 * 9 + (1 * 3 + 2)] == 113.0f, "unfold (0,0) ch1 dr=1,dc=2");
    // Block (1, 1): ih=3 valid (dr=0), ih=4,5 padded (dr=1,2 -> 0); iw=3,4 valid (dc=0,1), iw=5 padded (dc=2 -> 0)
    const size_t b11 = 3u * 18u;
    check(out[b11 + 0 * 9 + (0 * 3 + 1)] == 35.0f, "unfold (1,1) valid corner (3,4)");
    check(out[b11 + 0 * 9 + (0 * 3 + 2)] == 0.0f, "unfold (1,1) right-pad zero");
    check(out[b11 + 0 * 9 + (1 * 3 + 0)] == 0.0f, "unfold (1,1) bottom-pad zero");
  }

  // 4. Preprocess sanity
  {
    xenithium::util::Image img;
    img.w = 640;
    img.h = 360;
    img.rgb.assign(static_cast<size_t>(640) * 360 * 3, uint8_t(255));
    std::vector<float> patches;
    Ds41GridPlan plan;
    preprocess_ds41_image(img, cfg, patches, plan);
    check(plan.n_vit_h == 30 && plan.n_vit_w == 52 && patches.size() == static_cast<size_t>(30 * 52 * 588),
          "preprocess 640x360 output shape");
    bool in_range = true;
    for (float v : patches) {
      if (v < -1.001f || v > 1.001f) { in_range = false; break; }
    }
    check(in_range, "preprocess normalized range [-1, 1]");
  }
}

int run_golden_parity(const std::string &golden_dir, const std::string &vit_pack,
                      const std::string &full_pack, bool use_gpu) {
  using namespace xenithium::vision;
  std::ifstream ifs(golden_dir + "/meta.json");
  if (!ifs) {
    std::fprintf(stderr, "FAIL: cannot open %s/meta.json\n", golden_dir.c_str());
    return 1;
  }
  std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  xenithium::json::Value meta;
  std::string jerr;
  if (!xenithium::json::parse(raw, meta, &jerr)) {
    std::fprintf(stderr, "FAIL: bad meta.json: %s\n", jerr.c_str());
    return 1;
  }
  const auto *imgs = meta.get("images");
  if (!imgs || !imgs->is_array() || imgs->arr.empty()) {
    std::fprintf(stderr, "FAIL: empty images in meta.json\n");
    return 1;
  }

  std::unique_ptr<sycl::queue> q;
  if (use_gpu) {
    q = std::make_unique<sycl::queue>(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    std::printf("[DS41-VIS] GPU device: %s\n",
                q->get_device().get_info<sycl::info::device::name>().c_str());
  } else {
    std::printf("[DS41-VIS] Mode: CPU offload (--vision-cpu 1, 0.000 GiB GPU VRAM)\n");
  }

  const char *mode_s = use_gpu ? "GPU" : "CPU";

  // 1. Standalone ViT-only pack check
  if (!vit_pack.empty()) {
    DeepSeekV41VisionEncoder enc(use_gpu ? q.get() : nullptr, vit_pack, !use_gpu, 16);
    const auto &st = enc.stats();
    std::printf("[DS41-VIS %s vit-only] loaded in %.2fs | gpu=%.2f MiB | host=%.2f MiB | q8=%d bf16=%d has_aligner=%d\n",
                mode_s, st.load_seconds, st.gpu_bytes / 1048576.0, st.host_bytes / 1048576.0,
                st.q8_modules, st.bf16_tensors, st.has_aligner ? 1 : 0);
    if (!use_gpu) check(st.gpu_bytes == 0, "vit-only CPU mode uses 0 GPU bytes");
    check(!st.has_aligner, "vit-only pack has_aligner == false");

    // Verify encode_aligned cleanly refuses on vit-only pack
    std::vector<uint16_t> dummy_out;
    int lh = 0, lw = 0;
    double ms = 0.0;
    std::string err;
    std::vector<float> z(588, 0.0f);
    check(!enc.encode_aligned_patches(z.data(), 1, 1, dummy_out, lh, lw, ms, err),
          "vit-only pack cleanly rejects encode_aligned");

    for (const auto &rec : imgs->arr) {
      const std::string name = rec.get("name")->str;
      const int nh = static_cast<int>(rec.get("n_vit_h")->num);
      const int nw = static_cast<int>(rec.get("n_vit_w")->num);
      auto patches = read_f32(golden_dir + "/" + name + "_patches.f32");
      auto ref_vit_bf16 = read_f32(golden_dir + "/" + name + "_vit.f32");
      const std::string f32_path = golden_dir + "/" + name + "_vit_f32.f32";
      const bool has_f32 = std::ifstream(f32_path).good();
      std::vector<float> ref_vit_f32;
      if (has_f32) ref_vit_f32 = read_f32(f32_path);

      // Warmup + timed run
      std::vector<uint16_t> out;
      if (use_gpu) {
        check(enc.encode_vit_patches(patches.data(), nh, nw, out, ms, err), "gpu vit warmup");
      }
      check(enc.encode_vit_patches(patches.data(), nh, nw, out, ms, err), "vit-only encode_vit_patches");
      double cos_b = 0, mabs_b = 0, rl2_b = 0;
      compute_metrics(out, ref_vit_bf16, cos_b, mabs_b, rl2_b);
      double cos_f = cos_b, mabs_f = mabs_b, rl2_f = rl2_b;
      if (has_f32) compute_metrics(out, ref_vit_f32, cos_f, mabs_f, rl2_f);
      std::printf("  [vit-only %s patches] %-12s (%dx%d=%4d) | cos_f32=%.6f cos_bf16=%.6f max_abs_f32=%.4f | %.2f ms\n",
                  mode_s, name.c_str(), nh, nw, nh * nw, cos_f, cos_b, mabs_f, ms);
      if (has_f32) {
        const double thresh = use_gpu ? 0.9975 : 0.9995;
        check(cos_f >= thresh, use_gpu ? "vit-only GPU patch cosine vs FP32 >= 0.9975 (beats PyTorch BF16 0.9954)"
                                       : "vit-only CPU patch cosine vs FP32 >= 0.9995");
      } else {
        check(cos_b >= 0.994, "vit-only patch cosine vs BF16 >= 0.994");
      }
    }
  }

  // 2. Full ViT+Aligner pack check (both exact-patch AND end-to-end RGB image!)
  if (!full_pack.empty()) {
    DeepSeekV41VisionEncoder enc(use_gpu ? q.get() : nullptr, full_pack, !use_gpu, 16);
    const auto &st = enc.stats();
    std::printf("[DS41-VIS %s full]     loaded in %.2fs | gpu=%.2f MiB | host=%.2f MiB | q8=%d bf16=%d has_aligner=%d tok_start=%zu\n",
                mode_s, st.load_seconds, st.gpu_bytes / 1048576.0, st.host_bytes / 1048576.0,
                st.q8_modules, st.bf16_tensors, st.has_aligner ? 1 : 0, enc.image_start().size());
    if (!use_gpu) check(st.gpu_bytes == 0, "full CPU mode uses 0 GPU bytes");
    check(st.has_aligner && enc.image_start().size() == 5120u &&
          enc.image_newline().size() == 5120u && enc.image_end().size() == 5120u,
          "full pack aligner + special tokens loaded");

    for (const auto &rec : imgs->arr) {
      const std::string name = rec.get("name")->str;
      const int w = static_cast<int>(rec.get("width")->num);
      const int h = static_cast<int>(rec.get("height")->num);
      const int nh = static_cast<int>(rec.get("n_vit_h")->num);
      const int nw = static_cast<int>(rec.get("n_vit_w")->num);
      const int exp_lh = static_cast<int>(rec.get("n_llm_h")->num);
      const int exp_lw = static_cast<int>(rec.get("n_llm_w")->num);

      auto patches = read_f32(golden_dir + "/" + name + "_patches.f32");
      auto ref_aln_bf16 = read_f32(golden_dir + "/" + name + "_aln.f32");
      const std::string f32_path = golden_dir + "/" + name + "_aln_f32.f32";
      const bool has_f32 = std::ifstream(f32_path).good();
      std::vector<float> ref_aln_f32;
      if (has_f32) ref_aln_f32 = read_f32(f32_path);

      std::vector<uint16_t> out;
      int lh = 0, lw = 0;
      double ms = 0.0;
      std::string err;
      if (use_gpu) {
        check(enc.encode_aligned_patches(patches.data(), nh, nw, out, lh, lw, ms, err), "gpu full warmup");
      }
      check(enc.encode_aligned_patches(patches.data(), nh, nw, out, lh, lw, ms, err), "full encode_aligned_patches");
      check(lh == exp_lh && lw == exp_lw, "aligned llm grid matches golden");
      double cos_b = 0, mabs_b = 0, rl2_b = 0;
      compute_metrics(out, ref_aln_bf16, cos_b, mabs_b, rl2_b);
      double cos_f = cos_b, mabs_f = mabs_b, rl2_f = rl2_b;
      if (has_f32) compute_metrics(out, ref_aln_f32, cos_f, mabs_f, rl2_f);
      std::printf("  [full     %s patches] %-12s (llm %dx%d=%3d) | cos_f32=%.6f cos_bf16=%.6f max_abs_f32=%.4f | %.2f ms\n",
                  mode_s, name.c_str(), lh, lw, lh * lw, cos_f, cos_b, mabs_f, ms);
      if (has_f32) {
        const double thresh = use_gpu ? 0.9990 : 0.9995;
        check(cos_f >= thresh, use_gpu ? "full GPU aligner patch cosine vs FP32 >= 0.9990 (beats PyTorch BF16 0.9982)"
                                       : "full CPU aligner patch cosine vs FP32 >= 0.9995");
      } else {
        check(cos_b >= 0.997, "full aligner patch cosine vs BF16 >= 0.997");
      }

      // Also test full end-to-end RGB image -> C++ preprocess -> ViT -> Aligner!
      xenithium::util::Image img;
      img.w = w;
      img.h = h;
      img.rgb = read_u8(golden_dir + "/" + name + "_rgb.bin");
      std::vector<uint16_t> out_e2e;
      int e_lh = 0, e_lw = 0;
      double e_ms = 0.0;
      check(enc.encode_aligned(img, out_e2e, e_lh, e_lw, e_ms, err), "full end-to-end RGB encode_aligned");
      check(e_lh == exp_lh && e_lw == exp_lw, "end-to-end RGB llm grid matches golden");
      double e_cos_b = 0, e_mabs_b = 0, e_rl2_b = 0;
      compute_metrics(out_e2e, ref_aln_bf16, e_cos_b, e_mabs_b, e_rl2_b);
      double e_cos_f = e_cos_b, e_mabs_f = e_mabs_b, e_rl2_f = e_rl2_b;
      if (has_f32) compute_metrics(out_e2e, ref_aln_f32, e_cos_f, e_mabs_f, e_rl2_f);
      std::printf("  [full     %s RGB-e2e] %-12s (llm %dx%d=%3d) | cos_f32=%.6f cos_bf16=%.6f max_abs_f32=%.4f | %.2f ms\n",
                  mode_s, name.c_str(), e_lh, e_lw, e_lh * e_lw, e_cos_f, e_cos_b, e_mabs_f, e_ms);
      check(e_cos_b >= 0.995 && e_cos_f >= 0.995, "full RGB end-to-end cosine >= 0.995");
    }
  }
  return g_fail == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
  run_unit_tests();
  std::string golden_dir, vit_pack, full_pack;
  bool use_gpu = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--golden" && i + 1 < argc) golden_dir = argv[++i];
    else if (a == "--vit-pack" && i + 1 < argc) vit_pack = argv[++i];
    else if (a == "--full-pack" && i + 1 < argc) full_pack = argv[++i];
    else if (a == "--gpu") use_gpu = true;
  }
  if (!golden_dir.empty()) {
    try {
      run_golden_parity(golden_dir, vit_pack, full_pack, use_gpu);
    } catch (const std::exception &ex) {
      std::fprintf(stderr, "EXCEPTION: %s\n", ex.what());
      ++g_fail;
    }
  }
  std::printf("ds41_vision_host: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
