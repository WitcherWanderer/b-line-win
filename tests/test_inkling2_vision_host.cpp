// SPDX-License-Identifier: Apache-2.0
// Host unit & PyTorch-parity tests for shared B-Line Inkling2VisionEncoder (Mini + Cascade 3).
#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "xenithium/arch/inkling2/vision.hpp"
#include "xenithium/arch/muse/vision.hpp"
#ifdef XENITHIUM_HAS_NEMOCHONK
#include "xenithium/arch/nemochonk/vision.hpp"
#endif
#include "xenithium/util/image.hpp"

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const std::string &msg) {
  ++g_checks;
  if (!ok) {
    ++g_fails;
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  }
}

float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

double cosine_bf16_vs_f32(const std::vector<uint16_t> &a, const std::vector<float> &b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double va = static_cast<double>(bf16_to_f32(a[i]));
    const double vb = static_cast<double>(b[i]);
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

}  // namespace

int main(int argc, char **argv) {
  const bool run_gpu = (argc > 1 && std::string(argv[1]) == "--gpu");
  using namespace xenithium::arch::inkling2;
  using namespace xenithium::util;

  // 1. Dynamic-resolution preprocessing on odd non-multiple-of-40 image (427x293)
  {
    Inkling2VisionConfig cfg;
    Image im;
    im.w = 427;
    im.h = 293;
    im.rgb.assign(static_cast<size_t>(im.w) * im.h * 3, 0);
    // Set pixel (0,0) = (255, 127, 0)
    im.rgb[0] = 255;
    im.rgb[1] = 127;
    im.rgb[2] = 0;

    std::vector<float> pv;
    int ht = 0, wt = 0;
    preprocess_inkling2(im, cfg, 1600LL * 1600LL, pv, ht, wt);
    check(ht == 8 && wt == 11, "427x293 -> ht=8 wt=11 (88 merged tokens)");
    check(pv.size() == static_cast<size_t>(8 * 11 * 4) * 1200, "pv shape [352, 1200]");
    check(std::fabs(pv[0] - 1.0f) < 1e-5f, "pixel (0,0) R=255 -> +1.0");
    check(std::fabs(pv[1] - (127.0f * (2.0f / 255.0f) - 1.0f)) < 1e-5f, "pixel (0,0) G=127");
    check(std::fabs(pv[2] - (-1.0f)) < 1e-5f, "pixel (0,0) B=0 -> -1.0");
    // Bottom-right corner of last patch (row=15, col=21, py=19, px=19 -> y=319>=293, x=439>=427) must be -1.0 pad!
    const float exp_pad = -1.0f * (2.0f / 255.0f) - 1.0f;
    const float last_v = pv.back();
    check(std::fabs(last_v - exp_pad) < 1e-5f, "padded right/bottom pixel == (-1/255 - 0.5)/0.5");

    // Test max_pixels proportional downscale guard
    std::vector<float> pv_small;
    int ht2 = 0, wt2 = 0;
    preprocess_inkling2(im, cfg, 65536, pv_small, ht2, wt2);
    check(ht2 * wt2 < ht * wt && ht2 >= 1 && wt2 >= 1, "max_pixels downscales oversized image cleanly");
  }

  // 2. Bilinear posemb interpolation invariants
  {
    std::vector<int32_t> idx4;
    std::vector<float> w4;
    build_inkling2_posemb_interp(8, 11, 32, 2, idx4, w4);
    const int P = 8 * 11 * 4;
    check(static_cast<int>(idx4.size()) == P * 4 && static_cast<int>(w4.size()) == P * 4, "posemb idx4/w4 sizes");
    bool ok_bounds = true, ok_sum = true;
    for (int p = 0; p < P; ++p) {
      float s = 0.0f;
      for (int t = 0; t < 4; ++t) {
        const int id = idx4[p * 4 + t];
        const float w = w4[p * 4 + t];
        if (id < 0 || id >= 1024) ok_bounds = false;
        if (w < -1e-6f || w > 1.0f + 1e-6f) ok_sum = false;
        s += w;
      }
      if (std::fabs(s - 1.0f) > 1e-5f) ok_sum = false;
    }
    check(ok_bounds, "posemb indices strictly in [0, 1023]");
    check(ok_sum, "posemb bilinear weights sum to 1.0");
  }

  // 3. 2D Axial Pairwise RoPE axis ordering (CLS=(0,0), patches 1-indexed, WIDTH first [0..15], HEIGHT second [16..31])
  {
    std::vector<float> cos_v, sin_v;
    build_inkling2_rope_2d(2, 3, 2, 64, 10000.0f, cos_v, sin_v);
    const int S = 2 * 3 * 4 + 1;
    check(static_cast<int>(cos_v.size()) == S * 32, "rope cos_v size S*32");
    bool cls_ok = true;
    for (int k = 0; k < 32; ++k) {
      if (std::fabs(cos_v[k] - 1.0f) > 1e-6f || std::fabs(sin_v[k]) > 1e-6f) cls_ok = false;
    }
    check(cls_ok, "CLS RoPE at (0,0) is identity (cos=1, sin=0)");
    // s=1 is (row=0, col=0) -> (h=1, w=1); s=2 is (row=0, col=1) -> (h=1, w=2)
    bool w_diff = false, h_same = true;
    for (int k = 0; k < 16; ++k) {
      if (std::fabs(cos_v[1 * 32 + k] - cos_v[2 * 32 + k]) > 1e-4f) w_diff = true;
      if (std::fabs(cos_v[1 * 32 + 16 + k] - cos_v[2 * 32 + 16 + k]) > 1e-6f) h_same = false;
    }
    check(w_diff && h_same, "RoPE axis order: WIDTH in [0..15], HEIGHT in [16..31]");
  }

  // 4. Optional full CPU end-to-end golden PyTorch parity (runs when Q8 pack + golden bins are present on NAS)
  namespace fs = std::filesystem;
  const fs::path pack_dir = "/mnt/nas/inkling2-mini/packs/bline-mini-vision-q8";
  const fs::path img_dir = "/mnt/nas/inkling2-mini/vision-cpp/test_images";
  const fs::path gold_dir = "/mnt/nas/inkling2-mini/vision-cpp/golden";
  if (fs::is_regular_file(pack_dir / "vision.safetensors") &&
      fs::is_regular_file(gold_dir / "ocr_360x200_ref_f32.bin")) {
    auto enc = std::make_unique<Inkling2VisionEncoder>(nullptr, pack_dir.string(), /*cpu_offload=*/true, 16);
    check(enc->stats().cpu_offload && enc->stats().gpu_bytes == 0, "CPU offload uses 0 GPU bytes");
    check(enc->stats().layers == 23 && enc->stats().q8_modules == 94, "23 layers + 94 Q8 modules loaded");

    for (const char *name : {"ocr_360x200", "code_427x293"}) {
      const fs::path ipath = img_dir / (std::string(name) + ".png");
      const fs::path gpath = gold_dir / (std::string(name) + "_ref_f32.bin");
      std::ifstream ifs(ipath, std::ios::binary);
      std::string png((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
      Image im;
      std::string err;
      check(decode_image(reinterpret_cast<const uint8_t *>(png.data()), png.size(), im, err),
            std::string("decode_image ") + name);
      std::vector<uint16_t> out_bf16;
      int ht = 0, wt = 0;
      double enc_ms = 0.0;
      check(enc->encode_embeddings(im, 1600LL * 1600LL, out_bf16, ht, wt, enc_ms, err),
            std::string("CPU encode_embeddings ") + name + " (" + err + ")");

      std::ifstream gfs(gpath, std::ios::binary);
      std::vector<float> ref(out_bf16.size());
      gfs.read(reinterpret_cast<char *>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
      const double cos = cosine_bf16_vs_f32(out_bf16, ref);
      std::printf("  [CPU golden parity] %s (%dx%d -> %dx%d=%d tok, %.1f ms): cos=%.6f\n",
                  name, im.w, im.h, ht, wt, ht * wt, enc_ms, cos);
      check(cos > 0.999, std::string("CPU encode_embeddings cos > 0.999 vs PyTorch BF16 for ") + name);
    }

    // Verify Inkling2VisionStore + Inkling2MediaHook token lease lifecycle
    Inkling2VisionStore store(std::move(enc), 201024, 1600LL * 1600LL, 4);
    Inkling2MediaHook hook(store);
    check(hook.image_token() == 200054, "MediaHook image_token == 200054");
    Image tiny;
    tiny.w = 80;
    tiny.h = 40;
    tiny.rgb.assign(80 * 40 * 3, 128);
    xenithium::server::MediaHook::Tokens tok;
    int status = 0;
    std::string err;
    check(hook.add_image(tiny, tok, status, err, 1), "VisionStore add_image 80x40");
    check(tok.base == 201024 && tok.count == 2 && tok.lease != nullptr,
          "VisionStore returned 2 contiguous virtual tokens [201024..201025]");
    tok.lease.reset();
    xenithium::server::MediaHook::Tokens tok2;
    check(hook.add_image(tiny, tok2, status, err, 2) && tok2.base == 201024,
          "VisionStore lease release reclaims pool base cleanly");
  }

  if (run_gpu && fs::is_regular_file(pack_dir / "vision.safetensors") &&
      fs::is_regular_file(gold_dir / "ocr_360x200_ref_f32.bin")) {
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(!gpus.empty(), "GPU test requires at least one SYCL GPU device");
    if (gpus.empty()) return 1;
    sycl::device dev = gpus.front();
    for (const auto &d : gpus) {
      if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) { dev = d; break; }
    }
    sycl::context ctx(dev);
    sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
    auto genc = std::make_unique<Inkling2VisionEncoder>(&q, pack_dir.string(), /*cpu_offload=*/false, 16);
    check(!genc->stats().cpu_offload && genc->stats().gpu_bytes > 300ULL * 1024 * 1024 &&
          genc->stats().gpu_bytes < 420ULL * 1024 * 1024, "GPU offload uses ~0.34 GiB VRAM");
    for (const char *name : {"ocr_360x200", "code_427x293", "tall_240x360", "chart_400x320"}) {
      const fs::path ipath = img_dir / (std::string(name) + ".png");
      const fs::path gpath = gold_dir / (std::string(name) + "_ref_f32.bin");
      std::ifstream ifs(ipath, std::ios::binary);
      std::string png((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
      Image im;
      std::string err;
      check(decode_image(reinterpret_cast<const uint8_t *>(png.data()), png.size(), im, err),
            std::string("GPU decode_image ") + name);
      std::vector<uint16_t> out_bf16;
      int ht = 0, wt = 0;
      double enc_ms = 0.0;
      check(genc->encode_embeddings(im, 1600LL * 1600LL, out_bf16, ht, wt, enc_ms, err),
            std::string("GPU encode_embeddings ") + name + " (" + err + ")");
      std::ifstream gfs(gpath, std::ios::binary);
      std::vector<float> ref(out_bf16.size());
      gfs.read(reinterpret_cast<char *>(ref.data()), static_cast<std::streamsize>(ref.size() * sizeof(float)));
      const double cos = cosine_bf16_vs_f32(out_bf16, ref);
      std::printf("  [GPU golden parity] %s (%dx%d -> %dx%d=%d tok, %.1f ms): cos=%.6f\n",
                  name, im.w, im.h, ht, wt, ht * wt, enc_ms, cos);
      check(cos > 0.999, std::string("GPU encode_embeddings cos > 0.999 vs PyTorch BF16 for ") + name);
    }
  }


  // v1.5.2 UX: .safetensors direct file path + sibling ../Vision-Q8/ auto-discovery across Inkling2, Muse, NemoChonk
  {
    const fs::path root = fs::temp_directory_path() / "xen_test_v152_vision_resolvers";
    fs::remove_all(root);
    const fs::path mdir = root / "Quant-Pack";
    const fs::path vdir = root / "Vision-Q8";
    fs::create_directories(mdir);
    fs::create_directories(vdir);
    auto touch = [](const fs::path &fp) { std::ofstream f(fp, std::ios::binary); f << "{}"; };
    touch(vdir / "vision_config.json");
    touch(vdir / "vision.safetensors");
    touch(vdir / "muse_vision_q8g128.safetensors");
    touch(vdir / "pixtral_vision_q8g128.safetensors");

    // Direct .safetensors file path -> parent dir
    check(resolve_inkling2_vision_dir(mdir.string(), (vdir / "vision.safetensors").string()) == vdir.string(),
          "inkling2 resolve_inkling2_vision_dir accepts direct .safetensors file path");
    check(xenithium::arch::muse::resolve_vision_pack_dir((vdir / "muse_vision_q8g128.safetensors").string(), mdir.string()) == vdir.string(),
          "muse resolve_vision_pack_dir accepts direct .safetensors file path");
#ifdef XENITHIUM_HAS_NEMOCHONK
    check(xenithium::arch::nemochonk::resolve_vision_pack_dir((vdir / "pixtral_vision_q8g128.safetensors").string(), mdir.string()) == vdir.string(),
          "nemochonk resolve_vision_pack_dir accepts direct .safetensors file path");
#endif

    // Sibling ../Vision-Q8/ auto-discovery (with and without trailing slash on model_dir)
    unsetenv("XEN_INKLING2_VISION_MODEL");
    unsetenv("XEN_VISION_MODEL");
    unsetenv("XEN_NEMO_VISION_MODEL");
    check(resolve_inkling2_vision_dir(mdir.string(), "") == vdir.string(),
          "inkling2 auto-discovers sibling ../Vision-Q8");
    check(resolve_inkling2_vision_dir(mdir.string() + "/", "") == vdir.string(),
          "inkling2 auto-discovers sibling ../Vision-Q8 with trailing slash");
    check(xenithium::arch::muse::resolve_vision_pack_dir("", mdir.string() + "/") == vdir.string(),
          "muse auto-discovers sibling ../Vision-Q8 with trailing slash");
#ifdef XENITHIUM_HAS_NEMOCHONK
    check(xenithium::arch::nemochonk::resolve_vision_pack_dir("", mdir.string() + "/") == vdir.string(),
          "nemochonk auto-discovers sibling ../Vision-Q8 with trailing slash");
#endif

    fs::remove_all(root);
  }

  std::printf("inkling2-vision-host: %d checks, %d failed\n", g_checks, g_fails);
  return g_fails ? 1 : 0;
}
