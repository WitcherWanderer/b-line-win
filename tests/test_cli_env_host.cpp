// Host-only gate for q38-q4 (B1): CLI-flag env fallbacks in tools/server/options.cpp for direct xenithium-server
// launches (XEN_DRAFTER_CUT, XEN_SAMPLE_THREADS, XEN_KV_SPLIT, XEN_PREFIX_LIVE, XEN_PREFILL_GRAPHS).
// Precedence: explicit CLI flag > environment variable > compiled default; invalid env values exit 2.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../tools/server/options.hpp"
#include "xenithium/serve/options.hpp"
#include "xenithium/serve/vision_headroom.hpp"

namespace {
int g_failures = 0;
void expect(bool ok, const std::string &what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++g_failures;
}
int parse_line(const std::vector<const char *> &args, xenithium::serve::Options &o) {
  std::vector<char *> argv;
  for (const char *a : args) argv.push_back(const_cast<char *>(a));
  return xenithium::server_cli::parse(static_cast<int>(argv.size()), argv.data(), o);
}
void clear_env() {
  for (const char *k : {"XEN_DRAFTER_CUT", "XEN_DRAFTER_FEAT_TAP", "XEN_SAMPLE_THREADS", "XEN_KV_SPLIT", "XEN_PREFIX_LIVE", "XEN_PREFILL_GRAPHS", "XEN_MAX_OUTPUT_TOKENS", "XEN_VISION", "XEN_VISION_CPU", "XEN_MUSE_VISION_CPU", "XEN_VISION_MODEL", "XEN_MUSE_VISION_MODEL", "XEN_MUSE_TP2_ROW", "XEN_MUSE_KV_HOST", "XEN_MUSE_QAT", "XEN_MUSE_QAT_DIR", "XEN_MUSE_QAT_FULL", "XEN_MUSE_QAT_HEAD", "XEN_MUSE_QAT_ONEDNN"})
    unsetenv(k);
}
}  // namespace

int main() {
  clear_env();
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && std::fabs(o.drafter_cut - 0.02) < 1e-9 &&
               o.sample_threads == 4 && o.kv_split == "heads" && o.prefix_live == 0 && !o.prefill_graphs && o.max_output_tokens == 0,
           "defaults unchanged when env is unset");
  }
  // Empty env vars keep defaults
  for (const char *k : {"XEN_DRAFTER_CUT", "XEN_DRAFTER_FEAT_TAP", "XEN_SAMPLE_THREADS", "XEN_KV_SPLIT", "XEN_PREFIX_LIVE", "XEN_PREFILL_GRAPHS", "XEN_MAX_OUTPUT_TOKENS"})
    setenv(k, "", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && std::fabs(o.drafter_cut - 0.02) < 1e-9 &&
               o.sample_threads == 4 && o.kv_split == "heads" && o.prefix_live == 0 && !o.prefill_graphs && o.max_output_tokens == 0,
           "empty env vars keep defaults");
  }
  // Env sets every switch when CLI flag is omitted (including XEN_DRAFTER_CUT=0 overriding 0.02)
  setenv("XEN_DRAFTER_CUT", "0", 1);
  setenv("XEN_SAMPLE_THREADS", "8", 1);
  setenv("XEN_KV_SPLIT", "tokens", 1);
  setenv("XEN_PREFIX_LIVE", "1", 1);
  setenv("XEN_PREFILL_GRAPHS", "1", 1);
  setenv("XEN_MAX_OUTPUT_TOKENS", "65536", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_cut == 0.0 && o.sample_threads == 8 &&
               o.kv_split == "tokens" && o.prefix_live == 1 && o.prefill_graphs && o.max_output_tokens == 65536,
           "env overrides defaults when CLI flags are omitted");
  }
  // Explicit CLI flags win over env (including explicit 0 / heads)
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-cut", "0.05", "--sample-threads", "2", "--kv-split",
                       "heads", "--prefix-live", "0", "--prefill-graphs", "0", "--max-output-tokens", "0"},
                      o) == -1 &&
               std::fabs(o.drafter_cut - 0.05) < 1e-9 && o.sample_threads == 2 && o.kv_split == "heads" && o.prefix_live == 0 &&
               !o.prefill_graphs && o.max_output_tokens == 0,
           "CLI flags win over env values");
  }
  // CLI --drafter-cut 0 wins over non-zero env
  clear_env();
  setenv("XEN_DRAFTER_CUT", "0.25", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-cut", "0"}, o) == -1 && o.drafter_cut == 0.0,
           "CLI --drafter-cut 0 wins over XEN_DRAFTER_CUT=0.25");
  }
  // Option value equal to a flag name does not suppress env fallback
  clear_env();
  setenv("XEN_SAMPLE_THREADS", "8", 1);
  {
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--served-model-name", "--sample-threads"}, o) == -1 &&
               o.sample_threads == 8,
           "option value matching flag name does not suppress env");
  }
  // Invalid env values exit 2
  auto bad_env = [](const char *k, const char *v, const std::string &why) {
    clear_env();
    setenv(k, v, 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == 2, why);
  };
  bad_env("XEN_DRAFTER_CUT", "-0.1", "XEN_DRAFTER_CUT=-0.1 exits 2");
  bad_env("XEN_DRAFTER_CUT", "1.0", "XEN_DRAFTER_CUT=1.0 exits 2");
  bad_env("XEN_DRAFTER_CUT", "abc", "XEN_DRAFTER_CUT=abc exits 2");
  bad_env("XEN_DRAFTER_CUT", "0.1x", "XEN_DRAFTER_CUT=0.1x exits 2");
  bad_env("XEN_SAMPLE_THREADS", "0", "XEN_SAMPLE_THREADS=0 exits 2");
  bad_env("XEN_SAMPLE_THREADS", "257", "XEN_SAMPLE_THREADS=257 exits 2");
  bad_env("XEN_SAMPLE_THREADS", "8x", "XEN_SAMPLE_THREADS=8x exits 2");
  bad_env("XEN_KV_SPLIT", "bogus", "XEN_KV_SPLIT=bogus exits 2");
  bad_env("XEN_PREFIX_LIVE", "2", "XEN_PREFIX_LIVE=2 exits 2");
  bad_env("XEN_PREFIX_LIVE", "yes", "XEN_PREFIX_LIVE=yes exits 2");
  bad_env("XEN_PREFILL_GRAPHS", "2", "XEN_PREFILL_GRAPHS=2 exits 2");
  bad_env("XEN_PREFILL_GRAPHS", "on", "XEN_PREFILL_GRAPHS=on exits 2");

  for (const char *v : {"-1", "16x", "2147483648"}) {
    bad_env("XEN_MAX_OUTPUT_TOKENS", v, std::string("invalid XEN_MAX_OUTPUT_TOKENS=") + v + " exits 2");
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--max-output-tokens", v}, o) == 2,
           std::string("invalid --max-output-tokens ") + v + " exits 2");
  }

  // Explicit tracking for --drafter-feat-tap / XEN_DRAFTER_FEAT_TAP
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0 && !o.drafter_feat_tap_explicit,
           "drafter_feat_tap unset leaves drafter_feat_tap_explicit=false");
  }
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-feat-tap", "0"}, o) == -1 && o.drafter_feat_tap == 0 && o.drafter_feat_tap_explicit,
           "explicit --drafter-feat-tap 0 sets drafter_feat_tap_explicit=true");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "0", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0 && o.drafter_feat_tap_explicit,
           "XEN_DRAFTER_FEAT_TAP=0 sets drafter_feat_tap_explicit=true");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "1", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 1 && o.drafter_feat_tap_explicit,
           "XEN_DRAFTER_FEAT_TAP=1 sets drafter_feat_tap=1 and drafter_feat_tap_explicit=true");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 && o.drafter_feat_tap == 0 && !o.drafter_feat_tap_explicit,
           "empty XEN_DRAFTER_FEAT_TAP leaves drafter_feat_tap_explicit=false");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "2", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == 2 && !o.drafter_feat_tap_explicit,
           "invalid XEN_DRAFTER_FEAT_TAP=2 exits 2 and does not set drafter_feat_tap_explicit");
  }
  {
    clear_env();
    setenv("XEN_DRAFTER_FEAT_TAP", "1", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-feat-tap", "0"}, o) == -1 && o.drafter_feat_tap == 0 && o.drafter_feat_tap_explicit,
           "CLI --drafter-feat-tap 0 overrides XEN_DRAFTER_FEAT_TAP=1");
  }

  // v1.5.2 UX: auto-enable --vision / --drafter on explicit model path unless explicitly disabled
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--vision-model", "/tmp/Vision-Q8"}, o) == -1 &&
               o.vision == 1 && !o.vision_explicit && o.vision_model == "/tmp/Vision-Q8",
           "--vision-model auto-enables vision=1 when --vision is omitted");
  }
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--vision", "0", "--vision-model", "/tmp/Vision-Q8"}, o) == -1 &&
               o.vision == 0 && o.vision_explicit,
           "explicit --vision 0 wins over --vision-model auto-enable");
  }
  {
    clear_env();
    setenv("XEN_VISION", "0", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--vision-model", "/tmp/Vision-Q8"}, o) == -1 &&
               o.vision == 0 && o.vision_explicit,
           "explicit XEN_VISION=0 wins over --vision-model auto-enable");
  }
  {
    clear_env();
    setenv("XEN_VISION_CPU", "2", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--vision", "1"}, o) == 2,
           "invalid XEN_VISION_CPU=2 exits 2");
  }
  {
    clear_env();
    setenv("XEN_VISION", "2", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--vision-model", "/tmp/Vision-Q8"}, o) == 2,
           "invalid XEN_VISION=2 is not masked by --vision-model auto-enable");
  }
  {
    clear_env();
    setenv("XEN_VISION_MODEL", "/tmp/Vision-Q8/vision.safetensors", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp"}, o) == -1 &&
               o.vision == 1 && !o.vision_explicit && o.vision_model == "/tmp/Vision-Q8/vision.safetensors",
           "XEN_VISION_MODEL auto-enables vision=1 when XEN_VISION is unset");
  }
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter-model", "/tmp/dblaze"}, o) == -1 &&
               o.drafter == 1 && !o.drafter_explicit && o.drafter_model == "/tmp/dblaze",
           "--drafter-model keeps drafter=1 when --drafter is omitted");
  }
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--drafter", "0", "--drafter-model", "/tmp/dblaze"}, o) == -1 &&
               o.drafter == 0 && o.drafter_explicit,
           "explicit --drafter 0 wins over --drafter-model");
  }
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--vision", "1"}, o) == -1 &&
               o.vision_cpu == 0 && !o.vision_cpu_explicit,
           "--vision 1 without --vision-cpu leaves vision_cpu_explicit=false");
  }
  {
    clear_env();
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--vision", "1", "--vision-cpu", "0"}, o) == -1 &&
               o.vision_cpu == 0 && o.vision_cpu_explicit,
           "explicit --vision-cpu 0 sets vision_cpu_explicit=true");
  }
  {
    clear_env();
    setenv("XEN_VISION_CPU", "0", 1);
    xenithium::serve::Options o;
    expect(parse_line({"xenithium-server", "--model", "/tmp", "--vision", "1"}, o) == -1 &&
               o.vision_cpu == 0 && o.vision_cpu_explicit,
           "explicit XEN_VISION_CPU=0 sets vision_cpu_explicit=true");
  }
  // Smart tight-VRAM CPU vision fallback policy
  {
    const auto d_tight = xenithium::serve::decide_vision_cpu_fallback(0, false, 1.2, 2.1);
    expect(d_tight.use_cpu && d_tight.auto_fallback, "tight VRAM (1.2 < 2.1 GiB) auto-falls back to CPU vision");
    const auto d_forced = xenithium::serve::decide_vision_cpu_fallback(0, true, 1.2, 2.1);
    expect(!d_forced.use_cpu && !d_forced.auto_fallback, "explicit --vision-cpu 0 forces GPU even on tight VRAM");
    const auto d_ok = xenithium::serve::decide_vision_cpu_fallback(0, false, 4.5, 2.1);
    expect(!d_ok.use_cpu && !d_ok.auto_fallback, "sufficient VRAM (4.5 >= 2.1 GiB) keeps GPU vision");
    const auto d_cpu = xenithium::serve::decide_vision_cpu_fallback(1, true, 10.0, 2.1);
    expect(d_cpu.use_cpu && !d_cpu.auto_fallback, "explicit --vision-cpu 1 uses CPU without fallback flag");
    const auto d_unk = xenithium::serve::decide_vision_cpu_fallback(0, false, -1.0, 2.1);
    expect(!d_unk.use_cpu && !d_unk.auto_fallback, "unknown VRAM (-1.0) keeps GPU default");
    const auto d_neg = xenithium::serve::decide_vision_cpu_fallback(-1, false, 10.0, 2.1);
    expect(!d_neg.use_cpu && !d_neg.auto_fallback, "negative sentinel vision_cpu_opt=-1 does not force CPU");
  }

  clear_env();
  std::printf("%s (%d failures)\n", g_failures ? "FAIL" : "PASS", g_failures);
  return g_failures ? 1 : 0;
}
