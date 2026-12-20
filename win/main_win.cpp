// xenithium-probe's `dflash` command alone (same arguments as the Linux tool).
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "probe.hpp"
void dflash_check(DfCheckTarget &, const std::string &, const std::vector<int32_t> &, int, int, const std::function<void(bool, const std::string &)> &) {
  throw std::runtime_error("--dflash-check is not in this build");
}
int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::string model, ppl, hot_rank;
  int prompt_len = 0, prompts = 0, generate = 256, depth = 3, threads = 8, shift = 0, tap = 0;
  long long context = 8192;
  bool graphs = true;
  double reserve = -1;
  for (int i = 2; i + 1 < argc; i += 2) {
    const std::string a = argv[i];
    const char *v = argv[i + 1];
    if (a == "--model") model = v;
    else if (a == "--dflash") g_dflash = v;
    else if (a == "--ppl") ppl = v;
    else if (a == "--prompt-len") prompt_len = std::atoi(v);
    else if (a == "--prompts") prompts = std::atoi(v);
    else if (a == "--generate") generate = std::atoi(v);
    else if (a == "--depth") depth = std::atoi(v);
    else if (a == "--threads") threads = std::atoi(v);
    else if (a == "--dflash-shift") shift = std::atoi(v);
    else if (a == "--dflash-tap") tap = std::atoi(v);
    else if (a == "--dflash-cut") g_dflash_cut = std::atof(v);
    else if (a == "--context") context = std::atoll(v);
    else if (a == "--graphs") graphs = std::atoi(v) != 0;
    else if (a == "--reserve") reserve = std::atof(v);
    else if (a == "--tp") g_tp = std::atoi(v);
    else return std::fprintf(stderr, "unknown option %s\n", a.c_str()), 2;
  }
  try {
    return cmd_dflash38(model, g_dflash, ppl, prompt_len, prompts, generate, depth, context, graphs, hot_rank, reserve, threads, shift, tap);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "bline-probe: %s\n", e.what());
    return 1;
  }
}
