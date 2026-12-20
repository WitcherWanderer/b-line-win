# B-Line Release & Benchmark Conditions

<sub>B-Line, built on Niluthon's Xenithium. These conditions govern every engine build, model pack, drafter, and headline benchmark published from `v1.4.0-rc2` onward (earlier historical benchmark charts remain archived with their own run notes).</sub>

B-Line publishes numbers that users can reproduce on real Intel Arc hardware under real model-card settings. Speed only ships after correctness, memory safety, and zero new hardware faults (`FAULT_DELTA = 0`) are verified.

---

## 1. Benchmark & Sampling Rules

1. **Model-card sampling is the headline.**
   - Every headline throughput number uses the model card's recommended sampling parameters and default thinking mode (for Muse-Glimmer-1.5-30B: `temperature=1.0`, `top_p=0.95`, `top_k=64`, thinking ON).
   - Headlines report **median** (alongside pooled) decode `tok/s` across held-out multi-prompt suites — our standard Muse suites are 20 held-out GSM8K prompts and a 5-domain held-out mix (Math, Code, Chat, Prose, Tool Use), alongside [bench-guide.md](bench-guide.md) — never a cherry-picked single prompt.
2. **Greedy, CLI, and peak numbers are always labeled separately.**
   - Greedy (`temperature=0.0`) is used for deterministic parity checks (`ndiff=0`) and may be reported in secondary rows clearly marked `temp=0.0 (greedy)`. It is never presented as a `temp=1.0` headline.
   - Direct CLI harness runs (`xenithium-muse-engine`) are labeled separately from full HTTP OpenAI-compatible server runs (`xenithium-server`).
3. **Copy-assisted lookup stays OFF on standard benchmarks.**
   - Context copy lookup (`--copy-lookup 1`) is **disabled (`0`)** on every standard headline benchmark.
   - Workloads where copy lookup helps (code editing, document quoting, structured echo) are reported only in dedicated side-by-side `OFF vs ON` tables on the identical binary and prompts, paired with a non-regression check on GSM8K and open chat.
4. **Prefix caching and KV swap are never mixed into cold runs.**
   - Standard cold prefill and decode runs disable or cache-bust prefix reuse (see [bench-guide.md](bench-guide.md)).
   - Prefix-cache (`--prefix-cache`) and Host-RAM/NVMe KV spill/restore (`--kv-spill-dir`) speedups are reported separately with exact cold vs. warm TTFT and restore latency.

---

## 2. Lossless Speculative Decoding & Custom Drafters

1. **Exact target distribution preservation.**
   - Neural draft proposal paths (DFlash-2, wide draft trees via `--drafter-tree-wide`, and custom DBlaze drafters) and context-copy proposal paths (`--copy-lookup 1`) only propose candidate tokens — every proposed token is verified by the target model through the same lossless speculative verification / rejection-sampling step.
   - No candidate token is blindly emitted: outputs preserve the exact target model distribution at `temp > 0` and match target argmax token-for-token (`ndiff=0`) at `temp = 0`.
2. **Full vocabulary by default.**
   - Muse headline runs use the full `202,048`-token vocabulary (`--draft-vocab 0`) sharing the target model's QAT `lm_head` (`XEN_MUSE_QAT_HEAD=1`). Truncating the draft vocabulary is not permitted for Muse headlines.
3. **Zero-contamination custom drafters.**
   - Any B-Line-trained drafter (such as `DBlaze` for Muse or Qwen4) must pass an automated **zero-contamination audit** before publication: zero exact prompt matches and zero 8-gram overlaps against any held-out evaluation prompt.
   - Every published drafter is evaluated head-to-head against the upstream stock drafter on the exact same engine binary, flags, and held-out suites (both GSM8K and 5-domain).

---

## 3. Weight, KV Cache & Hardware Disclosure

Every published table or release note must disclose:

- **Exact weight pack and provenance:** whether weights come from the upstream trained quantization checkpoint (for example, Meta's official INT4 QAT `group=256` weights repacked losslessly via `scripts/muse/build_qat_pack.py`, which requires a byte-exact SHA-256 verification against the source checkpoint tensors) or from a BF16 re-quantization (`W4-g32`, `IQ4-XS`, `Mix-A18`, `Mix-B22`).
- **Exact KV cache format and measured VRAM:** `bf16`, `int8`, or rotated group-64 `int4` (`--kv int4`), using real measured GPU footprints re-measured on any KV layout change (never unverified estimates). Verified reference footprints for Muse-Glimmer-1.5-30B per user: `128K` KV = `965 MB` (`int8`) / `526 MB` (`int4`); `1M` KV = `6.76 GiB` (`int8`) / `3.69 GiB` (`int4`).
- **Exact GPU count, topology, and interconnect:** `TP1`, `TP2` P2P vs. non-P2P host mode (`XEN_P2P_MODE=host`, e.g. chipset PCIe slots), or `TP4` peer quad, plus card model, NEO compute-runtime version, oneAPI version, and the full launch command/flags.
- **Checksums:** every downloadable model pack, vision pack, drafter, or prebuilt engine archive ships with `SHA256SUMS` (see [releasing.md](releasing.md)).

---

## 4. Quality & Correctness Gates

No optimization or feature is merged unless it passes every applicable gate:

| Gate | Requirement |
|---|---|
| **Reference Parity** | New kernels and quant layouts verify greedy token parity and teacher-forced logit accuracy against the FP32/BF16 reference (`xenithium-muse-forward`, `tests/muse_ref.py`, or `xenithium-muse-engine`). |
| **Long-Context Recall (NIAH) & Lossless Spill** | Every KV precision (`bf16`, `int8`, `--kv int4`), prefix cache, and Tier-2 Host-RAM/NVMe KV spill path passes Needle-in-a-Haystack exact recall at long context (`50K–128K+`). Because prefix snapshots and Host-RAM/NVMe spill store raw KV pages verbatim (in-memory buffers for prefix/Host-RAM, CRC32-verified files on NVMe), cache hits and swap restores must also achieve bit-exact greedy parity (`ndiff=0`). |
| **Task Parity** | Compressed KV (`--kv int4`) and decode optimizations must preserve task accuracy on held-out GSM8K (no quality regression vs. `int8`/`bf16`). |
| **Multi-Slot Isolation** | Concurrent serving (`--slots 1..8`, including oversubscribed RAM/NVMe swap pools) must demonstrate zero cross-slot prompt/KV leakage, accurate per-slot fill metrics, and zero leaked allocations after slot release. |
| **Chat & Tool-Call Parsing** | Model-specific chat/reasoning/tool parsers must pass the full unit test suite (e.g. `chat-muse` 200/200) and live OpenAI API smoke tests covering plain replies, separated reasoning, and single/parallel typed tool calls. |
| **Multimodal / Vision** | Vision encoders (`--vision 1` GPU and `--vision-cpu 1` CPU offload) must pass embedding cosine similarity against the FP32 reference, visual Q&A accuracy across `TP1`/`TP2`/`TP4` and concurrent multimodal requests, and no text-only decode regression within measurement noise on same-binary `OFF` vs `ON` A/B runs (measured `0.0%` on Muse). |

When a faster kernel or flag hurts accuracy, breaks parity, or causes unstable generation, it is rejected or gated off rather than shipped.

---

## 5. Hardware Safety & Fault Gate (`FAULT_DELTA = 0`)

Every release candidate benchmark, multi-slot stress run, and long-context test captures all applicable hardware fault counters immediately **before test start** and immediately **after test completion**, requiring `delta = after - before == 0` across every counter:

- **GPU / kernel `xe` driver logs:** zero new `xe` faults, `DEVICE_LOST`, or engine hangs (comparing pre- vs. post-run fault-line counts in `journalctl -k -b`, corroborated by post-run log inspection).
- **PCIe AER / SERR errors:** zero new PCIe errors via the platform error watcher (`errsrc`).
- **BMC / IPMI SEL events:** zero new hardware events in the IPMI system event log (on servers equipped with IPMI).

Any kernel, flag combination, or draft tree shape that triggers a GPU reset, out-of-bounds memory fault, or PCIe error is immediately blocked and documented until root-caused and fixed.

---

## 6. Independent Audit & Clean Packaging

1. **Independent review before merge:** Every new kernel, runtime subsystem, repack/training script, and release document undergoes an independent peer or second-agent code and claim audit (`VERDICT: PASS`) checking bounds safety, concurrency/race conditions, rollback safety, and factual alignment with measured logs.
2. **Clean, reproducible public releases:** Release branches exclude local scratch scripts, host-specific paths, and credentials; prebuilt tarballs are packed reproducibly per [releasing.md](releasing.md) and linked cleanly against supported user-space runtimes.
3. **Clear attribution:** Upstream work (Niluthon's Xenithium, Meta Superintelligence Labs' Muse-Glimmer-1.5, and community PRs/replications) is explicitly credited in release notes and documentation.
