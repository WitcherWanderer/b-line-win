# NemoChonk-Nano-95B-A7B on Intel Arc Pro B70 & B60 (`v1.4.3`)

Full SOTA GPU serving for Mistral 5 Nano (**`NemoChonk-Nano-95B-A7B-Preview`**) on **4× B70, 2× B70, 2× B60 (24 GB), and 1× B70 (experimental)** GPUs in B-Line (`v1.4.3`) — built on the community GPU work by **`@TanWeiXuan`** (`#51`), **`@deriknel`** (`#53–#56`, `#72`, `#82`, `#83`), **`@gregnetau`** (`#75`, `#79`), and **`@nicois`** (`#70`).

<p align="center">
  <img src="images/nemo-b70-hero.png" alt="NemoChonk-Nano-95B-A7B v1.4.3 on Intel Arc Pro B70 &amp; B60" width="100%">
</p>

## What's New in `v1.4.3`

- **Adaptive Wide-Tree Speculative Drafting (`tree=7, tree_wide=7, cut=0.25` default out of the box):** Full tree-aware verification across all 32 recurrent GDP layers (unified 1-kernel 32L rollback `k_gdp_rollback_all_layers`, reused for tree `leaf` commit) and all 8 sparse DSA layers (tree-masked indexer & SDPA, in-place KV compaction, GPU tree sampling), pushing **`4× B70` to `212.9 tok/s` (`+54.9%` vs `v1.4.2`)**, **`2× B70` to `158.4–159.9 tok/s` (`+36.8%`)**, and **`2× B60` Mixed Pack to `115.7 tok/s` (`+28.7%`)** at model-card **`T=1.0, top_p=0.95` (Copy Lookup OFF)**.
- **Zero-Flag MoE-Optimal Defaults:** Omitting `--drafter-tree-wide` / `--drafter-cut` automatically selects NemoChonk's MoE-optimal `tree=7, tree_wide=7, cut=0.25` (avoiding the 512-expert `wide=15, cut=0.02` verify cliff while honoring every explicit CLI/env override) and automatically selects `batch=4096` on 32 GB B70 (single-slot `<=256K`), `2048` on multi-slot B70, and `1024` on 24 GB B60 — zero hidden env vars required.
- **`5.3×–8.8×` Wide XMX Prefill (`+74.2%` Faster Than `xe-serve` at `256K`):** 128-GRF `Bin=64, N=16` XMX `s8×s8` MXFP4 MoE prefill + CSR-binned 128-GRF XMX `IQ3_S`/`IQ2_S`/`IQ2_XXS` prefill (`0` extra VRAM; `5.3×` on `2× B60`, **`4.63×` / `1,143 tok/s`** on `1× B70`) + 256-GRF XMX FP8 indexer & online-softmax SDPA (`nemo_dsa_xmx.cpp`) + Chunk-16 WY XMX GDP recurrence (`nemo_gdp_xmx.cpp`) + zero-barrier ESIMD `k_gdp_conv` + `kMoeArN=4096` INT8 wire.
- **Zero-Atomic `TpGpuSampler` (`-1.5 ms/step`) & On-Load INT4 Drafter + `HEAD_W4` (`-0.58 ms/step`):** Work-group local histograms (`launch_hist_fast`) with pinned async D2H readback, plus `--drafter-int4 1` on-load INT4 draft linear weights & draft `lm_head` (`XEN_NEMO_DRAFTER_HEAD_W4=1`, target `lm_head` untouched).
- **Multi-Slot `C=1..8` Scaling (`1→N→1` Auto-Fallback):** Solo requests run Wide-Tree (`verifies_trees()`); concurrent bursts seamlessly switch to multi-slot shared chain drafting (`4× B70 C=8` **`580.0 tok/s`**, `98/user`; `2× B70 C=8` **`349.3` wall / `586.1` sum-of-streams dec**) and resume Wide-Tree when bursts drain (`0` leaked slots).
- **Community PRs Merged:** **`#70`** (`@nicois`: HEIC/HEIF/AVIF still + tile-grid compositing + animated WebP), **`#75`** (`@gregnetau`: opt-in Muse TP4 prefill overlap), **`#79`** (`@gregnetau`: 16-bit ESIMD `E2M1 → bf16` widen), **`#82`** (`@deriknel`: persistent `--kv-spill-dir` restart reload, verified `3/3` byte-exact), **`#83`** (`@deriknel`: decode-once FP8 indexer scoring).
- **Full Stack Preserved:** Native bit-exact `MXFP4 + Q8_0` (`KL = 0.00467`), Pareto-leading `2× B60` Mixed Pack (`41.38 GiB`, `KL = 0.05681`), `1M` Context (`--kv int4`, **`1M` NIAH `4/4 PASS` at `1,245 tok/s`**), 30-layer Pixtral Vision (`1.09 s` GPU / `2.73 s` CPU), OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic (`/v1/messages`) APIs, and Intel **oneAPI `2026.2+`**.

---

## 1. Verified `v1.4.3` Master Benchmarks (`RELEASE-CONDITIONS.md`, `FAULT_DELTA = 0`)

All primary decode numbers follow [`docs/RELEASE-CONDITIONS.md`](RELEASE-CONDITIONS.md): **`T=1.0, top_p=0.95` with Copy Lookup OFF (`--lookup 0 --copy-lookup 0`)** across 10 held-out 5-domain prompts (`2× Math, 2× Code, 2× Tool, 2× Prose, 2× Chat`, `max_tokens=512`) on `xenithium-server`, `FAULT_DELTA = 0` (`SEL`, `errsrc`, `PCIe AER`, `xe` kernel log), and **`10/10` byte-exact lossless verification (`ndiff = 0`)**. Greedy (`T=0.0`) and Copy Lookup ON (`--copy-lookup 1`) are measured and labeled separately.

### 1A. `4× B70`, `2× B70`, `2× B60` & `1× B70` Headline Decode (Copy Lookup OFF)

| Setup | Pack & Mode | Peak VRAM / Card | **`T=1.0, p=0.95` Decode / Wall `tok/s`** | vs `v1.4.2` Chain | *Greedy `T=0.0` (Separate)* |
|---|---|---:|---|---:|---:|
| **4× B70 `TP4`** | `MXFP4+Q8`, **Wide-Tree `tw7`** (`cut=0.25, dint4=1`) | `15.04 GiB` | **`212.9`** / `197.5` *(real `tw7` `208.0` / `191.3`; Math `271.4`, Tool `270.8`, Code `232.3`)* | **`+54.9%`** *(+76.5% vs Plain `120.7`)* | **`226.9–237.2`** *(Copy ON `242.3`)* |
| **2× B70 `TP2`** | `MXFP4+Q8`, **Wide-Tree `tw7`** (`cut=0.30, dint4=1`) | `27.66 GiB` | **`158.4–159.9`** / `147.4` *(Tool `231.5`, Math `206.5`, Code `162.3`)* | **`+36.8%`** *(+56.7% vs Plain `102.0`)* | **`183.5–185.5`** *(Copy ON `163.0` `T=1.0`)* |
| **2× B60 `24 GB`*** | `2×B60 Mixed` (`41.38 GiB`, `KL 0.0568`), **Wide-Tree `tw7`** (`batch=1024`) | **`22.76 GiB`** | **`115.7`** / `106.7` *(Tool `162.8`, Math `140.8`, Code `116.6`, Prose `99.7`, Chat `105.6`)* | **`+28.7%`** *(+33.4% vs Plain `86.7`)* | **`123.9`** / `114.0` *(+24.4% vs `99.6`)* |
| **1× B70 `TP1`** (exp.) | `IQ2_S+IQ2_XXS` (`28.5 GiB`, `36K --kv int4`), `iq_xmx=1` | `30.48 GiB` | **`63.3`** *(4K **`1,143 tok/s`**, **`4.63×`**; 32K **`1,127`**)* | — | **`66.6`** *(`5/5` exact)* |

*\*`2× B60` Mixed Pack measured on `2× B70` confirming resident VRAM strictly `<= 22.76 GiB/card` (`<= 23.0 GiB/card`, leaving `>= 1.24 GiB/card` headroom on 24 GB B60) for both Wide-Tree decode and `128K` prefill (`22.02 GiB/card`). Real Wide-Tree width sweep on `4× B70` confirmed `tw7` (`208.00 tok/s`) beats `tw9` (`203.32`) and `tw11` (`202.02`) at `T=1.0`.*

### 1B. Multi-Slot Concurrency (`--slots 8 --graphs 1`, `ctx=16K`, `max_tokens=256`, Copy Lookup OFF)

Solo `C=1` runs Wide-Tree (`tw7`); `C=2..8` automatically engages shared multi-slot chain drafting (`0` crashes, `0` leaked slots, verified clean `C=8 → C=1` Wide-Tree resumption at `182.6 tok/s` decode on `2× B70`).

| Topology (Peak VRAM / Card) | Concurrency | **`T=1.0` Agg Decode `tok/s`** (`per-user`) | **`T=1.0` Agg Wall `tok/s`** (`per-user`) | *Greedy `T=0.0` Agg Decode / Wall `tok/s`* |
|---|---:|---:|---:|---:|
| **4× B70 `TP4`** (`15.73 GiB/card`) | `C=1` | **`249.7`** (`249.7/u`) | `176.6` (`176.6/u`) | `256.4` dec |
| **4× B70 `TP4`** (`15.73 GiB/card`) | `C=2` | **`349.7`** (`200.1/u`) | `263.4` (`131.7/u`) | `418.0` dec (`246.2/u`) |
| **4× B70 `TP4`** (`15.73 GiB/card`) | `C=4` | **`470.5`** (`147.4/u`) | `364.4` (`91.1/u`) | `503.1` dec (`165.1/u`) |
| **4× B70 `TP4`** (`15.73 GiB/card`) | `C=8` | **`580.0`** (`98.4/u`) | `439.5` (`54.9/u`) | **`626.0`** dec (`101.3/u`) |
| **2× B70 `TP2`** (`27.71 GiB/card`) | `C=1` | **`202.6`** (`202.6/u`) | **`168.2`** (`168.2/u`) | `184.6` dec / `156.2` wall |
| **2× B70 `TP2`** (`27.71 GiB/card`) | `C=2` | **`324.6`** (`162.3/u`) | **`235.1`** (`117.6/u`) | `310.5` dec / `235.1` wall |
| **2× B70 `TP2`** (`27.71 GiB/card`) | `C=4` | **`430.4`** (`107.6/u`) | **`284.0`** (`71.0/u`) | `438.5` dec / `301.2` wall |
| **2× B70 `TP2`** (`27.71 GiB/card`) | `C=8` | **`586.1`** (`73.3/u`) | **`349.3`** (`43.7/u`) | `582.2` dec / **`381.4`** wall |

*(On `2× B70` `C=8`, two tool prompts finished naturally early at 134 and 119 tokens while 6 streams ran to 256 tokens, so Wall Agg `349.3 tok/s` is the conservative end-to-end throughput and Sum-of-Streams Decode `586.1 tok/s` reflects active per-stream decode speed.)*

### 1C. Cold Prompt Prefill Ladder (`4K → 256K` & `1M` NIAH `4/4 PASS`, `--kv int4`)

<p align="center">
  <img src="images/nemo-quant-pareto.png" alt="NemoChonk-Nano-95B-A7B Quantization Quality vs Size Pareto Frontier" width="100%">
</p>

| Prompt Length | **`2× B70` `MXFP4+Q8`** (`27.47 GiB/card`, `b4096`) | `xe-serve` `2× B70` Ref | `2× B70` vs `xe-serve` | **`4× B70` `MXFP4+Q8`** (`b4096`) | **`2× B60` Mixed** (`22.02 GiB/card`, `b1024`) |
|---:|---:|---:|---:|---:|---:|
| **`4K`** (`4,096`) | **`4,508 tok/s`** (`0.91 s`) | `6,791` | `-33.6%` | **`4,775 tok/s`** | **`3,557 tok/s`** (`1.15 s`) |
| **`32K`** (`32,768`) | **`4,052 tok/s`** (`8.09 s`) | `6,117` | `-33.8%` | — | **`3,235 tok/s`** (`10.13 s`) |
| **`64K`** (`65,536`) | **`3,829 tok/s`** (`17.12 s`) | `5,497` | `-30.3%` | — | — |
| **`128K`** (`131,072`) | **`3,615 tok/s`** (`36.25 s`) | `3,730` | `-3.1%` | **`3,819 tok/s`** | **`2,921 tok/s`** (`44.88 s`, **`5.3×`** vs `v1.4.2`) |
| **`256K`** (`262,144`) | **`3,330 tok/s`** (`78.72 s`) | `1,912` | **`+74.2%` (`1.74×`)** | — | — |

- **`1M` Context NIAH (`--kv int4`, `2× B70`):** **`4/4 PASS`** exact recall across the full `1,048,576`-token window (`1,245 tok/s` prefill at `1M`).
- **`1× B70` `IQ2_S+IQ2_XXS` Prefill (`28.5 GiB`, `+0.000 GiB` extra VRAM):** `4K` **`1,143 tok/s`** (**`4.63×`** vs `v1.4.2` `247 tok/s`), `32K` **`1,127 tok/s`** (saving `103 s`!).
- **Top-1 Parity:** `2× B60` Mixed (`b1024` & `b4096`) and `2× B70` `MXFP4+Q8` produce identical top-1 picks (`1032 / 1032 / 21449`) across `4K / 32K / 128K`.

### 1D. Lossless Parity & PR `#82` Persistent Tier-2 KV Spill Restart

- **Real Wide-Tree `LL10` Lossless Parity (`tree=7(wide=7)` vs chain, `4× B70`):** **`10/10` exact match (`ndiff = 0`)**, `2.805 tok/step`, `7.823 ms/step`.
- **PR `#82` Tier-2 KV Spill Cold Restart (`--kv-spill-dir`, `2× B70`):** **`3/3` byte-exact output match (`0` mismatch)** after full server restart (`114.46 MiB` spilled across 3 `2,607`-token prompts, restored cleanly from `index.bin` with `0` skipped files).

---

## 2. Download Verified Packs (Hugging Face)

- **Primary `2×/4× B70` Weight Pack (`51.3 GiB` incl. `mtp/`, `KL = 0.00467`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8)
- **`2× B60 (24 GB)` Mixed Pack (`41.38 GiB`, `KL = 0.05681`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-2xB60-Mixed`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-2xB60-Mixed)
- **Cross-Platform `DBlaze-2 V2` Drafter (`safetensors` + `llama.cpp` GGUF `bf16`/`q8_0`/`q4_k_m`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2)
- **30-Layer Pixtral Vision Pack (`1.684 GiB` `Q8-g128`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8)

```bash
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8 --local-dir ~/models/nemo-mxfp4-q8
(cd ~/models/nemo-mxfp4-q8 && sha256sum -c SHA256SUMS && cd mtp && sha256sum -c SHA256SUMS)

hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-DBlaze-V2 --local-dir ~/models/nemochonk-dblaze2-v2
(cd ~/models/nemochonk-dblaze2-v2 && sha256sum -c SHA256SUMS)

# Optional Vision Tower (GPU Card-0 or zero-VRAM CPU offload)
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8 --local-dir ~/models/nemo-vision-q8
(cd ~/models/nemo-vision-q8 && sha256sum -c SHA256SUMS)
```

---

## 3. Build (Linux, NEO `26.44`, oneAPI `2026.2+`)

```bash
source scripts/oneapi-env.sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DXENITHIUM_NEMOCHONK=ON -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target bline-server xenithium-nemochonk xenithium-test-nemochonk-host -j8
```
*(`build/bline-server` symlinks to `build/xenithium-server`, which remains available as a compatible binary for existing scripts.)*

---

## 4. Launch Commands (Zero Hidden Env Vars Required)

In `v1.4.4`, Wide-Tree (`TP1/TP2`: `tree=7, tree_wide=5, cut=0.08`; `TP4`: `tree=7, tree_wide=7, cut=0.25`), on-load INT4 drafter + `HEAD_W4`, 256-bin/1-DMA `TpGpuSampler`, fused small-row MXFP4 MoE + ESIMD streams/wht64/128-GRF DSA decode, XMX prefill (`MXFP4`, `IQ3_S`/`IQ2_S`, `DSA`, `GDP`), INT8 wire, and VRAM-safe auto prefill batching (`4096` / `2048` on B70, `1024` on B60) are all **enabled by default**.

### 4× Arc Pro B70 (`TP4`) with `DBlaze-2 V2` (`212.9 tok/s` solo `T=1.0`, `580 tok/s` @ `C=8`, `1M` Capable)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1,2,3"
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 4 --kv int4 --context 131072 --slots 8 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --lookup 0 --graphs 1 --warmup 1
```
*(Set `--context 1048576 --slots 1` for full `1M` context in `15.0 GiB/card`.)*

### 2× Arc Pro B70 (`TP2`) with `DBlaze-2 V2` (`159.9 tok/s` solo `T=1.0`, `349 wall / 586 dec` @ `C=8`)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 2 --kv int4 --context 131072 --slots 4 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --lookup 0 --graphs 1 --warmup 1
```
*(Pass `--drafter-cut 0.25 --drafter-tree-wide 7` to override the `TP2` `wide=5, cut=0.08` default; pass `--drafter-tree 0 --drafter-depth 5` to force chain mode; omit `--drafter-model` and pass `--mtp-depth 3` for built-in MTP-3; pass `--drafter 0` for plain decode.)*

### 2× Arc Pro B60 (`24 GB`) Mixed Pack (`115.7 tok/s` `T=1.0`, `128K` Prefill `2,921 tok/s` in `<= 22.8 GiB/card`)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/bline-server \
  --model ~/models/nemo-2xb60-mixed \
  --host 127.0.0.1 --port 8000 \
  --tp 2 --kv int4 --context 131072 --slots 1 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --lookup 0 --graphs 1 --warmup 1
```
*(Real 24 GB B60 hardware automatically selects `batch=1024`; when simulating B60 VRAM on 32 GB B70 cards, pass `XEN_NEMO_BATCH=1024` to enforce the exact `<= 22.76 GiB/card` cap.)*

*(Those batch sizes are ceilings: the engine loads the weights, the KV slots and the drafter first, then takes the largest batch, halving down to 128, that fits the VRAM left on every card with room for the vision tower and `--reserve-gib` (at least 0.5 GiB). If 128 does not fit it stops with the numbers. `XEN_NEMO_BATCH=N` skips all of that.)*

### Full `1M` Context, Persistent Tier-2 KV Spill & Lossless Copy Lookup
```bash
# Full 1M context (1,048,576 tokens) on 2x or 4x B70
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 \
  --kv int4 --context 1048576 --slots 1 --drafter 0 --graphs 1 --warmup 1

# Persistent disk Tier-2 KV spill (PR #82, survives server restarts) + Copy Lookup
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 \
  --kv int4 --context 32768 --slots 8 --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --prefix-cache 1 --kv-spill-dir /var/cache/bline-spill --copy-lookup 1 --graphs 1 --warmup 1
```

### 30-Layer Pixtral Vision (GPU Card-0 or Zero-VRAM CPU Offload + PR `#70` HEIC/AVIF/WebP)
```bash
# GPU Card-0 Vision (+1.71 GiB VRAM on Card 0 only, ~84 ms warm encode / 1.09 s OCR)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int4 --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --graphs 1 --vision 1 --vision-model ~/models/nemo-vision-q8

# Zero-VRAM CPU Vision (+0.000 GiB GPU VRAM across all cards, 2.73 s OCR)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1;opencl:cpu"
build/bline-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int4 --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --graphs 1 --vision-cpu 1 --vision-model ~/models/nemo-vision-q8
```

---

## Credits & Licensing

Built on the community NemoChonk and B-Line work by **`@TanWeiXuan`** (`#51`), **`@deriknel`** (`#53–#56`, `#72`, `#82`, `#83`), **`@gregnetau`** (`#75`, `#79`), and **`@nicois`** (`#70`). Model weights follow the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`). **B-Line** (Apache-2.0, see [LICENSE](../LICENSE) and [NOTICE](../NOTICE)) is an extensively modified fork originally based on [Xenithium](https://github.com/Niluthon/Xenithium) by **Niluthon** (Apache-2.0, not endorsed).
