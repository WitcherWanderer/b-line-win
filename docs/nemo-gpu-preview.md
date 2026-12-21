# NemoChonk-Nano-95B-A7B on Intel Arc Pro B70 & B60 (`v1.4.2`)

Full SOTA GPU serving for Mistral 5 Nano (**`NemoChonk-Nano-95B-A7B-Preview`**) on **4× B70, 2× B70, 2× B60 (24 GB), and 1× B70 (experimental)** GPUs in B-Line (`v1.4.2`) — built on the community GPU port by **`@TanWeiXuan`** (`#51`) and **`@deriknel`** (`#53`, `#54`, `#55`, `#56`, `#72`).

<p align="center">
  <img src="images/nemo-b70-hero.png" alt="NemoChonk-Nano-95B-A7B v1.4.2 on Intel Arc Pro B70 &amp; B60" width="100%">
</p>

## What's New in `v1.4.2`

- **5-Layer `DBlaze-2 V2` Speculative Drafter (`--drafter 1 --drafter-model DIR --drafter-depth 5`):** Zero-contamination drafter trained on `48,000` on-policy trajectories (`safetensors` + cross-platform `llama.cpp` GGUF `bf16` / `q8_0` / `q4_k_m`), beating both Plain decode (`+14.0–14.5%`) and Native MTP-3 (`+12.1–12.4%`) at model-card **`T=1.0, top_p=0.95`** (Copy Lookup OFF) across 2× B70, 4× B70, and 2× B60.
- **16-Row On-Device SYCL `GpuSampler` (`XEN_NEMO_GPU_SAMPLE=1`, `kMaxRows=16`):** Eliminates host `262K`-vocab logit D2H + CPU softmax overhead across all verify depths up to 16 rows (`+0.08 ms/row` linear scaling, removing the prior `kMaxRows=8` `+11 ms/step` fallback cliff; `0.000 GiB` VRAM).
- **Pareto-Leading `2× B60 (24 GB)` Mixed Pack (`41.38 GiB`, `KL = 0.05681`):** Per-projection mixed `MXFP4` (24 up-proj) + `IQ3_S` / `IQ2_S` with `ReLU²` Zero-Sign Dither + `Q6_K` dense trunk, beating Unsloth `UD-IQ3_XXS` (`KL 0.07035`) while fitting under **`22.8 GiB/card`** at full **`128K --kv int4`** context with `DBlaze-2 V2` active.
- **Native `MXFP4 + Q8_0` Safetensors Pack (`51.3 GiB` incl. `mtp/`, `KL = 0.00467` vs BF16):** Bit-exact copy of all `28/28` Mistral OCP `MXFP4` expert layers (`57,344` tensors) + `Q8_0` dense trunk + exact `BF16` DSA sparse indexers & routers + `F32` norms (`-42.4%` active decode bytes/tok). Also remains compatible with legacy GGUF/`.i4` packs.
- **4-Card `WireQuad` INT8-g32 + 72-Barrier Fusion (`XEN_NEMO_WIRE_I8=1`):** Cuts `TP4` allreduce wire traffic and boosts `TP4` prefill by `+17–30%` (exact BF16 fallback with `XEN_NEMO_WIRE_I8=0`).
- **Full `1M` Context (`1,048,576`) via Rotated 4-Bit KV (`--kv int4`) + Native FP8 E4M3 Indexer:** Cuts `1M` KV+GDP footprint by `-68%` (`10.03 → 3.19 GiB` total), running `1M` live on both `2×` and `4×` B70 (`13.8–16.0 GiB/card` on `4× B70`).
- **All 4 Issue `#72` Fixes & Multi-Slot Concurrency (`--slots 1..8`, `--graphs 1`):** Clean `--drafter 0` disable even when `mtp/` is present, seamless single-slot graphed drafting ↔ concurrent batched decode transitions, EOS fallback, and strict option checks + PR `#65` KV metrics (`vllm:kv_cache_usage_perc`, `xenithium:kv_used_tokens`).
- **Prefix Cache (`snap_fork`), Tier-2 RAM/NVMe Swap & Lossless Copy Lookup:** `--prefix-cache 1`, `--kv-spill-dir ram|/path` (CRC32-verified), and `--copy-lookup 1` (`0.000 GiB` VRAM, bit-exact).
- **30-Layer Pixtral Vision Tower (`1.684 GiB` `Q8-g128`, `--vision-model DIR`):** Fast Card-0 GPU (`--vision 1`, `+1.71 GiB` on Card 0 only, `~84 ms` warm encode, `1.09 s` OCR) or zero-VRAM CPU offload (`--vision-cpu 1`, `+0.000 GiB` GPU VRAM, `2.73 s` OCR), crediting `@deriknel` PR `#55`.
- **Single-Card `1× B70` (`--tp 1`, Experimental):** GPU `IQ2_XXS`/`IQ2_S` loader + `--kv int4` + zero-VRAM CPU Vision (`--vision-cpu 1`). *(Note: sub-4-bit re-quantization from Mistral's native `MXFP4` incurs double-quantization error; flagship `< 0.25` KL at `< 29 GiB` awaits an upstream BF16 release.)*
- **Full API Compatibility & Toolchain:** Serves **OpenAI Chat Completions (`/v1/chat/completions`, `/v1/completions`)**, **OpenAI Responses (`/v1/responses`)**, and **Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`)**; supports Intel **oneAPI `2026.2+`** (including `2026.3+`).

---

## 1. Verified `v1.4.2` Master Benchmarks (`RELEASE-CONDITIONS.md`, `FAULT_DELTA = 0`)

Primary headline follows [`docs/RELEASE-CONDITIONS.md`](RELEASE-CONDITIONS.md): **`T=1.0, top_p=0.95` with Copy Lookup OFF (`--lookup 0 --copy-lookup 0`)** across 10 held-out 5-domain prompts (`2× Math, 2× Code, 2× Tool, 2× Prose, 2× Chat`, `max_tokens=512`) on `xenithium-server`, `FAULT_DELTA = 0` (`SEL`, `errsrc`, `PCIe AER`, `xe` kernel log). Greedy (`T=0.0`) and Copy Lookup ON (`--copy-lookup 1`) are measured and labeled separately.

### 1A. `2× B70` & `4× B70` Head-to-Head (`nemo-sota-mxfp4-q8`, `KL = 0.00467`)

| Topology | Mode | Peak VRAM / Card | **`T=1.0, p=0.95` Decode / Wall `tok/s`** *(vs Plain / vs MTP-3)* | `T=1.0` `tok/step` | `T=1.0` `ms/step` | *Greedy `T=0.0` Decode / Wall `tok/s` (Separate)* |
|---|---|---:|---|---:|---:|---:|
| 2× B70 `TP2` | Plain (`--drafter 0`, Copy OFF) | `25.21 GiB` | `102.0` / `100.6` *(base)* | `1.002` | `9.82 ms` | `110.2` / `108.6` *(base)* |
| 2× B70 `TP2` | Native MTP-3 (`--mtp-depth 3`, Copy OFF) | `26.16 GiB` | `104.3` / `102.5` *(+2.2%)* | `1.932` | `18.52 ms` | `125.2` / `122.8` *(+13.7%)* |
| 2× B70 `TP2` | **DBlaze-2 V2** (`d=5, cut=0.05`, Copy OFF) | `26.14 GiB` | **`116.9`** / `114.7` *(**+14.5%** / **+12.1%** vs MTP-3)* | `1.797` | `15.37 ms` | **`133.4`** / `130.7` *(+21.1%)* |
| 2× B70 `TP2` | *Separate:* DBlaze-2 V2 + **Copy Lookup ON** | `26.16 GiB` | `117.4` / `115.2` *(+15.0% / +12.6% vs MTP-3)* | `1.812` | `15.43 ms` | `136.1` / `133.2` *(+23.5%)* |
| 4× B70 `TP4` | Plain (`--drafter 0`, Copy OFF) | `13.06 GiB` | `120.7` / `119.1` *(base)* | `1.002` | `8.31 ms` | `132.8` / `131.0` *(base)* |
| 4× B70 `TP4` | Native MTP-3 (`--mtp-depth 3`, Copy OFF) | `13.56 GiB` | `122.3` / `120.4` *(+1.4%)* | `1.921` | `15.68 ms` | `145.3` / `142.7` *(+9.4%)* |
| 4× B70 `TP4` | **DBlaze-2 V2** (`d=5, cut=0.02`, Copy OFF) | `13.76 GiB` | **`137.5`** / `135.1` *(**+14.0%** / **+12.4%** vs MTP-3)* | `1.767` | `12.84 ms` | **`155.8`** / `152.8` *(+17.3%)* |
| 4× B70 `TP4` | *Separate:* DBlaze-2 V2 + **Copy Lookup ON** | `13.77 GiB` | `140.9` / `138.4` *(+16.8% / +15.2% vs MTP-3)* | `1.779` | `12.61 ms` | `158.5` / `155.4` *(+19.3%)* |

### 1B. Per-Domain Breakdown (`T=1.0, top_p=0.95`, Copy Lookup OFF — Decode `tok/s`)

| Topology | Domain | Plain `tok/s` | Native MTP-3 `tok/s` (`tok/step`) | **DBlaze-2 V2 `tok/s` (`tok/step`)** | vs Plain | vs MTP-3 |
|---|---|---:|---:|---:|---:|---:|
| 2× B70 `TP2` | Math | `101.3` | `122.4` (`2.299`) | **`150.1`** (`2.655`) | `+48.2%` | `+22.6%` |
| 2× B70 `TP2` | Code | `101.3` | `114.3` (`2.160`) | **`119.6`** (`1.848`) | `+18.0%` | `+4.7%` |
| 2× B70 `TP2` | Tool | `102.0` | `133.7` (`2.494`) | `133.6` (`2.087`) | `+31.0%` | `-0.1%` |
| 2× B70 `TP2` | Prose | `103.0` | `89.8` (`1.635`) | **`100.8`** (`1.475`) | `-2.1%` | `+12.3%` |
| 2× B70 `TP2` | Chat | `102.6` | `93.0` (`1.708`) | **`104.1`** (`1.528`) | `+1.4%` | `+11.9%` |
| 4× B70 `TP4` | Math | `120.2` | `146.5` (`2.294`) | **`177.1`** (`2.614`) | `+47.4%` | `+20.9%` |
| 4× B70 `TP4` | Code | `119.6` | `130.9` (`2.067`) | **`145.5`** (`1.891`) | `+21.6%` | `+11.2%` |
| 4× B70 `TP4` | Tool | `121.4` | `166.9` (`2.565`) | `150.5` (`2.037`) | `+24.0%` | `-9.9%` |
| 4× B70 `TP4` | Prose | `121.5` | `104.5` (`1.638`) | **`122.2`** (`1.513`) | `+0.6%` | `+16.9%` |
| 4× B70 `TP4` | Chat | `121.2` | `109.5` (`1.724`) | **`116.4`** (`1.396`) | `-3.9%` | `+6.3%` |

### 1C. `2× B60 (24 GB)` Mixed Pack (`41.38 GiB`, `KL = 0.05681`, `128K --kv int4`)

<p align="center">
  <img src="images/nemo-quant-pareto.png" alt="NemoChonk-Nano-95B-A7B Quantization Quality vs Size Pareto Frontier" width="100%">
</p>

Measured on `2× B70` verifying all three modes stay strictly under **`23.0 GiB/card`** at full **`128K`** context (exact `EMERALD-739418` NIAH recall `PASS` on an `83,688`-token haystack at `21.83 GiB/card`):

| Mode (`128K --kv int4`, Copy OFF) | Peak VRAM / Card | Fits `2× B60` (`<= 23.0 GiB`) | `T=1.0` Decode / Wall `tok/s` | `T=1.0` `tok/step` | `T=1.0` `ms/step` | *Greedy `T=0.0` Decode / Wall `tok/s`* |
|---|---:|:---:|---:|---:|---:|---:|
| Plain (`--drafter 0`) | **`21.83 GiB`** | **YES** | `86.7` / `83.2` | `1.003` | `11.57 ms` | `92.4` / `88.4` |
| Native MTP-3 (`--mtp-depth 3`) | **`22.81 GiB`** | **YES** | `78.3` / `75.2` | `1.918` | `24.46 ms` | `90.9` / `86.7` |
| **DBlaze-2 V2** (`d=5, cut=0.05`) | **`22.79 GiB`** | **YES** | **`89.9`** / `85.8` *(**+3.7%** vs Plain, **+14.8%** vs MTP-3)* | `1.755` | `19.49 ms` | **`99.6`** / `94.7` *(+7.7% vs Plain)* |

### 1D. Lossless Verification & Issue `#72` Multi-Slot + Graphs Smoke

- **Deterministic Lossless Parity (`LL10`, `max_tokens=32`, `2× B70`):** **`10/10` exact byte-for-byte match** (`DBlaze-2 V2` vs Plain, `0` diffs) at `222.6 tok/s` (`3.297 tok/step`, `+89.9%` vs Plain `117.2 tok/s`).
- **Issue `#72` Multi-Slot + Graphs Smoke (`--slots 4 --graphs 1` w/ `DBlaze-2 V2`, `2× B70`):** **`PASS`** (`0` crashes, `0` leaked slots) — `C=1` lone `122.2 tok/s` (`2.429 tok/step`) → `C=4` concurrent **`234.6 tok/s` aggregate** (`58.1–59.5 tok/s` per user) → `C=1` return `103.6 tok/s` (`2.016 tok/step`, graphed drafting cleanly resumed).

---

## 2. Download Verified Packs (Hugging Face)

- **Main Weight Pack (`51.3 GiB` incl. `mtp/`, for `2×`/`4×` B70):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8) (`KL = 0.00467` vs BF16, `SHA256SUMS` included)
- **30-Layer Vision Pack (`1.684 GiB` `Q8-g128`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8) (`0.9974` GPU / `0.9997` CPU cosine, `SHA256SUMS` included)
- **`DBlaze-2 V2` Drafter & `2× B60` Mixed Pack:** Published alongside `v1.4.2` in the [B-Line Hugging Face Organization](https://huggingface.co/nxtlvltech) (`safetensors` + `llama.cpp` GGUF `bf16`/`q8_0`/`q4_k_m`, `SHA256SUMS` included).

```bash
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8 --local-dir ~/models/nemo-mxfp4-q8
(cd ~/models/nemo-mxfp4-q8 && sha256sum -c SHA256SUMS && cd mtp && sha256sum -c SHA256SUMS)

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
cmake --build build --target xenithium-server xenithium-nemochonk xenithium-test-nemochonk-host -j8
```

---

## 4. Launch Commands

### 4× Arc Pro B70 (`TP4`) with `DBlaze-2 V2` (`137.5 tok/s` `T=1.0`, `1M` Context Capable)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1,2,3"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 4 --kv int4 --context 131072 --slots 4 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --drafter-depth 5 --drafter-cut 0.02 --lookup 0 --graphs 1 --warmup 1
```
*(Set `--context 1048576 --slots 1` for full `1M` context in `13.8–16.0 GiB/card`.)*

### 2× Arc Pro B70 (`TP2`) with `DBlaze-2 V2` (`116.9 tok/s` `T=1.0`)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 2 --kv int4 --context 131072 --slots 4 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --drafter-depth 5 --drafter-cut 0.05 --lookup 0 --graphs 1 --warmup 1
```
*(Omit `--drafter-model` and pass `--mtp-depth 3` to use the built-in 3-step MTP sidecar; pass `--drafter 0` to run plain decode even when `mtp/` is present in the pack.)*

### 2× Arc Pro B60 (`24 GB`) Mixed Pack (`89.9 tok/s` `T=1.0`, `128K` Context in `22.8 GiB/card`)
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/xenithium-server \
  --model ~/models/nemo-2xb60-mixed \
  --host 127.0.0.1 --port 8000 \
  --tp 2 --kv int4 --context 131072 --slots 1 \
  --drafter 1 --drafter-model ~/models/nemochonk-dblaze2-v2 \
  --drafter-depth 5 --drafter-cut 0.05 --lookup 0 --graphs 1 --warmup 1
```

### Full `1M` Context, Multi-Slot (`--slots 8`), RAM Swap & Lossless Copy Lookup
```bash
# Full 1M context (1,048,576 tokens) on 2x or 4x B70
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 \
  --kv int4 --context 1048576 --slots 1 --drafter 0 --graphs 1 --warmup 1

# 8 concurrent users + Prefix Cache + Tier-2 Host-RAM Swap + Lossless Copy Lookup
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 \
  --kv int4 --context 32768 --slots 8 --drafter 0 \
  --prefix-cache 1 --kv-spill-dir ram --copy-lookup 1 --graphs 1 --warmup 1
```

### 30-Layer Pixtral Vision (GPU Card-0 or Zero-VRAM CPU Offload)
```bash
# GPU Card-0 Vision (+1.71 GiB VRAM on Card 0 only, ~84 ms warm encode / 1.09 s OCR)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int8-v4 --drafter 0 --graphs 1 \
  --vision 1 --vision-model ~/models/nemo-vision-q8

# Zero-VRAM CPU Vision (+0.000 GiB GPU VRAM across all cards, 2.73 s OCR)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1;opencl:cpu"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int8-v4 --drafter 0 --graphs 1 \
  --vision-cpu 1 --vision-model ~/models/nemo-vision-q8
```

---

## Credits & Licensing

Built on the community NemoChonk GPU work by **`@TanWeiXuan`** (`#51`) and **`@deriknel`** (`#53–#56`, `#72`). Model weights follow the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`). **B-Line** (Apache-2.0, see [LICENSE](../LICENSE) and [NOTICE](../NOTICE)) is an extensively modified fork originally based on [Xenithium](https://github.com/Niluthon/Xenithium) by **Niluthon** (Apache-2.0, not endorsed).
