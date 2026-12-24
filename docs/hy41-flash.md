# Tencent Hy4.1-flash on Intel Arc (`B-Line v1.5.4`)

Native B-Line C++20/SYCL/ESIMD architecture guide for **[tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4)** packaged in the combined **Wave 1 + Wave 2** unified Hugging Face hub **[nxtlvltech/Tencent-Hy4.1-Flash-B-Line](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line)**.

`bline models install hy41-flash --tier auto` automatically picks the highest-quality **100% pure-VRAM** pack for your Intel Arc Pro GPUs (`4× B70`, `3× B70`, `4× B60`, `2× B70`, `2× B60`), or the official lossless `INT4-Main/` pack with pinned Host-RAM AVX2 hot/cold MoE offload on `1× B70` (or explicitly on any `1×–4×` setup via `--tier INT4-Main`).

---

## Architecture Summary

- **Backbone (`HYV4FlashForConditionalGeneration`):** `42` layers (`1` dense + `41` MoE with `512` routed experts, `16` active + `1` shared expert), `hidden_size = 3072`, `vocab_size = 120,832`, **`1M` max context (`1,048,576`)**.
- **Hybrid Attention:** `12` DeepSeek Sparse Attention (`DSA`, `32Q/32KV` absorbed MLA `kv_lora_rank = 512`, `q_lora_rank = 1024`, `index_topk = 2048`) + `30` Sliding-Window Attention (`SWA`, `64Q`, window `512`) + `4`-stream IHC hyper-connections (`hc_mult = 4`).
- **Wave 1E Roofline Engine:** Runtime `Q8_G32` VNNI-2 XMX DPAS dense trunk (`-4.20 GiB/card` VRAM, `LM_STREAM=0` L2 caching), 2-hop `WIRE_I8` P2P AllReduce (`136 B / 128 elems`), persistent **`L0-42L-single` SYCL command graphs** (zero host roundtrips across all 42 layers), and 8 kernel fusions.
- **Wave 2 Xe2 XMX ESIMD MoE Kernels (`INT4-g128` + Mixed `IQ3_S / IQ2_S / IQ2_XXS`):** `dpas<8, 1/4/8>` BF16-XOR + K-split SLM kernels (`22` ESIMD kernels, max `124 B` payload, `0` register spills) running all 41 MoE layers in `1.5–2.2 ms` (`0.038–0.054 ms/layer`) for `k=1..8` `DFly2.1` tokens inside `L0-42L-single`, plus a 64-thread AVX2+FMA EPYC host MoE pool (`142.3 GB/s`) + `Hy41HotRanker` (`hy41.xrc`) for `1× B70` cold experts.
- **Native 4-Layer Engram (`HY41ENG1` `FP8-E4M3`):** Native n-gram memory tables at layers `L1, L11, L21, L31`. Stored in `Engram-FP8/` (`61.47 GiB`, `0.000000` bit-exact to upstream `118.02 GiB` BF16) and served strictly outside GPU VRAM (`0.000 GiB` VRAM via Host RAM `mmap` `< 5 µs/tok` or NVMe `pread` `< 0.15 ms/tok`).
- **Speculative Decoding (`DFly2.1/`):** 5-layer KV/Index-shared drafter (`1.19 GiB`, `1.16 GiB` VRAM) reading target layers `[25, 29, 33, 37, 41]`, delivering lossless `exact_match=True` speedups up to **`44.1 / 44.4 tok/s`**!
- **Multimodal Vision (`Vision-SigLIP2-Q8/`):** 27-layer `SigLIP2` native vision tower (`0.62 GiB`, `Q8-g128`, `min_sqnr_db = 39.018`, `min_cos = 0.999943`, up to `2048×2048` resolution; GPU or `0.000 GiB` CPU mode).

---

## Combined Wave 1 + Wave 2 Unified Hugging Face Folders (`SHA256SUMS` Verified)

| Folder | Size | Recipe / Role | Target Hardware | V2 Full-Vocab KL | Top-1 Agree | Status |
|---|---:|---|---|---:|---:|---|
| `INT4-Main/` | `80.53 GiB` | Official lossless `INT4-g128` experts + `FP8/BF16` trunk (`51/51` SHA256) | `4× B70 (128 GB)` / `3× B70 (96 GB)` pure VRAM, or `1×/2× B70` Hybrid | **`0.00000`** (exact) | **`100.00%`** | **Pick 1 main pack** |
| `3xB70-96GB-IQ3S-Flagship/` | `71.14 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ3_S`, `dn`: `26× INT4 + 15× IQ3_S`) | `3× B70 (96 GB)` or `4× B60 (96 GB)` pure VRAM (`23.99 GiB` weights) | **`0.02085`** | **`95.62%`** | **Pick 1 main pack** |
| `2xB70-64GB-IQ2S-Mix/` | `57.56 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ2_S`, `dn`: `33× IQ3_S + 8× IQ2_S`) | `2× B70 (64 GB)` pure VRAM (`28.39 GiB` weights) | **`0.06291`** | **`91.25%`** | **Pick 1 main pack** |
| `2xB60-48GB-IQ2XXS-Mix/` | `45.97 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ2_XXS`, `dn`: `16× IQ2_S + 25× IQ2_XXS`) | `2× B60 (48 GB)` pure VRAM (`22.60 GiB` weights) | **`0.11192`** | **`89.69%`** | **Pick 1 main pack** |
| `Engram-FP8/` | `61.47 GiB` | Native 4-layer `HY41ENG1` `FP8-E4M3` tables (`9/9` SHA256) | **`0.000 GiB` VRAM** (Host RAM `mmap` or NVMe `pread`) | `0.00000` (exact) | `100.00%` | **Required for full quality** |
| `DFly2.1/` | `1.19 GiB` | 5-layer KV/Index-shared speculative drafter (`2/2` SHA256) | `1.16 GiB` VRAM (or `0.000 GiB` CPU) | lossless | `exact_match` | Optional |
| `Vision-SigLIP2-Q8/` | `0.62 GiB` | 27-layer `SigLIP2` vision tower up to `2048×2048` (`2/2` SHA256) | `~0.62 GiB` VRAM (or `0.000 GiB` CPU) | `cos 0.999943` | — | Optional |

---

## Verified Hardware Matrix (`1×, 2×, 3×, 4×` Intel Arc Pro B70 / B60, `FAULT_DELTA = 0`)

All headlines follow `docs/RELEASE-CONDITIONS.md` (model-card `T=1.0, p=0.95` Copy-OFF first, greedy labeled separately, `NEO 26.44.40734.8`, `SYCL_UR_USE_LEVEL_ZERO_V2=1`, `FAULT_DELTA = 0`):

| Hardware | Pack | Residency (`Card 0` Weights / Cold RAM) | RAM Floor (`pread` / `mmap`) | Plain Decode (`T=1.0`) | `DFly2.1` Decode (`T=1.0` / Greedy) | `4K` Prefill | Notes |
|---|---|---|---:|---:|---:|---:|---|
| **4× Arc Pro B70 (128 GB)** | `INT4-Main/` | `20.60 GiB` / `0.00 GiB` (`100%` VRAM) | `16 GiB` / `80 GiB` | **`30.3 tok/s`** | **`37.0 tok/s`** (`exact_match`) | **`471.9 tok/s`** | `C=4`: **`88.5 tok/s`**; **`1M` KV in `24.41 GiB/card`**, `81K` NIAH exact! |
| **3× Arc Pro B70 (96 GB)** | `3xB70-96GB-IQ3S-Flagship/` | `23.99 GiB` / `0.00 GiB` (`100%` VRAM) | `16 GiB` / `80 GiB` | **`34.8 tok/s`** | **`44.1` / `44.4 tok/s`** (`exact_match`) | **`312.0 tok/s`** | **`1M` `int4` KV fits in `27.80 GiB/card`** (`34.1 tok/s` plain @ `1M`)! |
| **3× Arc Pro B70 (96 GB)** | `INT4-Main/` | `27.12 GiB` / `0.00 GiB` (`100%` VRAM) | `16 GiB` / `80 GiB` | **`30.7 tok/s`** | **`38.3 tok/s`** (`exact_match`) | — | Lossless `INT4-Main` `100%` pure VRAM via `Q8_G32` dense! |
| **2× Arc Pro B70 (64 GB)** | `2xB70-64GB-IQ2S-Mix/` | `28.39 GiB` / `0.00 GiB` (`100%` VRAM) | `16 GiB` / `80 GiB` | **`32.3 tok/s`** | **`40.6` / `42.6 tok/s`** (`exact_match`) | **`391.3 tok/s`** | **`+59%`** vs Hybrid `INT4-Main` (`26.7 tok/s`), `0` cold RAM! |
| **2× Arc Pro B60 (48 GB)** | `2xB60-48GB-IQ2XXS-Mix/` | `22.60 GiB` / `0.00 GiB` (`100%` VRAM) | `16 GiB` / `80 GiB` | **`32.4 tok/s`** | — | **`391.2 tok/s`** | **`22.74 GiB/card <= 23.0 GiB` B60 cap** (32K `int4` KV, `0` cold RAM)! |
| **2× Arc Pro B70 (64 GB)** | `INT4-Main/` (Hybrid) | `28.59 GiB` / `11.29 GiB` (`92.4%` VRAM) | `64 GiB` / `128 GiB` | **`22.1–24.1 tok/s`** | **`26.7 tok/s`** (`exact_match`) | — | Lossless `INT4-Main` + `hy41.xrc` + 64T AVX2 cold MoE |
| **1× Arc Pro B70 (32 GB)** | `INT4-Main/` (Hybrid) | `28.53 GiB` / `49.89 GiB` (`64.4%` VRAM) | `96 GiB` / `160 GiB` | **`16.6–19.1 tok/s`** | **`19.4 tok/s`** (`exact_match`) | — | Lossless `INT4-Main` on a single `32 GB` GPU! |

### `1M` Context NIAH Proof (`4× Arc Pro B70`, `--context 1048576 --kv int4 --graphs 1`)
- **Footprint:** **`24.41 GiB/card`** (`20.60 GiB` weights + `3.81 GiB` `1M` `int4` KV, `cold_ram = 0.00 GiB`, `L0-42L-single`).
- **`40,773` tokens (`50%` depth, `ORION-48291-QUARTZ`):** **`295.6 tok/s`** E2E prefill, **EXACT passkey match**.
- **`81,473` tokens (`35%` depth, `COBALT-91743-NOVA`):** **`215.1 tok/s`** E2E prefill, **EXACT passkey match** (`>100×` beyond the 511-token SWA window, proving DSA MLA long-context recall!).
- **Hardware Fault Gate:** **`FAULT_DELTA = 0`** (`SEL=0, errsrc=0, AER=0, xe=0`).

---

## 8-Step B-Line Cookbook Roofline Scorecard (`8/8 PASS`)

| # | Cookbook Step | Status | Verified Result |
|---|---|---|---|
| **1** | **Exact Parity (`BF16 cos >= 0.9994`, greedy exact)** | **PASS** | Wave 1 BF16 `int8` KV `L41 cos = 0.999441`; Wave 1E `Q8_G32 + WIRE_I8` Top-1/2/3 EXACT `[802, 65431, 57534]`; exact greedy parity across `1×/2×/3×/4×` + Wave 2 IQ `KL = 0.02085 / 0.06291 / 0.11192` |
| **2** | **Runtime `INT8` Dense (`Q8_G32` VNNI-2 XMX + `LM_STREAM=0`)** | **PASS** | **`-4.20 GiB/card`** VRAM (`24.8 → 20.60 GiB/card` on `4× B70`, unlocking `3× B70` `100%` pure VRAM on `INT4-Main`); `lm_head 1.72×` (`1.53 → 0.89 ms`), `attn -22.4%`, `moe_ar+post -40%` |
| **3** | **2-Hop `WIRE_I8` P2P AllReduce** | **PASS** | `136 B / 128 elems` L0 P2P across `TP2/TP3/TP4`; `attn_ar 4.15 → 3.68 ms` |
| **4** | **Persistent `L0-42L-single` SYCL Command Graphs** | **PASS** | Zero host roundtrips across all 42 layers (`47.28 → 29.79–32.91 ms` on `4× B70`; `26.43 ms` median on `3× B70` `IQ3_S`) |
| **5** | **Xe2 XMX ESIMD MoE (`INT4-g128` + Wave 2 `IQ3_S/IQ2_S/IQ2_XXS`)** | **PASS** | Zero-memset direct-BF16 dynamic kernels (`22` ESIMD kernels max `124 B`, `0` spills, `0 > 512 B`); `0.038–0.054 ms/L` (`1.5–2.2 ms` across 41 layers) |
| **6** | **64-Thread AVX2+FMA Host MoE + `Hy41HotRanker`** | **PASS** | `142.3 GB/s` EPYC cold MoE (`0.308 ms/L`) + 5-domain `hy41.xrc` (`92.4%` VRAM hit on `2× B70`, `64.4%` on `1× B70`) |
| **7** | **`DFly2.1` Speculative Drafter (`exact_match=True`)** | **PASS** | **`44.1 / 44.4 tok/s`** (`3× B70 IQ3_S`), **`40.6 / 42.6 tok/s`** (`2× B70 IQ2_S`), **`38.3 tok/s`** (`3× B70 INT4`), **`37.0 tok/s`** (`4× B70 INT4`) |
| **8** | **`1M` Context (`1,048,576`) `int4` KV + NIAH + `FAULT_DELTA = 0`** | **PASS** | **`24.41 GiB/card`** (`4× B70`), **`27.80 GiB/card`** (`3× B70 IQ3_S`), `40.8K` & `81.5K` NIAH exact, `FAULT_DELTA = 0` across every run |

---

## Install & Run

### 1. Guided Install via `bline-ctl.sh`

```bash
# Dry-run plan (auto-picks pure-VRAM Wave 1/Wave 2 pack or 1x B70 Hybrid)
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --dry-run

# Execute download
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --yes

# Explicit lossless INT4-Main override on 1x/2x/3x cards
scripts/bline-ctl.sh models install hy41-flash --tier INT4-Main --with engram,drafter,vision --dry-run
```

### 2. Server Launch Examples

```bash
# 4x Arc Pro B70 (128 GB) — official lossless INT4-Main, 100% pure VRAM, 1M KV ready
ZE_AFFINITY_MASK=0,1,2,3 build/bline-server   --model ~/models/hy41-flash/INT4-Main   --engram-tables ~/models/hy41-flash/Engram-FP8   --drafter-model ~/models/hy41-flash/DFly2.1   --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8   --tp 4 --kv int4 --context 262144 --graphs 1

# 3x Arc Pro B70 (96 GB) — pure-VRAM IQ3_S+INT4 Flagship (44.1 tok/s DFly2.1, 1M KV ready!)
ZE_AFFINITY_MASK=0,1,2 build/bline-server   --model ~/models/hy41-flash/3xB70-96GB-IQ3S-Flagship   --engram-tables ~/models/hy41-flash/Engram-FP8   --drafter-model ~/models/hy41-flash/DFly2.1   --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8   --tp 3 --kv int4 --context 131072 --graphs 1

# 2x Arc Pro B70 (64 GB) — pure-VRAM IQ2_S+IQ3_S Mix (32.3 plain / 40.6 tok/s DFly2.1!)
ZE_AFFINITY_MASK=0,1 build/bline-server   --model ~/models/hy41-flash/2xB70-64GB-IQ2S-Mix   --engram-tables ~/models/hy41-flash/Engram-FP8   --tp 2 --kv int4 --context 65536 --graphs 1

# 2x Arc Pro B60 (48 GB) — pure-VRAM IQ2_XXS+IQ2_S Mix (32.4 tok/s plain in 22.74 GiB/card!)
ZE_AFFINITY_MASK=0,1 build/bline-server   --model ~/models/hy41-flash/2xB60-48GB-IQ2XXS-Mix   --engram-tables ~/models/hy41-flash/Engram-FP8   --tp 2 --kv int4 --context 32768 --graphs 1

# 1x Arc Pro B70 (32 GB) — lossless INT4-Main + AVX2 Hot/Cold MoE offload (19.4 tok/s DFly2.1)
XEN_HY41_ENGRAM_BACKEND=pread build/bline-server   --model ~/models/hy41-flash/INT4-Main   --engram-tables ~/models/hy41-flash/Engram-FP8   --drafter-model ~/models/hy41-flash/DFly2.1   --tp 1 --kv int4 --context 65536 --graphs 1
```

---

## Engram Storage Backends (`0.000 GiB` VRAM)

- **Host RAM `mmap` (default, `< 5 µs/tok`):** Recommended when host RAM has `>= 64 GiB` headroom above the base RAM floor.
- **Direct NVMe `pread` (`XEN_HY41_ENGRAM_BACKEND=pread`, `< 0.15 ms/tok`):** Zero host-RAM footprint for the `61.47 GiB` Engram tables (`16 GiB` host RAM is sufficient for all `2×/3×/4×` pure-VRAM packs!).

---

## License & Attribution

- **Model Weights:** Derived from `tencent/Hy4.1-flash-INT4` and distributed under the **Tencent Hy License, Version 1.0** (derived from Apache-2.0 with Section 10 MaaS commercial terms).
- **Inference Engine:** B-Line (Apache-2.0; see repository `LICENSE` and `NOTICE`).
