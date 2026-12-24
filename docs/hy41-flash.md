# Tencent Hy4.1-flash on Intel Arc (`B-Line v1.5.4`)

Native B-Line SYCL/ESIMD architecture guide for **[tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4)** packaged in the unified Hugging Face hub **[nxtlvltech/Tencent-Hy4.1-Flash-B-Line](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line)**.

One single official lossless `INT4-Main/` pack (`80.53 GiB`, `0.0000` requantization loss) runs across **`1×`, `2×`, `3×`, and `4×` Intel Arc Pro B70 (32 GB) and Intel Arc Pro B60 (24 GB)** GPUs — `100%` pure VRAM on `3×/4×` Arc Pro B70 and pinned Host-RAM hot/cold MoE expert offload on `1×/2×` GPUs.

---

## Architecture Summary

- **Backbone (`HYV4FlashForConditionalGeneration`):** `42` layers (`1` dense + `41` MoE with `512` routed experts, `16` active + `1` shared expert), `hidden_size = 3072`, `vocab_size = 120,832`, `1M` max context (`1,048,576`).
- **Hybrid Attention:** `12` DeepSeek Sparse Attention (`DSA`, `32Q/32KV` absorbed MLA `kv_lora_rank = 512`, `q_lora_rank = 1024`, `index_topk = 2048`) + `30` Sliding-Window Attention (`SWA`, `64Q`, window `512`) + `4`-stream IHC hyper-connections (`hc_mult = 4`).
- **Native 4-Layer Engram (`HY41ENG1` `FP8-E4M3`):** Native n-gram memory tables at layers `L1, L11, L21, L31` (1-based `2, 12, 22, 32`). Stored in `Engram-FP8/` (`61.47 GiB`, `verify_metric = 0.0` bit-exact to upstream `118.02 GiB` BF16) and served strictly outside GPU VRAM (`0.000 GiB` VRAM).
- **Speculative Decoding (`DFly2.1/`):** 5-layer KV/Index-shared drafter (`1.19 GiB`) reading target layers `[25, 29, 33, 37, 41]` compressed latents + sparse indices, with 7-slot `INT4-g128` logit correction and confidence head (`1.16 GiB` GPU VRAM or `0.000 GiB` CPU mode).
- **Multimodal Vision (`Vision-SigLIP2-Q8/`):** 27-layer `SigLIP2` native vision tower (`0.62 GiB`, `Q8-g128`, `min_sqnr_db = 39.018`, `min_cos = 0.999943`, up to `2048×2048` resolution; GPU or `0.000 GiB` CPU mode).

---

## Wave 1 Unified Hugging Face Folders (`SHA256SUMS` Verified)

| Folder | Size | Role | GPU VRAM | Status |
|---|---:|---|---:|---|
| `INT4-Main/` | `80.53 GiB` | Official lossless `INT4-g128` experts + `FP8/BF16` trunk (`42` shards, `51/51` SHA256) | `~23.0 GiB/card` (`TP4`) or auto Hot/Cold RAM (`TP1–3`) | **Required** |
| `Engram-FP8/` | `61.47 GiB` | Native 4-layer `HY41ENG1` `FP8-E4M3` tables (`0.000000` bit-exact, `9/9` SHA256) | **`0.000 GiB`** (Host RAM `mmap` or NVMe `pread`) | **Required for full quality** |
| `DFly2.1/` | `1.19 GiB` | 5-layer KV/Index-shared speculative drafter (`2/2` SHA256) | `1.16 GiB` (or `0.000 GiB` CPU) | Optional |
| `Vision-SigLIP2-Q8/` | `0.62 GiB` | 27-layer `SigLIP2` vision tower up to `2048×2048` (`2/2` SHA256) | `~0.62 GiB` (or `0.000 GiB` CPU) | Optional |

---

## Hardware Matrix (`1×, 2×, 3×, 4×` Intel Arc Pro B70 / B60)

| Hardware | Topology | Expert Residency | RAM Floor (`pread` / `mmap`) | Plain Decode (`T=1.0`) | `DFly2.1` Decode (`T=1.0 / Greedy`) | `4K / 32K` Prefill |
|---|---|---|---:|---:|---:|---:|
| **4× Intel Arc Pro B70 (128 GB)** | `TP4 + EP4` (`128` experts/card) | `100%` pure VRAM (`~23.0 GiB/card`) | `16 GiB` / `80 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **3× Intel Arc Pro B70 (96 GB)** | `TP3 + EP3` (`{171,171,170}` experts) | Pure VRAM or auto Hot/Cold RAM | `32 GiB` / `96 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **2× Intel Arc Pro B70 (64 GB)** | `TP2 + EP2` (`256` experts/card) | Pinned Host-RAM Hot/Cold MoE offload | `64 GiB` / `128 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **2× Intel Arc Pro B60 (48 GB)** | `TP2 + EP2` (`256` experts/card) | Pinned Host-RAM Hot/Cold MoE offload | `64 GiB` / `128 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **1× Intel Arc Pro B70 (32 GB)** | `TP1` (`512` experts) | Pinned Host-RAM Hot/Cold MoE offload | `96 GiB` / `160 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |

---

## Install & Run

### 1. Guided Install via `bline-ctl.sh`

```bash
# Dry-run plan (auto-selects TP1/TP2/TP3/TP4 for your Intel Arc cards)
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --dry-run

# Execute download
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --yes
```

### 2. Server Launch Examples

```bash
# 4x Arc Pro B70 (128 GB) — full stack, 100% pure VRAM
ZE_AFFINITY_MASK=0,1,2,3 build/bline-server \
  --model ~/models/hy41-flash/INT4-Main \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --drafter-model ~/models/hy41-flash/DFly2.1 \
  --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8 \
  --tp 4 --kv int4 --context 262144 --graphs 1

# 3x Arc Pro B70 (96 GB) — native uneven EP3 {171,171,170}
ZE_AFFINITY_MASK=0,1,2 build/bline-server \
  --model ~/models/hy41-flash/INT4-Main \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --tp 3 --kv int4 --context 131072 --graphs 1

# 2x Arc Pro B70 / B60 — pinned Host-RAM Hot/Cold MoE offload
ZE_AFFINITY_MASK=0,1 build/bline-server \
  --model ~/models/hy41-flash/INT4-Main \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --tp 2 --kv int4 --context 131072 --graphs 1

# 1x Arc Pro B70 — low-RAM host using NVMe pread for Engram-FP8
XEN_HY41_ENGRAM_BACKEND=pread build/bline-server \
  --model ~/models/hy41-flash/INT4-Main \
  --engram-tables ~/models/hy41-flash/Engram-FP8 \
  --tp 1 --kv int4 --context 65536 --graphs 1
```

### Engram Storage Backends (`HY41ENG1`)

| Mode | Environment Variable | Latency | RAM Usage | Best For |
|---|---|---:|---:|---|
| **RAM `mmap` (default)** | `XEN_HY41_ENGRAM_BACKEND=mmap` | `< 5 µs/tok` | `~62 GiB` page cache | Hosts with `>= 96–160 GiB` RAM |
| **Direct NVMe `pread`** | `XEN_HY41_ENGRAM_BACKEND=pread` | `< 0.15 ms/tok` | `< 1 GiB` | Lower-RAM hosts with fast NVMe SSD |

Note: `--engram-tables <dir>` (or `--ple-dir <dir>` or `XEN_HY41_ENGRAM_DIR`) points to Hy4.1's own `Engram-FP8/` directory and does **not** interfere with the shared DeepSeek Engram table directory used by optional cross-model Engram grafts.

---

## License

- **Weights:** `tencent/Hy4.1-flash-INT4` — **Tencent Hy License, Version 1.0** (derived from Apache-2.0 with Section 10 MaaS commercial terms).
- **Engine:** **B-Line** (Apache-2.0; built on Niluthon's Xenithium — see repository `LICENSE` and `NOTICE`).
