# Tencent Hy4.1-flash on Intel Arc (`B-Line v1.5.4`)

Native B-Line SYCL/ESIMD architecture guide for **[tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4)** packaged in the combined **Wave 1 + Wave 2** unified Hugging Face hub **[nxtlvltech/Tencent-Hy4.1-Flash-B-Line](https://huggingface.co/nxtlvltech/Tencent-Hy4.1-Flash-B-Line)**.

`bline models install hy41-flash --tier auto` automatically picks the highest-quality **100% pure-VRAM** pack for your Intel Arc Pro cards (`4× B70`, `3× B70` / `4× B60`, `2× B70`, `2× B60`), or the official lossless `INT4-Main/` pack with pinned Host-RAM AVX2 hot/cold MoE offload on `1× B70` (or explicitly on any `1×–4×` setup via `--tier INT4-Main`).

---

## Architecture Summary

- **Backbone (`HYV4FlashForConditionalGeneration`):** `42` layers (`1` dense + `41` MoE with `512` routed experts, `16` active + `1` shared expert), `hidden_size = 3072`, `vocab_size = 120,832`, `1M` max context (`1,048,576`).
- **Hybrid Attention:** `12` DeepSeek Sparse Attention (`DSA`, `32Q/32KV` absorbed MLA `kv_lora_rank = 512`, `q_lora_rank = 1024`, `index_topk = 2048`) + `30` Sliding-Window Attention (`SWA`, `64Q`, window `512`) + `4`-stream IHC hyper-connections (`hc_mult = 4`).
- **Native 4-Layer Engram (`HY41ENG1` `FP8-E4M3`):** Native n-gram memory tables at layers `L1, L11, L21, L31` (1-based `2, 12, 22, 32`). Stored in `Engram-FP8/` (`61.47 GiB`, `verify_metric = 0.0` bit-exact to upstream `118.02 GiB` BF16) and served strictly outside GPU VRAM (`0.000 GiB` VRAM).
- **Battlemage Xe2 XMX ESIMD MoE Kernels (`INT4-g128` + Mixed `IQ3_S / IQ2_S / IQ2_XXS`):** `dpas<8, 1/4/8>` BF16-XOR + K-split SLM kernels (`22` ESIMD kernels, max `124 B` payload, `0` register spills) running all 41 MoE layers in `1.5–2.2 ms` (`0.038–0.054 ms/layer` on `1× Arc Pro B70`) for `k=1..8` `DFly2.1` speculative verify tokens, plus a 64-thread AVX2+FMA EPYC host MoE pool (`142.3 GB/s` / `0.308 ms/layer`) for `1× B70` cold experts.
- **Speculative Decoding (`DFly2.1/`):** 5-layer KV/Index-shared drafter (`1.19 GiB`) reading target layers `[25, 29, 33, 37, 41]` compressed latents + sparse indices, with 7-slot `INT4-g128` logit correction and confidence head (`1.16 GiB` GPU VRAM or `0.000 GiB` CPU mode).
- **Multimodal Vision (`Vision-SigLIP2-Q8/`):** 27-layer `SigLIP2` native vision tower (`0.62 GiB`, `Q8-g128`, `min_sqnr_db = 39.018`, `min_cos = 0.999943`, up to `2048×2048` resolution; GPU or `0.000 GiB` CPU mode).

---

## Combined Wave 1 + Wave 2 Unified Hugging Face Folders

| Folder | Size | Recipe / Role | Target Hardware | KL vs INT4-Main | Status |
|---|---:|---|---|---:|---|
| `INT4-Main/` | `80.53 GiB` | Official lossless `INT4-g128` experts + `FP8/BF16` trunk (`51/51` SHA256) | `4× B70 (128 GB)` pure VRAM (`~23.0 GiB/card`), or `1× B70 (32 GB)` Hybrid | `0.0000` (exact) | **Pick 1 main pack** |
| `3xB70-96GB-IQ3S-Flagship/` | `71.14 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ3_S`, `dn`: `26× INT4 + 15× IQ3_S`) | `3× B70 (96 GB)` or `4× B60 (96 GB)` pure VRAM | `[TBD-KL-W2]` | **Pick 1 main pack** |
| `2xB70-64GB-IQ2S-Mix/` | `57.56 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ2_S`, `dn`: `33× IQ3_S + 8× IQ2_S`) | `2× B70 (64 GB)` pure VRAM | `[TBD-KL-W2]` | **Pick 1 main pack** |
| `2xB60-48GB-IQ2XXS-Mix/` | `45.97 GiB` | 5-domain `imatrix` pure-VRAM (`gu`: `41× IQ2_XXS`, `dn`: `16× IQ2_S + 25× IQ2_XXS`) | `2× B60 (48 GB)` pure VRAM | `[TBD-KL-W2]` | **Pick 1 main pack** |
| `Engram-FP8/` | `61.47 GiB` | Native 4-layer `HY41ENG1` `FP8-E4M3` tables (`0.000000` bit-exact, `9/9` SHA256) | **`0.000 GiB` VRAM** (Host RAM `mmap` or NVMe `pread`) | `0.0000` (exact) | **Required for full quality** |
| `DFly2.1/` | `1.19 GiB` | 5-layer KV/Index-shared speculative drafter (`2/2` SHA256) | `1.16 GiB` VRAM (or `0.000 GiB` CPU) | lossless | Optional |
| `Vision-SigLIP2-Q8/` | `0.62 GiB` | 27-layer `SigLIP2` vision tower up to `2048×2048` (`2/2` SHA256) | `~0.62 GiB` VRAM (or `0.000 GiB` CPU) | `cos 0.999943` | Optional |

---

## Hardware Matrix (`1×, 2×, 3×, 4×` Intel Arc Pro B70 / B60)

| Hardware | Auto-Selected Tier | Topology & Residency | RAM Floor (`pread` / `mmap`) | Plain Decode (`T=1.0`) | `DFly2.1` Decode (`T=1.0 / Greedy`) | `4K / 32K` Prefill |
|---|---|---|---:|---:|---:|---:|
| **4× Intel Arc Pro B70 (128 GB)** | `INT4-Main/` | `TP4 + EP4`, `100%` pure VRAM (`~23.0 GiB/card`) | `16 GiB` / `80 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **3× Intel Arc Pro B70 (96 GB)** | `3xB70-96GB-IQ3S-Flagship/` | `TP3 + EP3` (`{171,171,170}`), `100%` pure VRAM (`~25 GiB/card`) | `16 GiB` / `80 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **4× Intel Arc Pro B60 (96 GB)** | `3xB70-96GB-IQ3S-Flagship/` | `TP4 + EP4`, `100%` pure VRAM (`~19 GiB/card`) | `16 GiB` / `80 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **2× Intel Arc Pro B70 (64 GB)** | `2xB70-64GB-IQ2S-Mix/` | `TP2 + EP2`, `100%` pure VRAM (`~29 GiB/card`) | `16 GiB` / `80 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **2× Intel Arc Pro B60 (48 GB)** | `2xB60-48GB-IQ2XXS-Mix/` | `TP2 + EP2`, `100%` pure VRAM (`~23 GiB/card`) | `16 GiB` / `80 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |
| **1× Intel Arc Pro B70 (32 GB)** | `INT4-Main/` | `TP1`, pinned Host-RAM AVX2 Hot/Cold MoE offload | `96 GiB` / `160 GiB` | `[TBD-SILICON]` | `[TBD-SILICON]` | `[TBD-SILICON]` |

---

## Install & Run

### 1. Guided Install via `bline-ctl.sh`

```bash
# Dry-run plan (auto-picks pure-VRAM Wave 1/Wave 2 pack or 1x B70 Hybrid)
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --dry-run

# Execute download
scripts/bline-ctl.sh models install hy41-flash --tier auto --with engram,drafter,vision --yes

# Explicit lossless INT4-Main override on 1x/2x/3x cards (Hybrid Host-RAM MoE offload)
scripts/bline-ctl.sh models install hy41-flash --tier INT4-Main --with engram,drafter,vision --dry-run
```

### 2. Server Launch Examples

```bash
# 4x Arc Pro B70 (128 GB) — official lossless INT4-Main, 100% pure VRAM
ZE_AFFINITY_MASK=0,1,2,3 build/bline-server   --model ~/models/hy41-flash/INT4-Main   --engram-tables ~/models/hy41-flash/Engram-FP8   --drafter-model ~/models/hy41-flash/DFly2.1   --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8   --tp 4 --kv int4 --context 262144 --graphs 1

# 3x Arc Pro B70 (96 GB) — pure-VRAM IQ3_S+INT4 Flagship (native uneven EP3 {171,171,170})
ZE_AFFINITY_MASK=0,1,2 build/bline-server   --model ~/models/hy41-flash/3xB70-96GB-IQ3S-Flagship   --engram-tables ~/models/hy41-flash/Engram-FP8   --drafter-model ~/models/hy41-flash/DFly2.1   --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8   --tp 3 --kv int4 --context 262144 --graphs 1

# 2x Arc Pro B70 (64 GB) — pure-VRAM IQ2_S+IQ3_S Mix
ZE_AFFINITY_MASK=0,1 build/bline-server   --model ~/models/hy41-flash/2xB70-64GB-IQ2S-Mix   --engram-tables ~/models/hy41-flash/Engram-FP8   --drafter-model ~/models/hy41-flash/DFly2.1   --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8   --tp 2 --kv int4 --context 131072 --graphs 1

# 2x Arc Pro B60 (48 GB) — pure-VRAM IQ2_XXS+IQ2_S Mix
ZE_AFFINITY_MASK=0,1 build/bline-server   --model ~/models/hy41-flash/2xB60-48GB-IQ2XXS-Mix   --engram-tables ~/models/hy41-flash/Engram-FP8   --drafter-model ~/models/hy41-flash/DFly2.1   --vision-model ~/models/hy41-flash/Vision-SigLIP2-Q8   --tp 2 --kv int4 --context 65536 --graphs 1

# 1x Arc Pro B70 (32 GB) — lossless INT4-Main + AVX2 Hot/Cold MoE offload
XEN_HY41_ENGRAM_BACKEND=pread build/bline-server   --model ~/models/hy41-flash/INT4-Main   --engram-tables ~/models/hy41-flash/Engram-FP8   --tp 1 --kv int4 --context 65536 --graphs 1
```

---

## Engram Storage Backends (`0.000 GiB` VRAM)

- **Host RAM `mmap` (default, `< 5 µs/tok`):** Recommended when host RAM has `>= 64 GiB` headroom above the base RAM floor.
- **Direct NVMe `pread` (`XEN_HY41_ENGRAM_BACKEND=pread`, `< 0.15 ms/tok`):** Zero host-RAM footprint for the `61.47 GiB` Engram tables (`16 GiB` host RAM is sufficient for all `2×/3×/4×` pure-VRAM packs!).

---

## License & Attribution

- **Model Weights:** Derived from `tencent/Hy4.1-flash-INT4` and distributed under the **Tencent Hy License, Version 1.0** (derived from Apache-2.0 with Section 10 MaaS commercial terms).
- **Inference Engine:** B-Line (Apache-2.0; see repository `LICENSE` and `NOTICE`).
