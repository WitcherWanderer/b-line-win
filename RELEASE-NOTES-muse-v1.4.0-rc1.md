# B-Line `v1.4.0-rc1` — Muse-Glimmer-1.5-30B on 1×, 2×, and 4× Intel Arc Pro B70

B-Line is our modified fork of Niluthon's Xenithium. This pre-release upgrades `v1.4.0-preview` (`28 tok/s` plain decode on 1× B70) into a full multi-card, multi-user, multimodal Muse-Glimmer-1.5-30B stack across **1×, 2×, and 4× Intel Arc Pro B70** GPUs — all verified with **0 GPU faults** and **full 202,048 vocabulary**.

**Hugging Face Collection (packs, Vision encoder & Muse DBlaze drafter):**
https://huggingface.co/collections/nxtlvltech/muse-glimmer-15-30b-for-intel-arc-pro-b70-b-line-6b280d38faec90e5a11d77ab

---

## What's New Since `v1.4.0-preview`

- **1×, 2× (`--tp 2`), and 4× (`--tp 4`) Intel Arc Pro B70 Tensor Parallelism:**
  - True weight-split TP2 (`XEN_MUSE_TP2_ROW=0`) and 4-card native peer-quad TP4 (`--tp 4`) with pair-replicated KV (`{0,1}` / `{2,3}`), unequal 256-aligned MLP sharding `{5120, 5120, 4864, 4864}`, and fused ESIMD **INT8-g32 PCIe mailbox + post-norm + residual + next RMSNorm + QAT prequant** (`XEN_MUSE_WIRE_I8=1`, `-47%` TP2 / `-65%` TP4 PCIe traffic).
- **~97% Bandwidth Dense Kernels + Shared QAT `lm_head` + `HeadCands T=64`:**
  - Official Meta INT4 QAT g256 oneDNN path (`XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1`), fused `qkvg` + `gate_apply` + `swiglu` QAT prequant, SYCL step graphs (`XEN_MUSE_GRAPHS=1`), and fixed `HeadCands` `top_k=64` GPU candidate sampling (eliminating silent PCIe logit readback at `temp=1.0`).
- **DFlash-2 Speculative Decoding + Wide Draft Trees (`--drafter-tree-wide 15..31`):**
  - Coupled Gumbel-max `draft_sampling()`, shared QAT `head4` (`--draft-vocab 0`), TP2/TP4 drafter wire propagation, and 24/32-row wide draft trees (`--drafter-tree-wide 23`, `XEN_DFLASH_TREE_TEMP=1.4`).
  - Works with both Meta's official assistant and our custom **Muse DBlaze** (`nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P7`, trained purely in 12× Intel B70 VRAM on zero-contamination public datasets).
- **Rotated 4-Bit KV Cache (`--kv int4`) & Multi-Slot Concurrency (`--slots 1..8`):**
  - Walsh-Hadamard rotated G64 asymmetric INT4 KV (`526 MB` per 128K user, `3.69 GiB` per 1M user — `-45.5%` VRAM vs `int8`'s `965 MB`), verified **4/4** long-context needle-in-a-haystack (50K–95K) and **20/20** GSM8K parity.
  - Multi-segment split-K ESIMD attention + per-slot KV page tables unlock **8 simultaneous users** (including **8× 1M-context = 8.39M live KV capacity** in `48.4 GiB` on 2× B70 or `20.4 GiB/card` on 4× B70).
- **Muse Vision (`--vision 1` GPU & `--vision-cpu 1` Zero-VRAM Offload across 1×/2×/4× B70):**
  - Compact `1.91 GiB` g128 INT8 50-layer ViT-G/14 pack (`nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-Vision-Q8`).
  - **GPU mode (`--vision 1`):** `63–85 ms` warm encode, `+1.99 GiB` on Card 0 only (`+0.000 GiB` on Cards 1..3), `0.9869` cosine vs FP32.
  - **CPU offload (`--vision-cpu 1`):** `+0.000 GiB` GPU VRAM on all cards, `0.9972` cosine vs FP32.
  - **22 / 22 (100%)** visual Q&A accuracy across TP1/TP2/TP4 + **0.0%** text decode regression.
- **Lossless Context Copy Lookup (`--copy-lookup 1`, opt-in default `0`):**
  - `< 0.005 ms` CPU 4-gram lookup + `0.00 GiB` VRAM (aliases prefill buffer) verifying up to 96 copied tokens per pass — **2.25×–2.91×** faster on code editing (`1,165` `temp=1.0` / `1,781 tok/s` greedy) with zero math/chat slowdown.

---

## Verified Benchmarks (20 Held-Out GSM8K Prompts, Full 202,048 Vocab, `0` GPU Faults)

*Maximum-speed speculative rows below run Meta's official `Muse-Glimmer-1.5-30B-INT4` QAT weights repacked for B-Line Intel XMX (`XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1 XEN_MUSE_WIRE_I8=1 --draft-vocab 0`) with `W4-g32` base pack and **Muse DBlaze** (`DBlaze-P7` / `P6`).*

| Setup | Sampling | 1× B70 Med | 2× B70 Med | 4× B70 Med | Notes |
|---|---|---:|---:|---:|---|
| HTTP Server (`tw15`, `K=15`, 600 tok) | `temp=1.0, p=0.95, k=64` | **164.7 tok/s** | **243.6 tok/s** | **317.9 tok/s** | `413.6` peak on 4× B70 |
| HTTP Server (`tw23`, 24-row tree, 600 tok) | `temp=1.0, p=0.95, k=64` | **170.3 tok/s** | **249.1 tok/s** | 302.4 tok/s | Wide tree sweet spot on 1×/2× B70 |
| HTTP Server Greedy (600 tok) | `temp=0.0` | **193.9–200.2** | **294.8–298.9** | **399.4 tok/s** | Full OpenAI SSE streaming |
| Direct CLI Greedy (256 tok) | `temp=0.0` | — | **385.3** (`524` pk) | **471.9** (`683` pk) | `19.33 ms/step` on 4× B70 |
| Multi-User (`--slots 8`, `temp=1.0`) | `temp=1.0` | — | **507.8** (8K) / **323.1** (128K) | **277.4** agg | `8× 1M` fits in `48.4 GiB` (2×) / `20.4 GiB/card` (4×) |
| Code Editing (`--copy-lookup 1`) | `temp=1.0` / `0.0` | — | **1,165 / 1,781 tok/s** | `33.2 tok/step` | `0.00 GiB` VRAM, lossless |

---

## Quick Start

```bash
# Build (oneAPI / icpx)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target xenithium-server xenithium-muse-engine

# Serve on 2× Intel Arc Pro B70 (INT8 mailbox, 4-bit KV, 8 slots, Muse DBlaze, optional Vision & Copy Lookup)
XEN_MUSE_QAT_DIR=/path/to/muse-text-qat/qat \
XEN_MUSE_QAT_ONEDNN=1 XEN_MUSE_QAT_FULL=1 XEN_MUSE_QAT_HEAD=1 \
XEN_MUSE_TP2_ROW=0 XEN_MUSE_WIRE_I8=1 XEN_MUSE_LOC_SPLIT=1 XEN_MUSE_GRAPHS=1 \
./build/xenithium-server \
  --model /path/to/Muse-Glimmer-1.5-30B-B-Line-W4-g32 \
  --served-model-name muse --tp 2 --slots 8 --context 131072 --kv int4 \
  --drafter-model /path/to/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P7 \
  --drafter-wide 15 --drafter-cut 0 --drafter-tree 7 --drafter-tree-wide 15 \
  --draft-vocab 0 --drafter-int4 1 --copy-lookup 1 \
  --vision 1 --vision-model /path/to/Muse-Glimmer-1.5-30B-B-Line-Vision-Q8
```

*(Swap `--tp 1`, `--tp 2`, or `--tp 4`; use `--vision-cpu 1` instead of `--vision 1` for `+0.000 GiB` GPU VRAM offload. Always pass `--draft-vocab 0` when using `XEN_MUSE_QAT_HEAD=1`.)*

## Credits & Licences

- **Muse-Glimmer-1.5-30B & assistant:** Meta Superintelligence Labs (Apache-2.0).
- **B-Line:** Modified fork of Niluthon's Xenithium (Apache-2.0; see `NOTICE` and `CHANGES.md`).
- Thanks to `@deriknel` and `@AntonioFD-docs` for community testing, feedback, and Muse PRs!
