# NemoChonk-Nano-95B-A7B on Intel Arc Pro B70 (`v1.4.2-rc2`)

Full SOTA GPU serving for Mistral 5 Nano (**`NemoChonk-Nano-95B-A7B-Preview`**) on **1×, 2×, and 4× Intel Arc Pro B70 (32 GiB)** GPUs in B-Line (`v1.4.2-rc2` pre-release) — built on the community GPU port by **`@TanWeiXuan`** (`#51`) and **`@deriknel`** (`#53`, `#54`, `#55`, `#56`, `#72`).

## What's New in `v1.4.2-rc2`

- **4-Card `WireQuad` INT8-g32 + 72-Barrier Fusion (`XEN_NEMO_WIRE_I8=1`):** Cuts `TP4` allreduce wire traffic and boosts `TP4` prefill by `+17–30%` (exact BF16 fallback with `XEN_NEMO_WIRE_I8=0`).
- **Single-Card `1× B70` (`--tp 1`) + GPU `IQ2_XXS`/`IQ2_S` Loader:** Runs the full 95B model on a single 32 GiB B70 with `--kv int4`, prefix cache, RAM spill, copy lookup, and zero-VRAM CPU Vision (`--vision-cpu 1`).
- **Native `MXFP4 + Q8_0` Safetensors Pack (`51.3 GiB` incl. MTP, `KL = 0.00467` vs BF16):** Bit-exact copy of all `28/28` Mistral OCP `MXFP4` expert layers (`57,344` tensors) + `Q8_0` dense trunk + exact `BF16` DSA sparse indexers & routers + `F32` norms (`-42.4%` active decode bytes/tok). Also remains compatible with legacy GGUF/`.i4` packs.
- **Peer-Mailbox `TP2/EP2` & `TP4/EP4` + SYCL Step Graphs (`--graphs 1` with `--slots 1..8`):** 12-thread parallel loader (**`15–20 s`** cold start), automatic per-slot SYCL step/verify graphs whenever 1 slot is active, and seamless eager batched decode when 2+ slots run concurrently.
- **Native 3-Step MoE MTP (`--drafter 1 --mtp-depth 3 --lookup 0 --graphs 1`):** EP-sharded `mtp/` sidecar (`+0.95 GiB/card` TP2, `+0.24 GiB/card` TP4) with `O(1)` device GDP verify tape rollback and safe multi-slot transition (`--slots > 1` smoothly falls back to batched decode during concurrency and resumes drafting when alone). Passing `--drafter 0` cleanly disables MTP even when `mtp/` is present in the pack.
- **On-Device SYCL GPU Sampling (`XEN_NEMO_GPU_SAMPLE=1`) + `HeadCands`:** Eliminates host `262K`-vocab logit D2H + CPU softmax overhead at `temp=1.0, top_p=0.95` (`0.000 GiB` VRAM, 100% token-for-token exact parity vs CPU).
- **Full `1M` Context (`1,048,576`) via Rotated 4-Bit KV (`--kv int4`) + Native FP8 E4M3 Indexer:** Cuts `1M` KV+GDP footprint by `-68%` (`10.03 → 3.19 GiB` total), running `1M` live on both `2×` and `4×` B70 (`15.3 GiB` free/card on `4× B70`!).
- **Multi-Slot Concurrency (`--slots 1..8`) + PR `#65` KV Metrics:** Batched `Gdp::step_batch` + `Attention::step_batch` with `vllm:kv_cache_usage_perc` and `xenithium:kv_used_tokens` in `/metrics`.
- **Prefix Cache (`snap_fork`), Tier-2 RAM/NVMe Swap & Lossless Copy Lookup:** `--prefix-cache 1`, `--kv-spill-dir ram|/path` (CRC32-verified), and `--copy-lookup 1` (`0.000 GiB` VRAM, bit-exact).
- **30-Layer Pixtral Vision Tower (`1.684 GiB` `Q8-g128`):** Fast Card-0 GPU (`--vision 1`, `+1.71 GiB` on Card 0 only, `+0.000 GiB` on Card 1, `84 ms` warm encode) or zero-VRAM CPU offload (`--vision-cpu 1`, `+0.000 GiB` GPU VRAM), crediting `@deriknel` PR `#55`.

---

## 1. Download Verified Packs (Hugging Face)

- **Main Weight Pack (`51.3 GiB` incl. `mtp/`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8) (`KL = 0.00467` vs BF16, `SHA256SUMS` included)
- **30-Layer Vision Pack (`1.684 GiB` `Q8-g128`):** [`nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8`](https://huggingface.co/nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8) (`0.9974` GPU / `0.9997` CPU cosine, `SHA256SUMS` included)

```bash
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-MXFP4-Q8 --local-dir ~/models/nemo-mxfp4-q8
(cd ~/models/nemo-mxfp4-q8 && sha256sum -c SHA256SUMS && cd mtp && sha256sum -c SHA256SUMS)

# Optional Vision Tower (GPU or zero-VRAM CPU offload)
hf download nxtlvltech/NemoChonk-Nano-95B-A7B-B-Line-Vision-Q8 --local-dir ~/models/nemo-vision-q8
(cd ~/models/nemo-vision-q8 && sha256sum -c SHA256SUMS)
```

---

## 2. Build (Linux, NEO `26.44`, oneAPI `2026.2+`)

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DXENITHIUM_NEMOCHONK=ON -DXENITHIUM_BUILD_TESTS=ON
cmake --build build --target xenithium-server xenithium-nemochonk xenithium-test-nemochonk-host -j8
```

---

## 3. Launch Commands

### 2× Arc Pro B70 (`TP2`) with Native 3-Step MTP
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 2 --kv int8-v4 --context 16384 --slots 4 \
  --drafter 1 --mtp-depth 3 --lookup 0 --graphs 1 --warmup 1
```

### 4× Arc Pro B70 (`TP4`) with Native 3-Step MTP
```bash
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1,2,3"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 \
  --host 127.0.0.1 --port 8000 \
  --tp 4 --kv int8-v4 --context 16384 --slots 4 \
  --drafter 1 --mtp-depth 3 --lookup 0 --graphs 1 --warmup 1
```
*(Raise `--context` up to `65536` in `int8-v4` or `1048576` in `--kv int4`. Pass `--drafter 0` to run plain decode without MTP even when `mtp/` is present in the pack.)*

### Full `1M` Context (`--kv int4`), Multi-Slot (`--slots 8`), RAM Swap & Copy Lookup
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
# GPU Card-0 Vision (+1.71 GiB VRAM on Card 0 only, ~84 ms warm encode)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int8-v4 --drafter 0 --graphs 1 \
  --vision 1 --vision-model ~/models/nemo-vision-q8

# Zero-VRAM CPU Vision (+0.000 GiB GPU VRAM across all cards)
export ONEAPI_DEVICE_SELECTOR="level_zero:0,1;opencl:cpu"
build/xenithium-server \
  --model ~/models/nemo-mxfp4-q8 --tp 2 --kv int8-v4 --drafter 0 --graphs 1 \
  --vision-cpu 1 --vision-model ~/models/nemo-vision-q8
```

---

## Roadmap & Credits

- **Next (`v1.4.2` Stable):** Custom zero-contamination **NemoChonk DBlaze** speculative drafter (`safetensors` + `llama.cpp` GGUF).
- **Credits & Licensing:** Built on the community NemoChonk GPU work by **`@TanWeiXuan`** (`#51`) and **`@deriknel`** (`#53–#56`, `#72`). Model weights follow the **Mistral 5 Ecosystem Open-Weight License** (`2026 - Mistral`). **B-Line** (Apache-2.0) is an extensively modified fork originally based on Niluthon's Xenithium (Apache-2.0, not endorsed).
