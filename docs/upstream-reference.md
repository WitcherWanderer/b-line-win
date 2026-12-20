- **[docs/qwen38.md](docs/qwen38.md):** hardware & VRAM/RAM breakdown, why one PCIe root complex matters (and host-staged mode across complexes), 1-card & 2-card RAM-expert modes, expected speeds, settings, manual setup, and our two-phase model-download plan (Intel AutoRound int4 now; B-Line's own int4 with generic calibration only later after quality checks).
- **[docs/install.md](docs/install.md):** `scripts/install.sh --model qwen38` flags, multi-copy router (`scripts/bline-router.py`), `scripts/bline-ctl.sh`, and `--uninstall`.
- **[docs/transport.md](docs/transport.md):** host-staged transport (`XEN_P2P_MODE=host|topo`) design and opt-in dual-RC switches.
- **[CHANGES.md](CHANGES.md):** full list of B-Line modifications over upstream `ab8e45b`.

---

## ⚡ Engine Highlights & Upstream Reference Benchmarks

B-Line's native C++20 / SYCL / ESIMD / XMX core supports 1-, 2-, and 4-GPU execution on Intel Arc Pro B70, B65, and B60 GPUs with zero Python runtime dependency.

- **⚡ Native GPU performance:** SYCL + ESIMD kernels compiled ahead of time for `bmg`, direct Level Zero queues, and low-overhead multi-GPU tensor parallelism.
- **🐍 Fully native runtime:** C++20 inference, tokenizer, Jinja template interpreter, reasoning and tool-call parsers, and GPU samplers — no Python runtime dependency.
- **🚀 Fast decoding and scaling:** DFlash 2, DSpine b16, MTP, dynamic prefix caching, step graphs, and 1-, 2-, or 4-GPU execution.
- **🔌 OpenAI-compatible API:** Chat, completions, and responses endpoints with streaming, tool calling, image input, and optional FFmpeg video decoding.

---

## 📊 Performance Benchmarks

> **Benchmark Environment:** Runs conducted using `xenithium-bench` against a live server on a dedicated host equipped with **4x Intel® Arc™ Pro B70**, power-capped to **220 W per card**.<br>

Decode and throughput rates are in tokens/s; prefill and long-context values are shown in the order listed in their column headers. TTFT is in seconds.

### 🖥️ Results by GPU Configuration

<details>
<summary><b>🟢 4-Card Configuration (4x Intel Arc Pro B70 — Maximum Throughput)</b></summary>
<br>

> Highest throughput configuration, leveraging 4-way tensor parallelism (`TP=4`) with Level Zero direct peer exchange.

| Model | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.8 Flash-Next** | `DFlash 2` | 16 | **353** | 319 / 592 / 693 / **757** | 7,736 / 7,922 / 7,744 | 217 / 186 | **1.0** | 100% |

</details>

<details>
<summary><b>🔵 2-Card Configuration (2x Intel Arc Pro B70 — Dual-GPU Balanced Setup)</b></summary>
<br>

> Balanced multi-GPU configuration (`TP=2`), offering superior decode and prefill efficiency for 27B and MoE architectures.

| Model | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recursive Flint INT4** | `DFlash 2` | 8 | **502** | 466 / 704 / **829** | 13,010 / 11,184 / 6,551 | 361 / 272 | **0.4** | 100% |
| **Qwen3.8-27B AutoRound** | `DSpine b16` | 16 | **273** | 224 / 448 / 652 / **783** | 4,557 / 4,119 / 2,793 | 173 / 135 | **1.7** | 97% |
| **Qwen3.8-27B Swift-1.5** | `DSpine b16` | 16 | **272** | 227 / 461 / 687 / **769** | 4,542 / 4,081 / 2,775 | 174 / 151 | **1.7** | 97% |
| **Qwen3.8 Flash-Next** | `DFlash 2` | 16 | **145** | 120 / 183 / 205 / **214** | 2,676 / 2,717 / 2,577 | 123 / 99 | **2.9** | 100% |

</details>

<details>
<summary><b>🟣 1-Card Configuration (1x Intel Arc Pro B70 — Single GPU Setup)</b></summary>
<br>

> Minimal hardware footprint (`TP=1`). Models run on a single discrete B70 GPU with INT8 KV-cache optimization.

| Model | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) | Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Recursive Flint INT4** | `DFlash 2` | 8 | **334** | 312 / 456 / **534** | 8,017 / 6,633 / 3,606 | 219 / 168 | **0.7** | 94% |
| **Qwen3.8-27B AutoRound** | `DSpine b16` | 8 | **155** | 132 / 266 / **389** | 2,470 / 2,151 / 1,394 | 97 / 71 | **3.1** | 97% |
| **Qwen3.8-27B Swift-1.5** | *None (Plain)* | 8 | **94** | 88 / 250 / **314** | 2,518 / 2,216 / 1,406 | 75 / 61 | **3.1** | 100% |

</details>

---

### 🤖 View by Model Architecture & Scaling

<details>
<summary><b>🔹 Qwen3.8 Flash-Next (MoE + Gated DeltaNet Hybrid)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4 Cards** | `DFlash 2` | 16 | **353** | 319 / 592 / 693 / **757** | 7,736 / 7,922 / 7,744 | 217 / 186 | 1.0 |
| **2 Cards** | `DFlash 2` | 16 | **145** | 120 / 183 / 205 / **214** | 2,676 / 2,717 / 2,577 | 123 / 99 | 2.9 |

</details>

<details>
<summary><b>🔹 Recursive Flint INT4 (MoE, 256 Experts Top-6)</b></summary>
<br>

| Configuration | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 Cards** | `DFlash 2` | 8 | **502** | 466 / 704 / **829** | 13,010 / 11,184 / 6,551 | 361 / 272 | **0.4** |
| **1 Card** | `DFlash 2` | 8 | **334** | 312 / 456 / **534** | 8,017 / 6,633 / 3,606 | 219 / 168 | **0.7** |

</details>

<details>
<summary><b>🔹 Qwen3.8-27B (Swift-1.5 & AutoRound Checkpoints)</b></summary>
<br>

| Checkpoint & Config | Drafter | Slots | Decode<br>tok/s | Concurrent<br>1 / 4 / 8 / 16 | Prefill tok/s<br>8K / 32K / 128K | Long-context tok/s<br>32K / 109K | TTFT<br>8K (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AutoRound (2 Cards)** | `DSpine b16` | 16 | **273** | 224 / 448 / 652 / **783** | 4,557 / 4,119 / 2,793 | 173 / 135 | 1.7 |
| **Swift-1.5 (2 Cards)** | `DSpine b16` | 16 | **272** | 227 / 461 / 687 / **769** | 4,542 / 4,081 / 2,775 | 174 / 151 | 1.7 |
| **AutoRound (1 Card)** | `DSpine b16` | 8 | **155** | 132 / 266 / **389** / — | 2,470 / 2,151 / 1,394 | 97 / 71 | 3.1 |
| **Swift-1.5 (1 Card)** | *None (Plain)* | 8 | **94** | 88 / 250 / **314** / — | 2,518 / 2,216 / 1,406 | 75 / 61 | 3.1 |

</details>

<details>
<summary><b>📖 Column Explanations & How to Run Your Own Benchmarks</b></summary>
<br>

| Metric / Column | Description |
| :--- | :--- |
| **Single-Stream Decode** | Headline generation rate in tokens/sec for a single active request across standard benchmark categories. |
| **Throughput (1/4/8/16)** | Aggregate token generation rate across concurrent requests (`-` means concurrency exceeds allocated slots). |
| **Prefill Rate** | Prompt ingestion speed (tokens/sec) at 8K, 32K, and 128K context depths with prefix caching bypassed. |
| **Decode @ Depth** | Sustained generation speed when processing context with 32K / 109K prompt tokens already loaded. |
| **TTFT (8K)** | Time to First Token for an 8,192-token prompt. |
| **Drafter** | Speculative decoding engine: `DFlash 2` (block drafter), `DSpine b16` (16-token speculative chunks), or `none`. |
| **Quality** | Greedy accuracy percentage across 34 standardized reasoning/factual probe questions. |

#### Reproduce or Benchmark Your Machine:
```bash
# Run standard test suite:
build/xenithium-bench run

# Benchmark with custom concurrency levels:
build/xenithium-bench run --set concurrency.levels=1,2,4,8
```
Detailed methodology is available in the [Benchmarking Guide](docs/bench-guide.md) and [Benchmark Reference](docs/bench.md).

</details>

---

## 🚀 Trained QSA: Fast Long-Context Decode

Dense attention scales quadratically with context length by reading the entire KV cache on every token. **Trained QSA (Query-Aware Sparse Attention)** dynamically scores the cache via a compact trained selector, reading only the top 512 four-token blocks above 8K context tokens.

| Metric | Dense Attention | Trained QSA | Gain / Advantage |
| :--- | :---: | :---: | :---: |
| **KV Cache Reads / Token** | Entire KV Cache | Top-512 blocks (> 8,192 tokens) | **Dramatic memory bandwidth reduction** |
| **4 Concurrent Users @ 200k Context** | 159.76 tok/s | **203.01 tok/s** | **+27.1% higher joint throughput** |
| **5 Concurrent Users @ 176k Context** | 164.98 tok/s | **192.03 tok/s** | **+16.4% higher joint throughput** |
| **Prerequisites** | None | Trained bank + `--kv int8-v4` | Low footprint plug-and-play |

> **Quick Setup:** Download the [Trained QSA Bank v3 on Hugging Face](https://huggingface.co/Wrapzii/xenithium-qsa-v3-qwen3.8-27b) for Qwen3.8-27B / Swift-1.5. Place `qsa-indexers.safetensors` into your models folder and start with:
> ```bash
> XEN_MODEL_ENV=swift15-27b-int4-baked-qsa scripts/start-server.sh
> ```
> Full benchmark details and parameter sets are documented in [docs/trained-k8v4-qsa.md](docs/trained-k8v4-qsa.md), [docs/qwen38-27b/recommended-settings.md](docs/qwen38-27b/recommended-settings.md), and [docs/qwen38-flash-next/recommended-settings.md](docs/qwen38-flash-next/recommended-settings.md).

---

## 📦 Supported Models

| Model Name | Architecture | GPU Cards | Checkpoint (`~/models/...`) | Drafter (`~/models/...`) |
| :--- | :---: | :---: | :--- | :--- |
| **Qwen3.8 Flash-Next** | `qwen38` | 4 / 2 / 1 | [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) |
| **Qwen3.8-27B (Swift-1.5)** | `qwen35` | 2 / 1 | [`ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound/tree/main) | [`tencent/Qwen3.8-27B-DSpine-b16`](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)<br>[`incoai/Qwen3.8-27B-DFlash2`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)<br>[`Launch80/Qwen3.8-27B-DFlash2-Int4`](https://huggingface.co/Launch80/Qwen3.8-27B-DFlash2-Int4-baked-drafter) |
| **Qwen3.8-27B (AutoRound)** | `qwen35` | 2 / 1 | [`dbirks/Qwen3.8-27B-W4A16-AutoRound`](https://huggingface.co/dbirks/Qwen3.8-27B-W4A16-AutoRound)<br>*(LoRA adapter: [muni501/hermes-r32](https://huggingface.co/muni501/Qwen3.8-27B-hermes-r32-lora))* | Same drafters as Swift-1.5 |
| **Qwen3.8-27B (Uncensored Baked)** | `qwen35` | 2 / 1 | [`Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked`](https://huggingface.co/Launch80/Swift-1.5-Qwen3.8-27B-Uncensored-Int4-baked) | `qwen38-27b-dflash2-int4-gptq` or `dflash2` *(DSpine requires bf16 head)* |
| **Recursive Flint INT4** | `flint` | 2 / 1 | [`RecursiveSI/flint-int4`](https://huggingface.co/RecursiveSI/flint-int4) | `flint-dflash2` |
| **Nanbeige4.3-33B** | `llama` | 2 / 1 | [`Nanbeige/Nanbeige4.3-33B-INT4`](https://huggingface.co/Nanbeige/Nanbeige4.3-33B-INT4) | *None* |
| **Muse-Glimmer-1.5-30B** *(GPU preview, 1 B70; CPU preview also available)* | `muse` | 1 | [`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) + our `muse-text-w4g32` pack (16.11 GB, staged on octo; not yet on HF) | *none yet* (the DFlash-2 `-assistant` checkpoints are not read) |
| **Mistral 5 Nano / NemoChonk-95B-A7B-Preview** *(GPU preview, 2 x B70/B60)* | `nemochonk` | 2 | [`TanWeiXuan/b-line` `nemo-nano-b60-int4-v1`](https://github.com/TanWeiXuan/b-line/releases/tag/nemo-nano-b60-int4-v1) (pinned INT4-g128 conversion) or [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (original MXFP4, ~60 GB) | *None* (native MTP sidecar available) |
| **DeepSeek-V4.1-Flash-1214** *(compact quant, 4 x B70)* | `deepseek41` | 4 | our quant [`nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ`](https://huggingface.co/nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ) *(download it, then install from that folder)* + DeepSeek-AI's Engram files from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (linked from your folder or downloaded for you) | DeepSeek's own DSpark (MTP) layers, in the engine's API |

<details>
<summary><b>🔍 Architectural Capabilities & Recommendations</b></summary>
<br>

- **Qwen3.8 Flash-Next** *(MoE + Gated DeltaNet hybrid)*: MTP or DFlash 2 drafter, dynamic prefix cache, step graphs, KV lending, multimodal vision.
- **Qwen3.8-27B** *(Dense Gated DeltaNet hybrid)*: Dual drafters support (DSpine b16 for 1–8 streams + internal MTP layer kicking in at $\ge 9$ streams via `XEN_DRAFTER_MTP_FROM=9`). W4A8 prefill GEMM and page-selected sparse attention.
- **Recursive Flint INT4** *(MoE, 256 experts top-6, sliding-window + full attention with sinks)*: High-throughput INT4 prefill, DFlash 2, full 262K context on a single card.
- **Nanbeige4.3-33B** *(Dense Llama architecture)*: Multi-row prefill, prefix cache.
- **Muse-Glimmer-1.5-30B** *(dense causal transformer, gated GQA attention, [Local, Local, Local, Global] × 13, RoPE on the local layers only, SwiGLU; Meta Superintelligence Labs, Apache-2.0)*: **GPU preview on one Arc Pro B70** (engine path: XMX W4-g32 projection/head kernels + new XMX attention for the gated GQA with the [Local, Local, Local, Global] pattern; bf16 KV): **1,370–1,410 tok/s prefill at 4K, 1,302 at 32K; 23.7–25.3 tok/s decode** (28–29 short); parity 24/24 greedy / 66/66 top-1 vs the CPU reference. Also a CPU preview (`xenithium-muse-forward`): [docs/muse-gpu-preview.md](docs/muse-gpu-preview.md) · [docs/muse-glimmer.md](docs/muse-glimmer.md).
- **Mistral 5 Nano (NemoChonk-95B-A7B-Preview)** *(hybrid Gated Delta Net + dense MQA attention MoE, 95.2B total / 6.7B active, 512 routed experts top-10; Mistral 5 Ecosystem Open-Weight License)*: **GPU preview on a pair of Arc Pro B70/B60 cards** (the community port by TanWeiXuan, B70 measurements by deriknel; merged with `-DXENITHIUM_NEMOCHONK=ON`): all 28 expert blocks on the cards, **999 tok/s prefill / 66 tok/s decode** at 512 tokens (2x B70, INT8 dense; 762 / 59 at 32K), XMX/DPAS kernels, MTP + prefix cache. Also a CPU preview for trying the model without cards. [docs/nemo-gpu-preview.md](docs/nemo-gpu-preview.md) · [docs/nemo-cpu-preview.md](docs/nemo-cpu-preview.md)
- **DeepSeek-V4.1-Flash-1214** *(MoE, 256 routed experts per layer, mHC, Engram, compressed + indexed attention; DeepSeek-AI, MIT)*: our compact quant puts every expert in the cards of a 4 x Arc Pro B70 box (all 4 cards on one PCIe root complex, each working on every layer), DeepSeek's Engram tables (190 GiB) are read from RAM (about 206 GiB RAM in all); parallel tool calls through the OpenAI API and `/ui`. One request at a time, 8192-token context in this release; measured speeds, copied from our test logs, are in [docs/deepseek.md](docs/deepseek.md).

> *Note on Weights & Licenses:* Checkpoints and drafters are licensed separately by their respective upstream creators. Refer to [docs/models.md](docs/models.md) for downloading instructions.

</details>

---

## 💻 System Requirements

| Requirement | Specification | Notes |
| :--- | :--- | :--- |
| **GPU Hardware** | 1, 2, or 4 **Intel® Arc™ Pro B-series** GPUs | Developed and optimized on Arc Pro B70 (Xe2 Battlemage) |
| **VRAM Footprint** | ~6.5 GiB (Qwen 27B), ~8.8 GiB (Nanbeige), ~10.5 GiB (Flint) | Weights per card at TP2. Remaining VRAM allocated to KV cache pool. |
| **Operating System** | Linux with `xe` kernel driver | Ubuntu 26.04 LTS (Kernel 7.0+) |
| **GPU Driver & Runtime**| Level Zero loader `libze1` / `libze-dev` 1.32+ | `libze-intel-gpu1` 26.35+, `libigc2` 2.41+ |
| **Compiler Toolchain** | **Intel oneAPI 2026.2** (`icpx`) | Native DPC++/C++ with SYCL runtime |
| **Compute Libraries** | **oneDNN 3.13.2** | W4A8 prefill GEMMs and opt-in prefill attention |
| **Build Tools** | CMake $\ge$ 3.28, Ninja, C++20 standard library | Zero external runtime dependencies |

<details>
<summary><b>🔧 Deep Dive: Automated Dependency Management (<code>install-deps.sh</code>)</b></summary>
<br>

`scripts/install-deps.sh` configures Intel's official apt repository and the `kobuk-team/intel-graphics` PPA using SHA-256 verified signing keys. It pins exact tested package versions:
- Compiler & SYCL Runtime: `2026.2.0-863`
- oneDNN: `2026.1.0-617`
- Compute Runtime: `26.35.39758.17` with `libigc2` `2.41.15`
- Level Zero: `1.32.0`

Pins are written to `/etc/apt/preferences.d/xenithium-deps.pref` to guarantee reproducible, rock-solid builds across updates.

</details>

---

## 🚀 Deployment & Execution

Choose the interactive launcher for local use, a `server.env` settings file for repeatable runs, direct CLI execution for scripts, or Docker for containerized deployment.

<details>
<summary><b>Method 1: Interactive TUI Launcher (Recommended for Local Dev)</b></summary>
<br>

The launcher provides an intuitive interface to select models, adjust concurrency/context on the fly, observe real-time GPU metrics, and trigger benchmark runs:

```bash
scripts/build-host.sh xenithium-launch xenithium-server
scripts/launch.sh
```
*See [docs/launcher.md](docs/launcher.md) for full keybindings and navigation guide.*

</details>

<details>
<summary><b>Method 2: Production Script with <code>server.env</code></b></summary>
<br>

Define server configuration in `./server.env`:
```ini
XEN_MODEL=$HOME/models/flint-int4
XEN_SERVED_NAME=flint
XEN_SLOTS=4             # Concurrent request slots
XEN_CONTEXT=32768       # Max context length per request
XEN_TP=2                # 2 = Dual GPU (TP2), 1 = Single GPU
XEN_KV=int8             # INT8 KV cache
```
Launch the service:
```bash
scripts/start-server.sh
```

</details>

<details>
<summary><b>Method 3: Direct Binary Execution</b></summary>
<br>

```bash
# a non-loopback --host needs --api-key-file (or --allow-insecure-bind); without --host it listens on 127.0.0.1
./build/xenithium-server \
  --model ~/models/flint-int4 \
  --host 0.0.0.0 \
  --api-key-file ~/.bline-key \
  --port 8000 \
  --slots 4 \
  --context 32768 \
  --tp 2
```

</details>

<details>
<summary><b>Method 4: Production Docker Containerization</b></summary>
<br>

The container gets `/dev/dri` (the cards), this folder and your checkpoint folders (read-only), and nothing else: no docker socket, no host process table, no host network, no home-folder mount. The API is published on `127.0.0.1` only and needs the key in `./api-key` (made once by `scripts/docker.sh`, mode 600). The launcher TUI and the old everything-shared setup are in `compose.dev.yaml`, development only (`XEN_COMPOSE_DEV=1 scripts/docker.sh ...`; read its warning first). The host needs only Docker with Compose v2, the `xe` kernel driver (Linux 7.0+) and `/dev/dri` (no oneAPI), so this is also the supported route on **Ubuntu 24.04** hosts (where `glibc 2.39` cannot install oneAPI 2026.2 apt packages directly):

```bash
# Start server in detached mode
scripts/docker.sh up -d server

# View server initialization logs
scripts/docker.sh logs -f server

# Stop server and release Level Zero handles
scripts/docker.sh down
```

To reuse pre-fetched locked PPA `.deb` files during a container build (Podman only, as `docker build` has no `--volume`), pass `--build-arg XEN_DEPS_DEBS=/debs --volume /path/to/locked-debs:/debs:ro` to `podman build -t xenithium:beta -f docker/Dockerfile .`. This covers only the locked PPA `.deb` files; the Ubuntu and Intel apt packages in the same stages still need network access (or a local apt mirror). See [docs/install.md](docs/install.md).

</details>

---

## 🌐 OpenAI-Compatible API

Xenithium serves as an immediate drop-in replacement for OpenAI API clients.

| Endpoint | Method | Capabilities |
| :--- | :---: | :--- |
| `/v1/chat/completions` | `POST` | Multi-turn chat, SSE streaming, reasoning output (`reasoning`), tool calling |
| `/v1/completions` | `POST` | Raw text completions |
| `/v1/responses` | `POST` | Stateless structured responses, instructions, and function execution |
| `/v1/messages`, `/v1/messages/count_tokens` | `POST` | Anthropic Messages API (stateless): text, images, tool use, streaming, thinking blocks; `x-api-key` or Bearer key |
| `/v1/models` | `GET` | List currently loaded active model |
| `/health`, `/version`, `/metrics` | `GET` | Readiness check (`503` while startup prefix-cache pinning / warm-up runs, `200` once ready), build commit hash, real-time Level Zero metrics |

### Example: Tool Calling & Reasoning

With `tool_choice: "none"` the tools are left out of the prompt (Qwen4 and Qwen3.8), so the model answers in text; before rc4 the tools were still shown, the model could write a call, and the reply came back empty (reported in nxtlvlyt/b-line issue #10). A call the model writes inside its thinking block is now returned when the request has tools.

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "flint",
    "messages": [
      {"role": "user", "content": "What is the status of node #4?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_node_status",
          "description": "Fetch current status of a cluster node",
          "parameters": {
            "type": "object",
            "properties": {"node_id": {"type": "integer"}},
            "required": ["node_id"]
          }
        }
      }
    ]
  }'
```

*Vision input:* Enable with `XEN_VISION=1`. Accepts base64 `data:` and HTTP URLs for images, or video files parsed directly via FFmpeg (`XEN_VISION_FFMPEG`).

*Thinking toggle:* Chat requests accept top-level `"enable_thinking": true|false` (same meaning as `chat_template_kwargs.enable_thinking`; if both are sent, `chat_template_kwargs.enable_thinking` wins), as well as `"reasoning_effort": "off"`.

---

## 📚 Documentation Index

| Guide | Description |
| :--- | :--- |
| 🔌 [Connect Your Tools](docs/connect.md) | Connect Codex CLI, OpenCode, Cline, Continue, Open WebUI, Claude Code (via proxy), Python, and `curl` |
| 🚀 [One-Command Installer](docs/install.md) | `scripts/install.sh` steps, flags, Web UI, day-2 updates, and LAN access |
| 🤖 [Opt-In Agent & Workspace Tools](docs/agent.md) | Jailed workspace file tools with Plan (read-only) and Ask (approve diffs) modes; off by default |
| 🌐 [Agent Web, Skills & MCP](docs/agent-web.md) | SSRF-safe web fetch/search, read-only `SKILL.md` skills, stdlib MCP client; off by default |
| 🩺 [Troubleshooting](docs/troubleshooting.md) | Slow speeds, PCIe link widths, kernel 7.0 `xe` resets, containers, RAM, and WSL2 |
| 📖 [Model Setup Guide](docs/models.md) | Checkpoint layouts, directory structures, and downloading steps |
| 🧠 [Muse-Glimmer GPU Preview](docs/muse-gpu-preview.md) | Muse-Glimmer-1.5-30B on one Arc Pro B70: 1,370 tok/s prefill, 24 tok/s decode, XMX W4-g32 kernels, bf16 KV |
| 🧠 [NemoChonk GPU Preview](docs/nemo-gpu-preview.md) | Mistral 5 Nano (NemoChonk-95B-A7B-Preview) on 2 x Arc Pro B70/B60: 999 tok/s prefill, 66 tok/s decode, XMX kernels, MTP |
| 🧠 [NemoChonk CPU Preview](docs/nemo-cpu-preview.md) | Mistral 5 Nano on the CPU: one command, ~0.3–0.4 s/token, parity, limits |
| ⚙️ [Server Environment & Flags](docs/server-env.md) | Complete reference of environment variables, CLI flags, and tuning parameters |
| 🖥️ [Launcher TUI Guide](docs/launcher.md) | Interface navigation, diagnostics, and real-time monitoring |
| 🧩 [LoRA Adapter Support](docs/lora.md) | Loading runtime LoRA adapters on dense architectures |
| 🎯 [Swift-1.5 27B Tuning](docs/qwen38-27b/recommended-settings.md) | Measured high-performance flags per use case |
| ⚡ [Qwen3.8 Flash-Next Tuning](docs/qwen38-flash-next/recommended-settings.md) | Measured 4-card high-throughput configuration |
| 📊 [Benchmarking Manual](docs/bench-guide.md) | Running synthetic and standard benchmark suites |
| 🔬 [Benchmark Reference](docs/bench.md) | Metric computation formulas, concurrency sweeps, and scenarios |

---

## 🗂️ Repository Architecture

```
xenithium-repo/
├── include/xenithium/       # Public C++ headers
├── src/
│   ├── arch/                # Architecture definitions (qwen35, qwen38, flint, llama)
│   ├── kernels/             # SYCL & ESIMD kernels (gemm, attention, moe, comm, drafter)
│   ├── model/               # Model weights loaders, safetensors, placement
│   ├── rt/                  # Level Zero hardware runtime & multi-GPU TP fabric
│   ├── core/                # Batching scheduler, prefix cache, speculative engine
│   ├── server/              # High-concurrency HTTP/REST server & SSE streaming
│   └── text/                # Native Tokenizer, Unicode tables, Jinja parser
├── tools/
│   ├── server/              # xenithium-server entry point
│   ├── launch/              # TUI launcher binary
│   └── bench/               # xenithium-bench benchmarking suite
├── docs/                    # Architectural guides, benchmarks, and references
├── docker/                  # Dockerfile and dependency manifests
└── scripts/                 # Automation scripts (install, build, launch, test)
```

---

## 📄 Licence & Attribution

**B-Line** is licensed under the **Apache License, Version 2.0** (see [LICENSE](LICENSE)).<br>
B-Line is an extensively modified fork originally based on [Xenithium](https://github.com/Niluthon/Xenithium) by **Niluthon** (Apache-2.0, upstream commit `ab8e45b8`); upstream copyright and modification notices are preserved in [NOTICE](NOTICE). Not endorsed by Niluthon or any model creator.

> *Third-Party Models:* Model weights, drafters, and LoRA adapters referenced in this repository are subject to their respective creators' third-party licenses. B-Line does not distribute weights or modify upstream licensing terms. Verify all model terms prior to deployment.
