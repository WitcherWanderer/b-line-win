# b-line-win: Qwen4-35B-A3B and Muse-Glimmer 1.5 on an Intel Arc Pro B70, native on Windows

Runs Qwen4-35B-A3B at about **284 tokens per second** and Muse-Glimmer 1.5 30B at about **105 to 125** on one Arc Pro B70, as a
normal Windows program: no WSL, no Docker. It has an OpenAI-compatible API and reads images.

This is an unofficial Windows port of [B-Line](https://github.com/nxtlvlyt/b-line) 1.5.4 by nxtlvltech, which is built on
[Xenithium](https://github.com/Niluthon/Xenithium) by Niluthon. Neither they nor Intel made or endorse it. For Linux, other models or
more than one card, use the original B-Line.

## What works

- Qwen4-35B-A3B INT4 with the DFlash 2 drafter, on **one card**
- Muse-Glimmer 1.5 30B with Meta's official INT4 weights and drafter, on one card: see [below](#muse-glimmer-15-30b)
- The OpenAI-compatible API: chat, streaming, thinking, tool calls, JSON schema output, prefix cache, 4 requests at once
- Images as `data:` URLs or `http(s)` links: PNG, JPEG, WebP, GIF (first frame) and BMP. `https` uses Windows' own TLS and
  certificate store; links to loopback and private addresses are refused

## What is not in it

- Video input
- Other models and more than one card
- The web UI, installer, launcher and agent tools

## What you need

- Windows 11 and one Intel Arc Pro B70 (32 GB) with a current driver
- 64 GB of RAM, with about 28 GB free at start: a 20 GB table is kept in RAM
- About 46 GB of disk space for the model
- The build tools below. There is no ready-made download

Tested on one machine with this hardware. Other Arc cards have not been tried.

## Build

1. Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/) with the C++ workload and CMake tools
   (for `ninja`), Intel oneAPI 2026.0 (DPC++ compiler, oneDNN, `ocloc`), and Python 3.
2. Get the code, into a folder without spaces in its path:

```powershell
git clone https://github.com/WitcherWanderer/b-line-win
```

3. Download `level-zero-win-sdk-1.37.0.zip` from the
   [Level Zero 1.37.0 release](https://github.com/oneapi-src/level-zero/releases/tag/v1.37.0) and unpack it so that
   `win\sdk\include` and `win\sdk\lib` exist.
4. Build it, from inside that folder:

```powershell
python -X utf8 win/build.py server
```

The result is in `build-win`. If oneAPI is somewhere else, set `BLINE_ONEAPI` to its `2026.0` folder. The program needs
oneAPI's DLLs at run time too.

## Model

About 46 GB in total, with the `hf` command from `pip install huggingface_hub`:

```powershell
hf download nxtlvltech/Qwen4-35B-A3B-B-Line-int4 --revision d22d73d8e36bb86eaa60c696c576925df694e557 --local-dir C:\Models\Qwen4-35B-A3B-B-Line-int4
```

```powershell
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir C:\Models\Qwen4-35B-A3B-Dflash2
```

## Run

Set the two model folders at the top of `win\start.bat` and run it. It is ready when it says "serving on", after about half a
minute. The server listens on this computer only, on port 8084, without an API key.

For a chat app or coding tool, use:

- Base URL: `http://127.0.0.1:8084/v1`
- Model: `Qwen4-35B-A3B-BLine-B70`
- API key: anything

### Options

Add these to the `serve.ps1` line in `start.bat`:

| Option | Default | Meaning |
|---|---|---|
| `-Card` | 0 | Level Zero device number of the card |
| `-Context` | 524288 | Context length, up to 1048576 |
| `-ImageMinTokens`, `-ImageMaxTokens` | 1024, 4096 | Images are scaled to between these sizes (1 token = 32x32 pixels). The minimum can be at most half the maximum |
| `-Resident` | 1 | 1 keeps the 20 GB table in RAM, 0 reads it from disk |

Everything else is in `win/server-args.txt`.

### Optional: a drafter for agent work

[DBlaze-FT](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B) by nxtlvltech replaces the drafter folder and nothing else.
Measured here on coding-agent conversations with thinking on: 322 tok/s against 296, with identical greedy answers. Plain
questions run at the same speed.

## Muse-Glimmer 1.5 30B

Four downloads, about 25 GB, then two conversions that need another 14 GB:

```powershell
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 --local-dir C:\Models\Glimmer-INT4
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --local-dir C:\Models\Glimmer-drafter
hf download nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-W4-g32 --exclude "layer-*" --local-dir C:\Models\Glimmer-base
hf download nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-Vision-Q8 --local-dir C:\Models\Glimmer-vision
```

```powershell
python win/prep-muse.py C:\Models\Glimmer-INT4 C:\Models\Glimmer-base
python scripts/muse/build_qat_pack.py --src C:\Models\Glimmer-INT4 --dst C:\Models\Glimmer-qat
```

The second one needs `numpy`. `Glimmer-INT4` is not needed after that. Start the server with:

```powershell
powershell -ExecutionPolicy Bypass -File win\serve-muse.ps1 -Base C:\Models\Glimmer-base -Qat C:\Models\Glimmer-qat\qat -Drafter C:\Models\Glimmer-drafter -Vision C:\Models\Glimmer-vision
```

The model name is `Muse-Glimmer-1.5-30B-BLine-B70`. Defaults: two requests at once with 128K context each (`-Slots`, `-Context`),
about 21 GB of card memory with images on. Leave out `-Vision` for text only.

Measured on 20 December 2026 against llama.cpp b13526 (Vulkan, Meta's INT4 GGUF and drafter, 7 drafted tokens) on the same card.
450-token answers, low reasoning effort, one run each:

| Prompt | llama.cpp, greedy | Here, greedy | llama.cpp, temperature 1 | Here, temperature 1 |
|---|---|---|---|---|
| Code | 73 tok/s | 192 tok/s | 59 tok/s | 139 tok/s |
| Chat | 47 tok/s | 111 tok/s | 42 tok/s | 90 tok/s |
| Maths | 73 tok/s | 183 tok/s | 83 tok/s | 171 tok/s |
| Story | 39 tok/s | 78 tok/s | 36 tok/s | 74 tok/s |

It read a 35K prompt at 2,310 tok/s and an 81K prompt at 1,915 tok/s. Longer prompts and sessions lasting hours were not tested.

## Speed (Qwen4)

Measured on 20 December 2026. Same arguments, 512-token answers, thinking off, 18 runs each:

| | Windows | WSL2 (Docker image v1.0.0) |
|---|---|---|
| Decode, median of all runs | 284 tok/s | 285 tok/s (a second set: 261, with almost no free RAM) |
| Reading a 128K prompt | 5,421 tok/s | 5,741 tok/s |
| RAM in use | about 25 GB | about 40 GB, some 20 GB of it file cache |

The Windows figures are from the text-only build; with images on, the median was again 284 tok/s. Prompts up to 516K tokens
were checked at the default 512K context, and 1,039K with `-Context 1048576`.

This table was measured before upstream's faster prompt reading (bd82075) was added. Old and new Windows builds compared,
with identical greedy answers and unchanged writing speed:

| Prompt tokens | Before | Now |
|---|---|---|
| 1,734 | 5,835 tok/s | 6,648 tok/s |
| 6,837 | 5,960 tok/s | 6,660 tok/s |
| 23,267 | 5,798 tok/s | 6,534 tok/s |
| 38,998 | 5,710 tok/s | 6,421 tok/s |
| 111,450 | 5,472 tok/s | 6,125 tok/s |

Not tested: sessions lasting hours, `-Resident 0`, several long prompts at once.

## More

- [win/README.md](win/README.md): how the port works, and its tests
- [CHANGES.md](CHANGES.md): what changed
- The `docs` folder comes from the original project and describes the Linux version

## Licence

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Xenithium is Copyright 2026 Niluthon; B-Line's changes are by
nxtlvltech. The model and drafter are not part of this repository and have their own licences, shown on their download pages.
