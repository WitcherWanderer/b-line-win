# B-Line on Windows, without WSL or Docker

This folder builds and runs the B-Line 1.0.0 server as a normal Windows program (`bline-server.exe`). It is an unofficial
port, tested on one machine: Windows 11, one Intel Arc Pro B70 (32 GB), 64 GB RAM.

## What works

- Qwen4-35B-A3B INT4 with the DFlash 2 drafter, on **one card**
- The OpenAI-compatible API: chat, streaming, thinking, tool calls, JSON schema output, prefix cache, 4 requests at once
- Images as `data:` URLs or `http(s)` links: PNG, JPEG, WebP, GIF (first frame) and BMP. `https` uses Windows' own TLS and
  certificate store; links to loopback and private addresses are refused, as on Linux

## What is not in it

- Video input
- Other models (only the Qwen4 runtime is registered) and more than one card
- The web UI, installer, launcher and agent tools

## Measured (20 December 2026)

Same arguments, 512-token answers, thinking off, 18 runs each:

| | Windows | WSL2 (Docker image v1.0.0) |
|---|---|---|
| Decode, median of all runs | 284 tok/s | 285 tok/s (a second set: 261, with almost no free RAM) |
| Reading a 128K prompt | 5,421 tok/s | 5,741 tok/s |
| RAM in use | about 25 GB | about 40 GB, some 20 GB of it file cache |

The Windows figures are from the text-only build; with images on, the median was again 284 tok/s. Prompts up to 516K tokens
were checked at the default 512K context, and 1,039K with `-Context 1048576`.

Not tested: sessions lasting hours, `-Resident 0`, several long prompts at once.

## Build

1. Install [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/) with the C++ workload and CMake tools
   (for `ninja`), Intel oneAPI 2026.0 (DPC++ compiler, oneDNN, `ocloc`), and Python 3.
2. Download `level-zero-win-sdk-1.37.0.zip` from the
   [Level Zero 1.37.0 release](https://github.com/oneapi-src/level-zero/releases/tag/v1.37.0) and unpack it so that
   `win\sdk\include` and `win\sdk\lib` exist.
3. From a folder without spaces in its path:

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

Set the two model folders at the top of `start.bat` and run it. It needs about 28 GB of free RAM, because a 20 GB table is kept
in RAM. The server listens on this computer only, on port 8084, without an API key.

Options of `serve.ps1`:

| Option | Default | Meaning |
|---|---|---|
| `-Card` | 0 | Level Zero device number of the card |
| `-Context` | 524288 | Context length, up to 1048576 |
| `-ImageMinTokens`, `-ImageMaxTokens` | 1024, 4096 | Images are scaled to between these sizes (1 token = 32x32 pixels). The minimum can be at most half the maximum |
| `-Resident` | 1 | 1 keeps the 20 GB table in RAM, 0 reads it from disk |

Everything else is in `server-args.txt`.

## Tests

With the server running:

```powershell
python -X utf8 win/tests/check.py 8084
powershell -ExecutionPolicy Bypass -File win/tests/mkimg.ps1
python -X utf8 win/tests/check_img.py 8084
```

`check_img.py` fetches public test images and opens badssl.com. `win/tests/hosttests.py` builds and runs the project's own fetch,
image and vision host tests. Four fetch checks fail there: Windows refuses number-style hosts such as `http://2130706433/` as
"cannot resolve", where the test expects the word "loopback" or "private". They are refused either way.

## How it works

| File | Job |
|---|---|
| `posix_win.*`, `posix/` | Windows versions of the POSIX calls the engine uses |
| `posix_net.cpp` | sockets, `epoll` and `eventfd` on Winsock |
| `server/tls_win.cpp` | the TLS client, on Schannel |
| `server/wic.cpp` | WebP, GIF and BMP, through the Windows Imaging Component |
| `xl_shared.cpp` | the launch-profile table shared by the program and the 256-GRF kernel DLL |
| `main_win.cpp` | a small speed probe (`build.py probe`) |

Intel's GPU compiler crashes on two multi-card functions in `src/kernels/comm/wire.cpp`, so the Windows build leaves those out.
The Linux code path keeps them, but this fork has not been compiled on Linux: use the original B-Line there.
