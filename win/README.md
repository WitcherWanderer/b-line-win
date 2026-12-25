# How the Windows port works

To build and run it, see the [main README](../README.md).

| File | Job |
|---|---|
| `posix_win.*`, `posix/` | Windows versions of the POSIX calls the engine uses |
| `posix_net.cpp` | sockets, `epoll` and `eventfd` on Winsock |
| `server/tls_win.cpp` | the TLS client, on Schannel |
| `server/wic.cpp` | WebP, GIF and BMP, through the Windows Imaging Component |
| `xl_shared.cpp` | the launch-profile table shared by the program and the 256-GRF kernel DLL |
| `serve.ps1`, `serve-muse.ps1` | start the server with Qwen4 or Muse-Glimmer |
| `prep-muse.py` | adds the layer norms to the small Muse-Glimmer base pack |
| `gpucache.py` | used by `build.py`: keeps compiled GPU code in `build-win/gpu-cache` and reuses it when its input, options and compiler are the same (safe to delete) |
| `main_win.cpp` | a small speed probe (`build.py probe`) |

Intel's GPU compiler crashes on two multi-card functions in `src/kernels/comm/wire.cpp`, so the Windows build leaves those out.
The Linux code path keeps them, but this fork has not been compiled on Linux: use the original B-Line there.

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
