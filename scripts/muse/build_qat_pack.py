#!/usr/bin/env python3
"""Build B-Line's Intel XMX QAT g256 overlay (`qat/layer-000..051.bin`, `head.bin`, `embed.bin`, `norms.bin`)
directly from Meta's official `meta-models/Muse-Glimmer-1.5-30B-INT4` Hugging Face checkpoint
(or a pre-split `muse-text-int4` directory).

Usage:
  python3 scripts/muse/build_qat_pack.py --src /path/to/Muse-Glimmer-1.5-30B-INT4 --dst /path/to/muse-text-qat
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import struct
import sys
import numpy as np

H, I, L, V = 6656, 19968, 52, 202048
MAX_HEADER_BYTES = 64 * 1024 * 1024


def read_safetensors_header(path: str):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n == 0 or n > MAX_HEADER_BYTES:
            raise ValueError(f"{path}: implausible safetensors header size {n}")
        h = json.loads(f.read(n))
    return h, 8 + n


class Shard:
    def __init__(self, path: str):
        self.path = path
        self.h, self.base = read_safetensors_header(path)

    def arr(self, name: str, expect_dtype: str | None = None) -> np.memmap:
        t = self.h[name]
        if expect_dtype is not None and t["dtype"] != expect_dtype:
            raise ValueError(f"{name}: expected dtype {expect_dtype}, got {t['dtype']}")
        a, b = t["data_offsets"]
        dt = {"U8": np.uint8, "F16": np.float16, "BF16": np.uint16}[t["dtype"]]
        shape = tuple(t["shape"])
        expected = int(np.prod(shape)) * np.dtype(dt).itemsize
        if (b - a) != expected:
            raise ValueError(f"{name}: byte size mismatch ({b - a} != {expected})")
        return np.memmap(self.path, dtype=dt, mode="r", offset=self.base + a, shape=shape)


class Store:
    """Transparent reader for either HF `model.safetensors.index.json` or per-layer `layer-NNN.safetensors`."""

    def __init__(self, src_dir: str):
        self.src = pathlib.Path(src_dir)
        self.cache: dict[str, Shard] = {}
        idx_path = self.src / "model.safetensors.index.json"
        if idx_path.is_file():
            self.weight_map: dict[str, str] | None = json.loads(idx_path.read_text())["weight_map"]
        else:
            self.weight_map = None

    def _shard(self, rel: str) -> Shard:
        if rel not in self.cache:
            if len(self.cache) >= 8:
                self.cache.clear()
            self.cache[rel] = Shard(str(self.src / rel))
        return self.cache[rel]

    def arr(self, name: str, fallback_file: str, expect_dtype: str | None = None) -> np.memmap:
        rel = self.weight_map[name] if self.weight_map is not None else fallback_file
        return self._shard(rel).arr(name, expect_dtype=expect_dtype)


def blocks_of(packed: np.ndarray, n: int, k: int) -> np.ndarray:
    if n % 16 != 0 or k % 128 != 0:
        raise ValueError(f"QAT g256 tiling requires n%16==0 and k%128==0, got n={n}, k={k}")
    p = np.asarray(packed, dtype=np.uint8).reshape(n // 16, 16, k // 128, 64)
    return np.ascontiguousarray(p.transpose(2, 0, 3, 1)).reshape(-1)  # [k/128][n/16][64][16]


def write_mat(f, store: Store, module: str, n: int, k: int, fallback_file: str):
    p = store.arr(module + ".weight_packed", fallback_file, "U8")
    s = store.arr(module + ".weight_scale", fallback_file, "F16")
    o = store.arr(module + ".weight_offset", fallback_file, "F16")
    if p.shape != (n, k // 2) or s.shape != (n, k // 256) or o.shape != (n, k // 256):
        raise ValueError(f"{module}: unexpected shapes p={p.shape} s={s.shape} o={o.shape}")
    f.write(blocks_of(p, n, k).tobytes())
    f.write(np.ascontiguousarray(s.T).tobytes())
    f.write(np.ascontiguousarray(o.T).tobytes())


def write_gu(f, store: Store, prefix: str, inter: int, hidden: int, fallback_file: str):
    # Matches B-Line `mlp_gu4`: gate columns [0..inter-1] followed by up columns [inter..2*inter-1]
    # Blocks: [hidden/128][2*inter/16][1024], scales/offsets: [hidden/256][2*inter]
    pg = store.arr(prefix + "mlp.gate_proj.weight_packed", fallback_file, "U8")
    pu = store.arr(prefix + "mlp.up_proj.weight_packed", fallback_file, "U8")
    sg = store.arr(prefix + "mlp.gate_proj.weight_scale", fallback_file, "F16")
    su = store.arr(prefix + "mlp.up_proj.weight_scale", fallback_file, "F16")
    og = store.arr(prefix + "mlp.gate_proj.weight_offset", fallback_file, "F16")
    ou = store.arr(prefix + "mlp.up_proj.weight_offset", fallback_file, "F16")
    bg = blocks_of(pg, inter, hidden).reshape(hidden // 128, inter // 16, 1024)
    bu = blocks_of(pu, inter, hidden).reshape(hidden // 128, inter // 16, 1024)
    f.write(np.ascontiguousarray(np.concatenate([bg, bu], axis=1)).tobytes())
    f.write(np.ascontiguousarray(np.concatenate([sg.T, su.T], axis=1)).tobytes())
    f.write(np.ascontiguousarray(np.concatenate([og.T, ou.T], axis=1)).tobytes())


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if sys.byteorder != "little":
        raise RuntimeError("B-Line QAT binary packs require a little-endian host")
    ap = argparse.ArgumentParser(description="Repack Meta Muse-Glimmer-1.5-30B-INT4 into B-Line QAT g256 overlay.")
    ap.add_argument("--src", required=True, help="Path to Meta Muse-Glimmer-1.5-30B-INT4 (or muse-text-int4) directory")
    ap.add_argument("--dst", required=True, help="Output directory (writes <dst>/qat/layer-000..051.bin, head.bin, embed.bin, norms.bin)")
    ap.add_argument("--sha256", action="store_true", help="Write <dst>/qat/SHA256SUMS after packing")
    args = ap.parse_args()

    src = pathlib.Path(args.src)
    dst = pathlib.Path(args.dst)
    qat_dir = dst / "qat"
    qat_dir.mkdir(parents=True, exist_ok=True)

    for fn in ["config.json", "chat_template.jinja", "generation_config.json", "tokenizer_config.json", "tokenizer.json"]:
        sp = src / fn
        if sp.is_file():
            (dst / fn).write_bytes(sp.read_bytes())

    store = Store(str(src))
    M = "model.language_model."

    # embed.bin stays row-major ([V][H/2], [V][H/256], [V][H/256]) for token-ID row lookup
    e = store.arr(M + "embed_tokens.weight_packed", "embed.safetensors", "U8")
    es = store.arr(M + "embed_tokens.weight_scale", "embed.safetensors", "F16")
    eo = store.arr(M + "embed_tokens.weight_offset", "embed.safetensors", "F16")
    if e.shape != (V, H // 2) or es.shape != (V, H // 256) or eo.shape != (V, H // 256):
        raise ValueError(f"embed_tokens: unexpected shapes e={e.shape} es={es.shape} eo={eo.shape}")
    with open(qat_dir / "embed.bin", "wb") as f:
        f.write(np.ascontiguousarray(e).tobytes())
        f.write(np.ascontiguousarray(es).tobytes())
        f.write(np.ascontiguousarray(eo).tobytes())
    del e, es, eo

    with open(qat_dir / "head.bin", "wb") as f:
        write_mat(f, store, "lm_head", V, H, "lm_head.safetensors")

    # norms.bin layout: final norm [H] bf16 followed by 4x [H] bf16 per layer 0..51
    nf = store.arr(M + "norm.weight", "norm.safetensors", "BF16")
    with open(qat_dir / "norms.bin", "wb") as f:
        f.write(np.ascontiguousarray(nf, dtype=np.uint16).tobytes())
    del nf

    for l in range(L):
        fb = f"layer-{l:03d}.safetensors"
        P = M + f"layers.{l}."
        with open(qat_dir / f"layer-{l:03d}.bin", "wb") as f:
            write_mat(f, store, P + "self_attn.q_proj", 4096, H, fb)
            write_mat(f, store, P + "self_attn.k_proj", 256, H, fb)
            write_mat(f, store, P + "self_attn.v_proj", 256, H, fb)
            write_mat(f, store, P + "self_attn.gate_proj", 4096, H, fb)
            write_mat(f, store, P + "self_attn.o_proj", H, 4096, fb)
            write_gu(f, store, P, I, H, fb)
            write_mat(f, store, P + "mlp.down_proj", H, I, fb)
        with open(qat_dir / "norms.bin", "ab") as f:
            for nm in [
                P + "input_layernorm.weight",
                P + "post_attention_layernorm.weight",
                P + "pre_feedforward_layernorm.weight",
                P + "post_feedforward_layernorm.weight",
            ]:
                arr = store.arr(nm, fb, "BF16")
                f.write(np.ascontiguousarray(arr, dtype=np.uint16).tobytes())
                del arr
        if l % 8 == 0 or l == L - 1:
            print(f"packed layer {l:02d}/{L - 1}", flush=True)

    if args.sha256:
        files = sorted(p.name for p in qat_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS")
        lines = [f"{sha256_file(qat_dir / name)}  {name}\n" for name in files]
        (qat_dir / "SHA256SUMS").write_text("".join(lines))

    print(f"DONE: {qat_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
