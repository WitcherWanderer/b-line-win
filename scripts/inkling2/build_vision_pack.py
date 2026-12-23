#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Build a compact Q8-g128 vision pack (~330 MiB) from an Inkling-2-Mini HF checkpoint
for B-Line Mini and B-Line Cascade 3 (shared Inkling2VisionEncoder).

Outputs to --out-dir:
  - vision_config.json
  - vision.safetensors
  - SHA256SUMS
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors


def quantize_q8_g128(w_f32: torch.Tensor, group: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-group INT8 quantization: w[N, K] -> (q[N, K] int8, s[N, K//group] float32)."""
    assert w_f32.ndim == 2
    n, k = w_f32.shape
    assert k % group == 0, f"K={k} not divisible by group={group}"
    w = w_f32.float().contiguous().view(n, k // group, group)
    amax = w.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
    q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8).view(n, k)
    s = torch.where(amax.squeeze(-1) > 0, (amax.squeeze(-1) / 127.0), torch.zeros_like(amax.squeeze(-1))).to(torch.float32)
    return q.contiguous(), s.contiguous()


def load_tensor_from_hf(src_dir: Path, name: str, file_map: dict[str, Path], handles: dict[Path, safe_open]) -> torch.Tensor:
    fpath = file_map[name]
    if fpath not in handles:
        handles[fpath] = safe_open(str(fpath), framework="pt", device="cpu")
    return handles[fpath].get_tensor(name)


def build_file_map(src_dir: Path) -> dict[str, Path]:
    idx = src_dir / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        return {k: src_dir / v for k, v in wm.items()}
    single = src_dir / "model.safetensors"
    if not single.is_file():
        cands = sorted(src_dir.glob("model-*.safetensors"))
        if not cands:
            raise FileNotFoundError(f"No model*.safetensors found in {src_dir}")
        single = cands[0]
    with open(single, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return {k: single for k in hdr.keys() if k != "__metadata__"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build compact Q8-g128 Inkling2 vision pack")
    ap.add_argument("--src", required=True, help="HF Inkling-2-Mini checkpoint directory")
    ap.add_argument("--out", required=True, help="Output vision pack directory")
    ap.add_argument("--group", type=int, default=128, choices=[32, 64, 128])
    args = ap.parse_args()

    t0 = time.perf_counter()
    src_dir = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    vc = hf_cfg["vision_config"]
    hidden = int(vc["hidden_size"])
    layers = int(vc["num_hidden_layers"])
    heads = int(vc["num_attention_heads"])
    mlp_ratio = float(vc.get("mlp_ratio", 4.0))
    inter = int(vc.get("intermediate_size", round(hidden * mlp_ratio)))
    patch_size = int(vc.get("native_patch_size", vc.get("patch_size", 20)))
    spatial_merge = int(vc.get("adapter_merge_size", vc.get("spatial_merge_size", 2)))
    grid_size = int(vc.get("posemb_grid_size", 32))
    proj_hidden = int(vc.get("projection_hidden_dim", 4096))
    text_hidden = int(vc.get("text_hidden_size", hf_cfg["text_config"]["hidden_size"]))
    ln_eps = float(vc.get("layer_norm_eps", 1e-5))
    rope_theta = float((vc.get("rope_parameters") or {}).get("rope_theta", 10000.0))
    image_token_id = int(hf_cfg.get("image_token_id", 200054))

    fmap = build_file_map(src_dir)
    handles: dict[Path, safe_open] = {}
    out_tensors: dict[str, torch.Tensor] = {}

    def get_t(name: str) -> torch.Tensor:
        return load_tensor_from_hf(src_dir, name, fmap, handles)

    # 1. Embeddings & pre-LN (exact BF16 / F32 — only ~4.5 MB total)
    out_tensors["embeddings.patch_embedding.weight"] = get_t("model.visual.backbone.embeddings.patch_embedding.weight").to(torch.bfloat16).contiguous()
    out_tensors["embeddings.position_embedding"] = get_t("model.visual.backbone.embeddings.position_embedding").to(torch.bfloat16).contiguous()
    out_tensors["embeddings.class_embedding"] = get_t("model.visual.backbone.embeddings.class_embedding").to(torch.float32).contiguous()
    out_tensors["embeddings.cls_position_embedding"] = get_t("model.visual.backbone.embeddings.cls_position_embedding").to(torch.float32).contiguous()
    out_tensors["ln_pre.weight"] = get_t("model.visual.backbone.ln_pre.weight").to(torch.float32).contiguous()
    out_tensors["ln_pre.bias"] = get_t("model.visual.backbone.ln_pre.bias").to(torch.float32).contiguous()

    # 2. 23 ViT encoder layers: QKV fused Q8-g128, out_proj Q8-g128, MLP fc1/fc2 Q8-g128; norms/gammas/biases exact F32/BF16
    q8_count = 0
    for l in range(layers):
        sp = f"model.visual.backbone.layers.{l}"
        dp = f"layers.{l}"
        for k_src, k_dst in [
            ("ln_1.weight", "ln_1.weight"),
            ("ln_1.bias", "ln_1.bias"),
            ("ln_2.weight", "ln_2.weight"),
            ("ln_2.bias", "ln_2.bias"),
            ("ls_1.gamma", "ls_1.gamma"),
            ("ls_2.gamma", "ls_2.gamma"),
            ("self_attn.out_proj.bias", "self_attn.out_proj.bias"),
            ("mlp.c_fc.bias", "mlp.c_fc.bias"),
            ("mlp.c_proj.bias", "mlp.c_proj.bias"),
        ]:
            out_tensors[f"{dp}.{k_dst}"] = get_t(f"{sp}.{k_src}").to(torch.float32).contiguous()

        # Fused QKV weight [3*H, H] and bias [3*H]
        wq = get_t(f"{sp}.self_attn.q_proj.weight")
        wk = get_t(f"{sp}.self_attn.k_proj.weight")
        wv = get_t(f"{sp}.self_attn.v_proj.weight")
        bq = get_t(f"{sp}.self_attn.q_proj.bias").to(torch.float32)
        bk = get_t(f"{sp}.self_attn.k_proj.bias").to(torch.float32)
        bv = get_t(f"{sp}.self_attn.v_proj.bias").to(torch.float32)
        wqkv = torch.cat([wq, wk, wv], dim=0)
        bqkv = torch.cat([bq, bk, bv], dim=0).contiguous()
        q, s = quantize_q8_g128(wqkv, args.group)
        out_tensors[f"{dp}.self_attn.qkv.q"] = q
        out_tensors[f"{dp}.self_attn.qkv.s"] = s
        out_tensors[f"{dp}.self_attn.qkv.bias"] = bqkv
        q8_count += 1

        for k_src, k_dst in [
            ("self_attn.out_proj.weight", "self_attn.out_proj"),
            ("mlp.c_fc.weight", "mlp.c_fc"),
            ("mlp.c_proj.weight", "mlp.c_proj"),
        ]:
            q, s = quantize_q8_g128(get_t(f"{sp}.{k_src}"), args.group)
            out_tensors[f"{dp}.{k_dst}.q"] = q
            out_tensors[f"{dp}.{k_dst}.s"] = s
            q8_count += 1

    # 3. 2x2 Spatial Merger MLP projector (proj_in [4096, 4096], proj_out [2304, 4096], bias=False)
    for k_src, k_dst in [
        ("model.visual.proj_in.weight", "proj_in"),
        ("model.visual.proj_out.weight", "proj_out"),
    ]:
        q, s = quantize_q8_g128(get_t(k_src), args.group)
        out_tensors[f"{k_dst}.q"] = q
        out_tensors[f"{k_dst}.s"] = s
        q8_count += 1

    vcfg = {
        "arch": "inkling2_vision",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_attention_heads": heads,
        "num_hidden_layers": layers,
        "patch_size": patch_size,
        "spatial_merge_size": spatial_merge,
        "posemb_grid_size": grid_size,
        "projection_hidden_dim": proj_hidden,
        "projector_bias": False,
        "text_hidden_size": text_hidden,
        "rope_theta": rope_theta,
        "layer_norm_eps": ln_eps,
        "image_token_id": image_token_id,
        "group": args.group,
        "q8_modules": q8_count,
        "bf16_modules": 2,
    }

    cfg_path = out_dir / "vision_config.json"
    sf_path = out_dir / "vision.safetensors"
    cfg_path.write_text(json.dumps(vcfg, indent=2) + "\n", encoding="utf-8")
    save_safetensors(out_tensors, str(sf_path), metadata={"arch": "inkling2_vision", "format": "q8_g128", "license": "apache-2.0"})

    sha_lines = [
        f"{sha256_file(cfg_path)}  vision_config.json",
        f"{sha256_file(sf_path)}  vision.safetensors",
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    dt = time.perf_counter() - t0
    sz_mib = sf_path.stat().st_size / 1048576.0
    print(f"BUILT {out_dir} in {dt:.2f}s: vision.safetensors = {sz_mib:.2f} MiB ({len(out_tensors)} tensors, {q8_count} Q8-g{args.group} mats)")


if __name__ == "__main__":
    main()
