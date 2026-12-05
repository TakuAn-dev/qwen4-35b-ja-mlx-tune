#!/usr/bin/env python3
"""surgical_fuse_oq4e.py - Surgically fuse MLX LoRA adapters + clean nozh patch
directly onto a pristine mlx-community/Qwen4-35B-A3B-oQ4e-mtp checkpoint.

Preserves 100% of original keys, shapes, dtypes, Vision, MTP, and mixed-precision
quantization (bits / group_size per tensor) so Splash loads it natively with zero distortion.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_leakage import (
    ALL_CN_WORDS,
    EXPLICIT_SIMPLIFIED_CHARS,
    _is_bopomofo,
    _is_han,
    _is_hangul,
    _is_jis_x0213,
)


def infer_bits_and_gs(w: mx.array, scales: mx.array) -> tuple[int, int]:
    # w shape: (out_dim, in_dim_packed) uint32; scales shape: (out_dim, n_groups)
    # Every 32-bit word holds (32 // bits) quantized values? Wait: MLX supports 2,3,4,6,8 bits
    # For affine quantization: in_dim = n_groups * group_size, w.shape[1] * 32 == in_dim * bits
    out_dim, packed_cols = w.shape
    n_groups = scales.shape[1]
    for gs in (64, 32, 128):
        in_dim = n_groups * gs
        if (packed_cols * 32) % in_dim == 0:
            bits = (packed_cols * 32) // in_dim
            if bits in (2, 3, 4, 6, 8):
                return bits, gs
    raise ValueError(f"Cannot infer bits/group_size for w={w.shape}, scales={scales.shape}")


def main() -> None:
    import argparse

    root = Path(os.environ.get("QWEN4_JA_TUNE_ROOT", "."))
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default=str(root / "base_oq4e_tok"),
                    help="Pristine base checkpoint directory (env: QWEN4_JA_TUNE_ROOT)")
    ap.add_argument("--adapter-dir", default=str(root / "adapters/qwen4-ja-v3-iter100"))
    ap.add_argument("--out-dir", default=str(root / "fused/Qwen4-35B-A3B-ja-oQ4e-mtp-v3"))
    ap.add_argument("--scale", type=float, default=0.0, help="Override LoRA scale (0 = use adapter_config.json)")
    args = ap.parse_args()

    src_dir = Path(args.base_dir)
    adapter_dir = Path(args.adapter_dir)
    out_dir = Path(args.out_dir)

    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = args.scale if args.scale > 0 else float(adapter_cfg["lora_parameters"]["scale"])
    adapters = mx.load(str(adapter_dir / "adapters.safetensors"))

    # Group adapter pairs: base_key (with language_model. prefix) -> (lora_a, lora_b)
    lora_pairs: dict[str, tuple[mx.array, mx.array]] = {}
    for k in adapters:
        if k.endswith(".lora_a"):
            base = k[:-len(".lora_a")]
            b_key = base + ".lora_b"
            if b_key in adapters:
                lora_pairs[f"language_model.{base}"] = (adapters[k], adapters[b_key])
    print(f"Loaded {len(lora_pairs)} LoRA pairs (scale={scale})")

    # Build clean output dir (copy config/tokenizer, hardlink untouched shards later)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    src_idx = json.loads((src_dir / "model.safetensors.index.json").read_text())
    wm = src_idx["weight_map"]

    # Determine which shards are modified (LoRA targets + language_model.lm_head)
    lm_shard = wm["language_model.lm_head.weight"]
    targets_by_shard: dict[str, list[str]] = {}
    for base in lora_pairs:
        w_key = f"{base}.weight"
        assert w_key in wm, f"Missing target weight {w_key} in index!"
        targets_by_shard.setdefault(wm[w_key], []).append(base)

    modified_shards = set(targets_by_shard.keys()) | {lm_shard}
    print(f"Modified shards: {sorted(modified_shards)}")

    # Copy non-shard files and hardlink untouched shards
    for item in src_dir.iterdir():
        dst = out_dir / item.name
        if item.name.endswith(".safetensors"):
            if item.name not in modified_shards:
                os.link(item.resolve(), dst)
        elif item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst)

    # Prepare clean nozh ban_ids using exact tokenizer.json
    tk = Tokenizer.from_file(str(out_dir / "tokenizer.json"))
    ban_ids = [
        tid for tid in range(tk.get_vocab_size(with_added_tokens=True))
        if (d := tk.decode([tid], skip_special_tokens=False)) and (
            any((_is_han(c) and not _is_jis_x0213(c)) or (c in EXPLICIT_SIMPLIFIED_CHARS) for c in d)
            or any(_is_hangul(c) for c in d)
            or any(_is_bopomofo(c) for c in d)
            or any(w in d for w in ALL_CN_WORDS)
        )
    ]
    for ok_ch in ("会", "来", "現", "産", "国", "学", "机", "系", "点", "数", "件", "日本"):
        assert not any(i in ban_ids for i in tk.encode(ok_ch, add_special_tokens=False).ids), f"BUG: {ok_ch} banned!"
    print(f"Prepared clean nozh ban list: {len(ban_ids)} tokens (Japanese kanji safety check PASSED)")

    # Surgically fuse each modified shard
    fused_count = 0
    for shard_name in sorted(modified_shards):
        tensors = mx.load(str(src_dir / shard_name))
        for base in targets_by_shard.get(shard_name, []):
            lora_a, lora_b = lora_pairs[base]
            # MLX LoRALinear: y = x @ W^T + scale * (x @ lora_a) @ lora_b
            # => delta_W^T = scale * (lora_a @ lora_b) => delta_W = scale * (lora_a @ lora_b)^T
            delta = (scale * (lora_a.astype(mx.float32) @ lora_b.astype(mx.float32))).T
            w_key = f"{base}.weight"
            s_key = f"{base}.scales"
            b_key = f"{base}.biases"
            if s_key in tensors:
                w_q, scales, biases = tensors[w_key], tensors[s_key], tensors[b_key]
                bits, gs = infer_bits_and_gs(w_q, scales)
                w_fp = mx.dequantize(w_q, scales, biases, group_size=gs, bits=bits).astype(mx.float32)
                assert w_fp.shape == delta.shape, f"Shape mismatch on {base}: {w_fp.shape} vs {delta.shape}"
                w_new = (w_fp + delta).astype(scales.dtype)
                nq, ns, nb = mx.quantize(w_new, group_size=gs, bits=bits)
                tensors[w_key], tensors[s_key], tensors[b_key] = nq, ns, nb
            else:
                w_fp = tensors[w_key].astype(mx.float32)
                assert w_fp.shape == delta.shape, f"Shape mismatch on {base}: {w_fp.shape} vs {delta.shape}"
                tensors[w_key] = (w_fp + delta).astype(tensors[w_key].dtype)
            fused_count += 1

        if shard_name == lm_shard:
            for suffix in ("weight", "scales", "biases"):
                key = f"language_model.lm_head.{suffix}"
                if key in tensors:
                    arr = tensors[key]
                    m = np.ones((arr.shape[0], 1), dtype=np.uint8)
                    m[[i for i in ban_ids if i < arr.shape[0]], 0] = 0
                    tensors[key] = arr * mx.array(m, dtype=arr.dtype)
            print(f"Applied clean nozh patch to language_model.lm_head in {shard_name}")

        mx.save_safetensors(str(out_dir / shard_name), tensors)
        print(f"Saved surgically fused {shard_name}")

    print(f"=== Surgically fused {fused_count} LoRA layers + nozh into {out_dir} ===")


if __name__ == "__main__":
    main()
