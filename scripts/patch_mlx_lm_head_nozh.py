#!/usr/bin/env python3
"""patch_mlx_lm_head_nozh.py - Zero banned-token rows of lm_head in an MLX-affine 4bit Qwen4 checkpoint.

Suppression targets (mirrors patch_qwen4_ja.py from the ja-patch reference repo):
  - non-JIS X0213 Hanzi characters (and Bopomofo)
  - Hangul
  - PURE_CN_JIS_WORDS (Chinese-only function words made of JIS-valid kanji)

The source checkpoint is NEVER modified:
  - unchanged files are hardlinked into the output dir
  - the shard containing lm_head is copied, then only the banned rows are zeroed
    (weight packed nibbles, scales row, biases row -> dequantized row is exactly 0.0)

Usage:
    python3 patch_mlx_lm_head_nozh.py --src <fused_model_dir> --dst <output_dir> --dry-run
    python3 patch_mlx_lm_head_nozh.py --src <fused_model_dir> --dst <output_dir>
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

# --- Reuse judgment logic from the reference GGUF patcher (with local fallback) ---
# Set JA_PATCH_DIR to the checkout containing patch_qwen4_ja.py; built-in fallbacks below.
JA_PATCH_DIR = os.environ.get("JA_PATCH_DIR", "")
if JA_PATCH_DIR and os.path.isdir(JA_PATCH_DIR):
    sys.path.insert(0, JA_PATCH_DIR)
try:
    from patch_qwen4_ja import (
        PURE_CN_JIS_WORDS,
        _is_bopomofo,
        _is_han,
        _is_hangul,
        _is_jis_x0213,
    )
except Exception:
    PURE_CN_JIS_WORDS = frozenset({
        "不是", "不行", "也是", "了一", "但是", "只是", "可以",
        "如果", "就是", "并且", "或者", "所以", "是一", "没有",
        "然后", "的一", "而且", "而是", "能够", "那是", "都是",
    })

    def _is_han(ch: str) -> bool:
        cp = ord(ch)
        return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF
                or 0x20000 <= cp <= 0x2FA1F)

    def _is_jis_x0213(ch: str) -> bool:
        try:
            ch.encode("euc_jisx0213")
            return True
        except UnicodeEncodeError:
            return False

    def _is_hangul(ch: str) -> bool:
        cp = ord(ch)
        return (0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF
                or 0x3130 <= cp <= 0x318F)

    def _is_bopomofo(ch: str) -> bool:
        cp = ord(ch)
        return (0x3100 <= cp <= 0x312F or 0x31A0 <= cp <= 0x31BF)


def _gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _token_to_str(tok: str, u2b: dict[str, int]) -> str:
    """Decode a (possibly byte-notation) tokenizer vocab key back to its string."""
    try:
        return bytes(u2b[c] for c in tok).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return tok


def load_id_to_str(tokenizer_path: Path) -> dict[int, str]:
    """Build id -> actual string using the tokenizers library (handles byte notation)."""
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(tokenizer_path))
    inv = {v: k for k, v in tk.get_vocab().items()}
    # tokenizers' get_vocab returns the raw (possibly notation) keys; decode each.
    u2b = _gpt2_byte_decoder()
    id2s: dict[int, str] = {}
    for tid in range(tk.get_vocab_size(with_added_tokens=True)):
        raw = inv.get(tid)
        if raw is None:
            id2s[tid] = ""
        else:
            id2s[tid] = _token_to_str(raw, u2b)
    return id2s


def find_banned_ids(id2s: dict[int, str]) -> tuple[list[int], dict[str, int]]:
    non_jis, hangul, cn_words = [], [], []
    for tid, s in id2s.items():
        if not s:
            continue
        if any((_is_han(c) and not _is_jis_x0213(c)) or _is_bopomofo(c) for c in s):
            non_jis.append(tid)
        elif any(_is_hangul(c) for c in s):
            hangul.append(tid)
        elif s.strip() in PURE_CN_JIS_WORDS:
            cn_words.append(tid)
    banned = sorted(set(non_jis) | set(hangul) | set(cn_words))
    counts = {"non_jis": len(non_jis), "hangul": len(hangul), "cn_words": len(cn_words)}
    return banned, counts


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header, 8 + n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="Source MLX-affine 4bit checkpoint dir")
    ap.add_argument("--dst", type=Path, required=True, help="Output dir (must not exist yet)")
    ap.add_argument("--dry-run", action="store_true", help="Report counts without writing")
    a = ap.parse_args()

    src, dst = a.src, a.dst
    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]

    # Which shard holds lm_head?
    lm_shard_name = None
    for k, v in weight_map.items():
        if k.startswith("lm_head."):
            lm_shard_name = v
            break
    if lm_shard_name is None:
        raise SystemExit("ERROR: no lm_head.* tensors found in weight_map")
    lm_shard = src / lm_shard_name
    print(f"lm_head shard: {lm_shard.name}")

    # Build banned id set from the tokenizer
    id2s = load_id_to_str(src / "tokenizer.json")
    banned, counts = find_banned_ids(id2s)
    print(
        f"banned tokens: {len(banned)} / {len(id2s)} "
        f"(non_jis={counts['non_jis']}, hangul={counts['hangul']}, cn_words={counts['cn_words']})"
    )

    if a.dry_run:
        return 0

    if dst.exists():
        raise SystemExit(f"ERROR: destination already exists: {dst}")

    # 1) Hardlink every unchanged file (small files + shards that don't contain lm_head)
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.name == lm_shard_name:
            continue
        if p.is_file():
            os.link(p, dst / p.name)
    print(f"hardlinked {sum(1 for p in src.iterdir() if p.is_file() and p.name != lm_shard_name)} files")

    # 2) Copy the lm_head shard, then zero the banned rows in the copy
    import shutil

    shutil.copyfile(lm_shard, dst / lm_shard_name)
    print(f"copied {lm_shard_name}")

    header, data_start = read_safetensors_header(dst / lm_shard_name)

    # data_offsets are relative to the start of the data section;
    # per-row stride = (end - start) / shape[0]
    def row_off(name: str, tid: int) -> int:
        info = header[name]
        start, end = info["data_offsets"]
        stride = (end - start) // info["shape"][0]
        return data_start + start + tid * stride

    def row_stride(name: str) -> int:
        info = header[name]
        return (info["data_offsets"][1] - info["data_offsets"][0]) // info["shape"][0]

    zero_w = bytes(row_stride("lm_head.weight"))
    zero_sc = bytes(row_stride("lm_head.scales"))
    zero_bi = bytes(row_stride("lm_head.biases"))

    target = dst / lm_shard_name
    with target.open("r+b") as f:
        for tid in banned:
            f.seek(row_off("lm_head.weight", tid))
            f.write(zero_w)
            f.seek(row_off("lm_head.scales", tid))
            f.write(zero_sc)
            f.seek(row_off("lm_head.biases", tid))
            f.write(zero_bi)
        f.flush()
        os.fsync(f.fileno())

    # 3) Spot-check verification: banned rows are zero, a few normal rows are intact
    with target.open("rb") as f:
        for tid in (banned[0], banned[len(banned) // 2], banned[-1]):
            f.seek(row_off("lm_head.weight", tid))
            if f.read(row_stride("lm_head.weight")) != zero_w:
                raise SystemExit(f"VERIFICATION FAILED: weight row {tid} not zero")
            f.seek(row_off("lm_head.scales", tid))
            if f.read(row_stride("lm_head.scales")) != zero_sc:
                raise SystemExit(f"VERIFICATION FAILED: scales row {tid} not zero")
            f.seek(row_off("lm_head.biases", tid))
            if f.read(row_stride("lm_head.biases")) != zero_bi:
                raise SystemExit(f"VERIFICATION FAILED: biases row {tid} not zero")
        # a non-banned row (e.g. token id 10) must be untouched
        f.seek(row_off("lm_head.weight", 10))
        sample = f.read(row_stride("lm_head.weight"))
        if sample == zero_w:
            raise SystemExit("VERIFICATION FAILED: non-banned row 10 is all-zero (suspicious)")
    print(f"done: {target} ({target.stat().st_size / 1024**2:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())