#!/usr/bin/env python3
"""build_sft_dataset.py - Merge clean & rewritten JSONL files into mlx-lm train/valid/test splits.

Output format matches mlx-lm `chat` dataset schema:
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_messages(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        msgs = obj.get("messages")
        if not msgs or len(msgs) < 2:
            continue
        # Ensure clean 2-turn (or multi-turn) structure without extra metadata keys
        clean_msgs = [{"role": m["role"], "content": m["content"].strip()} for m in msgs if m.get("content")]
        if len(clean_msgs) >= 2 and clean_msgs[-1]["role"] == "assistant":
            rows.append({"messages": clean_msgs})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="Input JSONL files (clean + rewritten)")
    ap.add_argument("--out-dir", default="data/sft")
    ap.add_argument("--valid-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    all_rows: list[dict] = []
    seen_prompts: set[str] = set()
    for p in args.inputs:
        for row in load_messages(Path(p)):
            key = row["messages"][0]["content"]
            if key in seen_prompts:
                continue
            seen_prompts.add(key)
            all_rows.append(row)

    random.Random(args.seed).shuffle(all_rows)
    n_valid = max(1, int(len(all_rows) * args.valid_ratio)) if len(all_rows) >= 10 else max(1, len(all_rows) // 5)
    valid_rows = all_rows[:n_valid]
    train_rows = all_rows[n_valid:]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train.jsonl", train_rows), ("valid.jsonl", valid_rows), ("test.jsonl", valid_rows)]:
        (out_dir / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
    print(f"Built SFT dataset in {out_dir}: train={len(train_rows)}, valid={len(valid_rows)}")


if __name__ == "__main__":
    main()
