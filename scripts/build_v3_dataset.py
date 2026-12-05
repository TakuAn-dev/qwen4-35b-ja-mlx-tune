#!/usr/bin/env python3
"""build_v3_dataset.py - Build a 1,800+ example ultra-clean Japanese SFT dataset
from open-license Hugging Face datasets + local curated agentic samples.

Every single assistant response is strictly filtered through `eval_leakage.scan_text`
so ZERO simplified Chinese, Hangul, CN function words, or stray English words
enter the training set.
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_leakage import scan_text

ROOT = Path(os.environ.get("QWEN4_JA_TUNE_ROOT", "."))
OUT_DIR = ROOT / "data/sft_v3"


def is_ultra_clean_ja(user_text: str, assistant_text: str) -> bool:
    if not user_text or not assistant_text:
        return False
    u, a = user_text.strip(), assistant_text.strip()
    if len(u) < 5 or len(a) < 40 or len(a) > 2500:
        return False
    # Must actually contain Japanese hiragana/katakana
    if sum(1 for c in a if 0x3040 <= ord(c) <= 0x30FF) < 15:
        return False
    s = scan_text(a, u)
    if s["invalid_empty"] or s["has_zh_leak"] or s["has_en_leak"]:
        return False
    return True


def load_local_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        msgs = obj.get("messages")
        if msgs and len(msgs) >= 2:
            u, a = msgs[0]["content"].strip(), msgs[-1]["content"].strip()
            if is_ultra_clean_ja(u, a):
                rows.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
    return rows


def main() -> None:
    from datasets import load_dataset

    collected: list[dict] = []
    seen: set[str] = set()

    def add_pair(u: str, a: str, repeat: int = 1) -> bool:
        key = u.strip()[:120]
        if key in seen or not is_ultra_clean_ja(u, a):
            return False
        seen.add(key)
        row = {"messages": [{"role": "user", "content": u.strip()}, {"role": "assistant", "content": a.strip()}]}
        for _ in range(repeat):
            collected.append(row)
        return True

    # 1. Local high-value curated agentic & rewritten samples (upweighted 3x)
    local_added = 0
    for fname in ("gemini_agent_ja.jsonl", "rewritten_samples.jsonl", "clean_samples.jsonl"):
        for r in load_local_jsonl(ROOT / "data" / fname):
            if add_pair(r["messages"][0]["content"], r["messages"][1]["content"], repeat=3):
                local_added += 1
    print(f"[local curated] added {local_added} unique pairs (x3 = {local_added*3})")

    # 2. llm-jp/oasst2-33k-ja (high-quality Japanese multi-turn conversations, Apache 2.0)
    try:
        ds = load_dataset("llm-jp/oasst2-33k-ja", split="train")
        n = 0
        for item in ds:
            convs = item.get("conversations") or item.get("messages") or []
            if len(convs) >= 2:
                u = convs[0].get("value") or convs[0].get("content") or ""
                a = convs[1].get("value") or convs[1].get("content") or ""
                if add_pair(u, a):
                    n += 1
                    if n >= 900:
                        break
        print(f"[llm-jp/oasst2-33k-ja] added {n} ultra-clean pairs")
    except Exception as e:
        print(f"[llm-jp/oasst2-33k-ja] skipped: {e}")

    # 3. kunishou/databricks-dolly-15k-ja (clean Japanese Q&A / explanations)
    try:
        ds = load_dataset("kunishou/databricks-dolly-15k-ja", split="train")
        n = 0
        for item in ds:
            inst = (item.get("instruction") or "").strip()
            inp = (item.get("input") or "").strip()
            out = (item.get("output") or "").strip()
            u = f"{inst}\n\n{inp}" if inp else inst
            if add_pair(u, out):
                n += 1
                if n >= 700:
                    break
        print(f"[kunishou/databricks-dolly-15k-ja] added {n} ultra-clean pairs")
    except Exception as e:
        print(f"[kunishou/databricks-dolly-15k-ja] skipped: {e}")

    # 4. ronantakizawa/python-code-instructions-japanese (Japanese coding & explanations)
    try:
        ds = load_dataset("ronantakizawa/python-code-instructions-japanese", split="train")
        n = 0
        for item in ds:
            inst = (item.get("instruction") or item.get("prompt") or "").strip()
            inp = (item.get("input") or "").strip()
            out = (item.get("output") or item.get("completion") or "").strip()
            u = f"{inst}\n\n{inp}" if inp else inst
            if add_pair(u, out):
                n += 1
                if n >= 400:
                    break
        print(f"[python-code-instructions-japanese] added {n} ultra-clean pairs")
    except Exception as e:
        print(f"[python-code-instructions-japanese] skipped: {e}")

    random.Random(42).shuffle(collected)
    n_valid = max(50, min(120, int(len(collected) * 0.05)))
    valid_rows = collected[:n_valid]
    train_rows = collected[n_valid:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train.jsonl", train_rows), ("valid.jsonl", valid_rows), ("test.jsonl", valid_rows)]:
        (OUT_DIR / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
    print(f"=== Built SFT v3 dataset in {OUT_DIR}: train={len(train_rows)}, valid={len(valid_rows)} ===")


if __name__ == "__main__":
    main()
