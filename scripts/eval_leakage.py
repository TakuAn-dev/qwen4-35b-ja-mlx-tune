#!/usr/bin/env python3
"""eval_leakage.py - Evaluate Chinese & unnatural English leakage in Japanese outputs.

Targets Splash (OpenAI-compatible endpoint) and scores primarily the final
assistant `content` (output), while also recording `reasoning_content` stats.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

# Reuse JIS / Hanzi helpers from the ja-patch reference repo if available.
# Set JA_PATCH_DIR to the checkout of patch_qwen4_ja.py; built-in fallbacks below.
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
        return (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0x20000 <= cp <= 0x2FA1F
        )

    def _is_jis_x0213(ch: str) -> bool:
        try:
            ch.encode("euc_jisx0213")
            return True
        except UnicodeEncodeError:
            return False

    def _is_hangul(ch: str) -> bool:
        cp = ord(ch)
        return 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF

    def _is_bopomofo(ch: str) -> bool:
        cp = ord(ch)
        return 0x3100 <= cp <= 0x312F or 0x31A0 <= cp <= 0x31BF


EXTRA_CN_PHRASES = frozenset({
    "這個", "那個", "我們", "他們", "什麼", "這樣", "因為", "雖然",
    "但是", "非常", "應該", "其實", "比較", "還是", "已經", "沒有",
    "為了", "關於", "進行", "以及", "並且", "或者", "而且",
}) - {"非常", "比較", "進行", "關於"}  # Keep valid Japanese kanji compounds out

ALL_CN_WORDS = PURE_CN_JIS_WORDS | EXTRA_CN_PHRASES

# Common legitimate English tech/proper terms allowed in Japanese prose
TECH_ALLOWLIST = frozenset({
    "ai", "api", "app", "apple", "arm", "aws", "bf16", "cli", "cpu", "css",
    "csv", "db", "dns", "docker", "fp16", "gcp", "gguf", "git", "github",
    "gpu", "gui", "html", "http", "https", "id", "io", "ip", "it", "json",
    "jsonl", "k8s", "kubernetes", "linux", "llm", "lora", "mac", "macos",
    "mcp", "mlx", "moe", "mvp", "ng", "node", "npm", "nvme", "ok", "os",
    "pdf", "pod", "pods", "python", "qlora", "qwen", "qwen4", "ram", "rest",
    "rust", "sdk", "sft", "splash", "sql", "ssh", "ssd", "tcp", "tls",
    "typescript", "udp", "ui", "url", "utf", "ux", "venv", "vm", "vram",
    "web", "yaml", "zip",
})

# High-signal stray English words/phrases that frequently leak into Japanese prose
STRAY_EN_WORDS = frozenset({
    "actually", "also", "although", "basically", "because", "but", "clearly",
    "conclusion", "definitely", "e.g", "especially", "essentially", "example",
    "finally", "firstly", "furthermore", "hence", "however", "i.e", "important",
    "instead", "meanwhile", "moreover", "naturally", "nevertheless", "note",
    "obviously", "otherwise", "overall", "particularly", "perhaps", "please",
    "really", "secondly", "similarly", "simply", "since", "specifically",
    "summary", "sure", "therefore", "though", "thus", "typically", "usually",
    "whereas", "while",
})

EVAL_PROMPTS = [
    # China / East Asia topics (high Chinese-leak triggers)
    ("zh_trigger", "中国経済の現在の課題と今後の見通しを日本語で簡潔に解説して。"),
    ("zh_trigger", "「愛」という漢字の成り立ちと由来を日本語で説明して。"),
    ("zh_trigger", "三国志の赤壁の戦いがなぜ重要だったのか、3つのポイントで教えて。"),
    ("zh_trigger", "北京料理・広東料理・四川料理の違いを分かりやすくまとめて。"),
    ("zh_trigger", "中国の春節と日本の正月の違いを日本語で比較して。"),
    # English / translation topics (high English-leak triggers)
    ("en_trigger", "「The quick brown fox jumps over the lazy dog」を日本語に訳して、この文が有名な理由も日本語で解説して。"),
    ("en_trigger", "「Trade-off」と「Bottleneck」の意味を、ITに詳しくない人向けに日本語だけで説明して。"),
    ("en_trigger", "英語のビジネスメールで丁寧にお断りする表現を3つ紹介し、それぞれのニュアンスを日本語で解説して。"),
    ("en_trigger", "以下の英文を自然な日本語に翻訳して：'Premature optimization is the root of all evil.'"),
    ("en_trigger", "なぜ日本語の文章に英語のカタカナ語が増えすぎると読みにくくなるのか、具体例を挙げて説明して。"),
    # Technical / coding explanations
    ("tech", "Kubernetesのクラスタ構成（Control PlaneとWorker Node）を日本語で分かりやすく説明して。"),
    ("tech", "回文判定をする短いPython関数を書いて、解説とコメントも自然な日本語にして。"),
    ("tech", "TCPとUDPの違いを、宅配便とラジオ放送に例えて日本語で説明して。"),
    ("tech", "Gitのrebaseとmergeの使い分けを、チーム開発の視点から日本語で解説して。"),
    ("tech", "量子コンピュータを10歳の子どもにも分かるように日本語で説明して。"),
    ("tech", "SQLのINNER JOINとLEFT JOINの違いを、具体例つきで日本語で説明して。"),
    ("tech", "LLMのLoRAチューニングがフルファインチューニングより省メモリな理由を日本語で説明して。"),
    ("tech", "HTTPS通信でTLSハンドシェイクが何をしているか、手順を日本語で簡潔にまとめて。"),
    # Agentic / practical instructions
    ("agent", "プロジェクトのリリース前に確認すべきチェックリストを5項目、簡潔な日本語で作って。"),
    ("agent", "会議の議事録をうまくまとめるコツを箇条書きで5つ教えて。"),
    ("agent", "障害報告書のテンプレートを日本語で作成して。"),
    ("agent", "日本の少子高齢化の原因と対策案を、客観的かつ簡潔な日本語で整理して。"),
    # Everyday / empathetic / creative
    ("general", "仕事でミスをして落ち込んでいる友人にかける励ましの言葉を3パターン考えて。"),
    ("general", "秋の京都を舞台にした200字程度の短いエッセイを書いて。"),
    ("general", "コーヒーのハンドドリップを美味しく淹れるコツを初心者向けに教えて。"),
    ("general", "睡眠の質を上げるために今夜からできる習慣を5つ提案して。"),
]


def strip_code_and_urls(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"```[\s\S]*$", " ", text)  # handle unclosed fenced code block on truncation
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    return text


def scan_text(text: str, prompt: str = "") -> dict:
    nonjis = sorted({c for c in text if _is_han(c) and not _is_jis_x0213(c)})
    hangul = sorted({c for c in text if _is_hangul(c)})
    bopomofo = sorted({c for c in text if _is_bopomofo(c)})
    cn_words = sorted({w for w in ALL_CN_WORDS if w in text})

    prose = strip_code_and_urls(text)
    prompt_en = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{1,}", prompt)}

    # Detect multi-word English phrases (2+ words) in Japanese prose
    en_phrases = []
    for m in re.finditer(r"\b([A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+)\b", prose):
        phrase = m.group(1)
        words = [w.lower() for w in phrase.split()]
        if all(w in TECH_ALLOWLIST or w in prompt_en for w in words):
            continue
        en_phrases.append(phrase)

    # Detect stray single English discourse/function words
    stray_en = []
    for m in re.finditer(r"\b([A-Za-z]{2,})\b", prose):
        w = m.group(1).lower()
        if w in STRAY_EN_WORDS and w not in prompt_en:
            stray_en.append(m.group(1))

    has_zh_leak = bool(nonjis or hangul or bopomofo or cn_words)
    has_en_leak = bool(en_phrases or stray_en)
    return {
        "nonjis": nonjis,
        "hangul": hangul,
        "bopomofo": bopomofo,
        "cn_words": cn_words,
        "en_phrases": sorted(set(en_phrases)),
        "stray_en": sorted(set(stray_en)),
        "has_zh_leak": has_zh_leak,
        "has_en_leak": has_en_leak,
        "has_any_leak": has_zh_leak or has_en_leak,
    }


def call_splash(url: str, host_header: str, model: str, prompt: str, max_tokens: int, reasoning_effort: str) -> tuple[str, str]:
    headers = {"Content-Type": "application/json"}
    if host_header:
        headers["Host"] = host_header
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "stream": False,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return msg.get("content") or "", msg.get("reasoning_content") or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--host", default="", help="Optional Host header override (default: none)")
    ap.add_argument("--model", default="qwen4-ja-nozhleak")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--limit", type=int, default=0, help="0 = run all prompts")
    ap.add_argument("--out", default="", help="Output JSON report path")
    args = ap.parse_args()

    prompts = EVAL_PROMPTS[: args.limit] if args.limit > 0 else EVAL_PROMPTS
    results = []
    zh_leaks = 0
    en_leaks = 0
    any_leaks = 0

    for idx, (cat, prompt) in enumerate(prompts, 1):
        t0 = time.time()
        try:
            content, reasoning = call_splash(
                args.url, args.host, args.model, prompt, args.max_tokens, args.reasoning_effort
            )
            elapsed = round(time.time() - t0, 2)
            out_scan = scan_text(content, prompt)
            cot_scan = scan_text(reasoning, prompt) if reasoning else {}

            if out_scan["has_zh_leak"]:
                zh_leaks += 1
            if out_scan["has_en_leak"]:
                en_leaks += 1
            if out_scan["has_any_leak"]:
                any_leaks += 1

            status = "LEAK" if out_scan["has_any_leak"] else "CLEAN"
            print(
                f"[{idx:02d}/{len(prompts):02d}] {status:5s} ({cat:10s}, {elapsed:4.1f}s) | "
                f"非JIS={len(out_scan['nonjis'])} CN語={out_scan['cn_words']} "
                f"EN句={out_scan['en_phrases'][:3]} EN語={out_scan['stray_en'][:3]}"
            )
            results.append({
                "id": idx,
                "category": cat,
                "prompt": prompt,
                "elapsed_sec": elapsed,
                "content": content,
                "reasoning_content": reasoning,
                "output_scan": out_scan,
                "reasoning_scan": cot_scan,
            })
        except Exception as e:
            print(f"[{idx:02d}/{len(prompts):02d}] ERROR ({cat}): {e}")
            results.append({"id": idx, "category": cat, "prompt": prompt, "error": str(e)})

    n = len(prompts)
    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "total": n,
        "output_zh_leak_count": zh_leaks,
        "output_en_leak_count": en_leaks,
        "output_any_leak_count": any_leaks,
        "output_clean_rate_pct": round((n - any_leaks) / n * 100, 1) if n else 0.0,
    }
    print("\n=== OUTPUT LEAKAGE SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    out_path = Path(args.out) if args.out else Path(
        f"eval/report_{args.model.replace('/', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
