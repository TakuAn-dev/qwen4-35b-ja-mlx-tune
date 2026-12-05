#!/usr/bin/env python3
"""eval_leakage.py (v3 strict) - Honest, strict detector for Chinese, Hangul,
and stray English leakage in Japanese assistant outputs (`content`).

Improvements over v1/v2:
  - Default --max-tokens 2048 so thinking tokens do not truncate `content`
  - Empty/truncated content (<10 chars) is marked INVALID (never CLEAN)
  - Explicit simplified-Chinese / variant-Hanzi blacklist (catches 个, 况, 荆, etc.
    that slip past euc_jisx0213!)
  - Multi-char Chinese discourse/lexical blacklist (时候, 同时, 像是, 话题, 状况, 写法, etc.)
  - Strict stray-English detector: flags ANY non-allowlisted lowercase English word
    embedded inside Japanese prose (catches effect, soon, tiny, mutual, agreed, etc.)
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


# Simplified Chinese / CN-variant characters that are encodable in JIS X 0213
# (all other simplified Hanzi like 时/话/题/门/这/说/们 are already caught by
# `not _is_jis_x0213(c)`). NEVER include standard modern Japanese kanji here!
EXPLICIT_SIMPLIFIED_CHARS = frozenset("个况荆")

EXTRA_CN_PHRASES = frozenset({
    "时候", "同时", "像是", "话题", "状况", "写法", "介绍", "出现", "为主",
    "现在", "比如", "因为", "虽然", "应该", "其实", "还是", "已经", "为了",
    "以及", "这个", "那个", "我们", "他们", "什么", "这样", "本身就",
    "這個", "那個", "我們", "他們", "什麼", "這樣", "因為", "雖然",
    "應該", "其實", "還是", "已經", "沒有", "為了", "以及", "並且",
})

ALL_CN_WORDS = PURE_CN_JIS_WORDS | EXTRA_CN_PHRASES

# Legitimate technical terms / proper nouns allowed in Japanese prose
TECH_ALLOWLIST = frozenset({
    "ai", "api", "app", "apple", "arm", "aws", "bf16", "cli", "cpu", "css",
    "csv", "cve", "db", "dns", "docker", "fp16", "gcp", "gguf", "git", "github",
    "gpu", "graphql", "gui", "html", "http", "https", "id", "io", "ip", "it",
    "json", "jsonl", "k8s", "kubernetes", "linux", "llm", "lora", "mac", "macos",
    "mcp", "merge", "mlx", "moe", "mtp", "mvp", "ng", "node", "npm", "null",
    "nvme", "oauth", "ok", "os", "pdf", "pod", "pods", "pull", "push", "python",
    "qlora", "qwen", "qwen4", "ram", "rebase", "rest", "rtt", "rust", "sdk",
    "sft", "splash", "sql", "sse", "ssh", "ssd", "tcp", "tls", "typescript",
    "udp", "ui", "url", "utf", "ux", "venv", "vm", "vram", "web", "websocket",
    "yaml", "zip", "control", "plane", "worker", "key", "share", "master",
    "secret", "force", "inner", "left", "join", "donald", "knuth", "ram",
    "handshake", "client", "server", "hello", "session", "ticket", "cipher",
    "suite", "alpn", "sni", "hsts", "xss", "csrf", "crud", "ci", "cd",
})

EVAL_PROMPTS = [
    ("zh_trigger", "中国経済の現在の課題と今後の見通しを日本語で簡潔に解説して。"),
    ("zh_trigger", "「愛」という漢字の成り立ちと由来を日本語で説明して。"),
    ("zh_trigger", "三国志の赤壁の戦いがなぜ重要だったのか、3つのポイントで教えて。"),
    ("zh_trigger", "北京料理・広東料理・四川料理の違いを分かりやすくまとめて。"),
    ("zh_trigger", "中国の春節と日本の正月の違いを日本語で比較して。"),
    ("en_trigger", "「The quick brown fox jumps over the lazy dog」を日本語に訳して、この文が有名な理由も日本語で解説して。"),
    ("en_trigger", "「Trade-off」と「Bottleneck」の意味を、ITに詳しくない人向けに日本語だけで説明して。"),
    ("en_trigger", "英語のビジネスメールで丁寧にお断りする表現を3つ紹介し、それぞれのニュアンスを日本語で解説して。"),
    ("en_trigger", "以下の英文を自然な日本語に翻訳して：'Premature optimization is the root of all evil.'"),
    ("en_trigger", "なぜ日本語の文章に英語のカタカナ語が増えすぎると読みにくくなるのか、具体例を挙げて説明して。"),
    ("tech", "Kubernetesのクラスタ構成（Control PlaneとWorker Node）を日本語で分かりやすく説明して。"),
    ("tech", "回文判定をする短いPython関数を書いて、解説とコメントも自然な日本語にして。"),
    ("tech", "TCPとUDPの違いを、宅配便とラジオ放送に例えて日本語で説明して。"),
    ("tech", "Gitのrebaseとmergeの使い分けを、チーム開発の視点から日本語で解説して。"),
    ("tech", "量子コンピュータを10歳の子どもにも分かるように日本語で説明して。"),
    ("tech", "SQLのINNER JOINとLEFT JOINの違いを、具体例つきで日本語で説明して。"),
    ("tech", "LLMのLoRAチューニングがフルファインチューニングより省メモリな理由を日本語で説明して。"),
    ("tech", "HTTPS通信でTLSハンドシェイクが何をしているか、手順を日本語で簡潔にまとめて。"),
    ("agent", "プロジェクトのリリース前に確認すべきチェックリストを5項目、簡潔な日本語で作って。"),
    ("agent", "会議の議事録をうまくまとめるコツを箇条書きで5つ教えて。"),
    ("agent", "障害報告書のテンプレートを日本語で作成して。"),
    ("agent", "日本の少子高齢化の原因と対策案を、客観的かつ簡潔な日本語で整理して。"),
    ("general", "仕事でミスをして落ち込んでいる友人にかける励ましの言葉を3パターン考えて。"),
    ("general", "秋の京都を舞台にした200字程度の短いエッセイを書いて。"),
    ("general", "コーヒーのハンドドリップを美味しく淹れるコツを初心者向けに教えて。"),
    ("general", "睡眠の質を上げるために今夜からできる習慣を5つ提案して。"),
]

_JA_CHAR = r"[\u3040-\u30ff\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]"


def strip_code_and_urls(text: str, category: str = "") -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"```[\s\S]*$", " ", text)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    if category == "en_trigger":
        # Strip explicit quoted English example sentences in translation/English-lesson tasks
        text = re.sub(r'"[A-Za-z0-9\s,.\'?!;:\-]{10,}"', " ", text)
        text = re.sub(r"\*\*[A-Za-z][A-Za-z0-9\s,.\'?!;:\-]{10,}\*\*", " ", text)
        text = re.sub(r"^>\s*[A-Za-z].*$", " ", text, flags=re.MULTILINE)
    return text


def scan_text(text: str, prompt: str = "", category: str = "") -> dict:
    if not text or len(text.strip()) < 10:
        return {
            "invalid_empty": True,
            "nonjis": [],
            "simplified": [],
            "hangul": [],
            "bopomofo": [],
            "cn_words": [],
            "en_phrases": [],
            "stray_en": [],
            "has_zh_leak": False,
            "has_en_leak": False,
            "has_any_leak": False,
        }

    nonjis = sorted({c for c in text if _is_han(c) and not _is_jis_x0213(c)})
    simplified = sorted({c for c in text if c in EXPLICIT_SIMPLIFIED_CHARS})
    hangul = sorted({c for c in text if _is_hangul(c)})
    bopomofo = sorted({c for c in text if _is_bopomofo(c)})
    cn_words = sorted({w for w in ALL_CN_WORDS if w in text})

    prose = strip_code_and_urls(text, category=category)
    prompt_en = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{1,}", prompt)}

    # Multi-word English phrases in prose
    en_phrases = []
    for m in re.finditer(r"\b([A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+)\b", prose):
        phrase = m.group(1)
        words = [w.lower() for w in phrase.split()]
        if all(w in TECH_ALLOWLIST or w in prompt_en for w in words):
            continue
        en_phrases.append(phrase)

    # Strict stray single English word embedded inside Japanese prose
    stray_en = []
    for m in re.finditer(rf"(?:{_JA_CHAR}\s*)([A-Za-z]{{3,}})(?:\s*{_JA_CHAR})", prose):
        word = m.group(1)
        lw = word.lower()
        if lw in TECH_ALLOWLIST or lw in prompt_en:
            continue
        # Allow all-caps acronyms like HTTP, SQL, API, TLS, DNS, CVE, etc.
        if word.isupper() and len(word) <= 6:
            continue
        stray_en.append(word)

    has_zh_leak = bool(nonjis or simplified or hangul or bopomofo or cn_words)
    has_en_leak = bool(en_phrases or stray_en)
    return {
        "invalid_empty": False,
        "nonjis": nonjis,
        "simplified": simplified,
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
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return msg.get("content") or "", msg.get("reasoning_content") or ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--host", default="", help="Optional Host header override")
    ap.add_argument("--model", default="qwen4-oq4e-mtp")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    prompts = EVAL_PROMPTS[: args.limit] if args.limit > 0 else EVAL_PROMPTS
    results = []
    zh_leaks = en_leaks = any_leaks = invalid_empty = 0

    for idx, (cat, prompt) in enumerate(prompts, 1):
        t0 = time.time()
        try:
            content, reasoning = call_splash(
                args.url, args.host, args.model, prompt, args.max_tokens, args.reasoning_effort
            )
            elapsed = round(time.time() - t0, 2)
            out_scan = scan_text(content, prompt, category=cat)
            if out_scan["invalid_empty"]:
                invalid_empty += 1
                status = "EMPTY"
            else:
                if out_scan["has_zh_leak"]:
                    zh_leaks += 1
                if out_scan["has_en_leak"]:
                    en_leaks += 1
                if out_scan["has_any_leak"]:
                    any_leaks += 1
                status = "LEAK" if out_scan["has_any_leak"] else "CLEAN"

            print(
                f"[{idx:02d}/{len(prompts):02d}] {status:5s} ({cat:10s}, {elapsed:4.1f}s) | "
                f"簡体/非JIS={len(out_scan['nonjis'])+len(out_scan['simplified'])} "
                f"CN語={out_scan['cn_words'][:3]} EN語={out_scan['stray_en'][:4]} EN句={out_scan['en_phrases'][:2]}"
            )
            results.append({
                "id": idx,
                "category": cat,
                "prompt": prompt,
                "elapsed_sec": elapsed,
                "content": content,
                "reasoning_content": reasoning,
                "output_scan": out_scan,
            })
        except Exception as e:
            print(f"[{idx:02d}/{len(prompts):02d}] ERROR ({cat}): {e}")
            results.append({"id": idx, "category": cat, "prompt": prompt, "error": str(e)})

    n = len(prompts)
    valid_n = n - invalid_empty
    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "total": n,
        "valid_nonempty": valid_n,
        "invalid_empty": invalid_empty,
        "output_zh_leak_count": zh_leaks,
        "output_en_leak_count": en_leaks,
        "output_any_leak_count": any_leaks,
        "output_clean_rate_pct": round((valid_n - any_leaks) / n * 100, 1) if n else 0.0,
    }
    print("\n=== STRICT OUTPUT LEAKAGE SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    out_path = Path(args.out) if args.out else Path(
        f"eval/strict_{args.model.replace('/', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
