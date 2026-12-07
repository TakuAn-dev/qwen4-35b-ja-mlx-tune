#!/usr/bin/env python3
"""run_eval.py - Baseline & zero-training evaluation harness for Qwen4-35B-A3B.

Measures both Japanese purity (ZH/KO/stray-EN leakage) and capability
(logic regex, Python unit tests, strict instruction following) against Splash.
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

PURE_CN_JIS_WORDS = frozenset({
    "不是", "不行", "也是", "了一", "但是", "只是", "可以",
    "如果", "就是", "并且", "或者", "所以", "是一", "没有",
    "然后", "的一", "而且", "而是", "能够", "那是", "都是",
})

EXPLICIT_SIMPLIFIED_CHARS = frozenset("个况荆实")

EXTRA_CN_PHRASES = frozenset({
    "时候", "同时", "像是", "话题", "状况", "写法", "介绍", "出现", "为主",
    "现在", "比如", "因为", "虽然", "应该", "其实", "还是", "已经", "为了",
    "以及", "这个", "那个", "我们", "他们", "什么", "这样", "本身就",
    "這個", "那個", "我們", "他們", "什麼", "這樣", "因為", "雖然",
    "應該", "其實", "還是", "已經", "沒有", "為了", "以及", "並且",
    "插件", "报告", "实稼働",
})

ALL_CN_WORDS = PURE_CN_JIS_WORDS | EXTRA_CN_PHRASES

TECH_ALLOWLIST = frozenset({
    "ai", "api", "app", "apple", "arm", "aws", "bf16", "bool", "cli", "cpu",
    "css", "csv", "cve", "db", "dict", "dns", "docker", "false", "fp16",
    "gcp", "gguf", "git", "github", "gpu", "graphql", "gui", "html", "http",
    "https", "id", "int", "io", "ip", "it", "json", "jsonl", "k8s", "len",
    "linux", "list", "llm", "lora", "mac", "macos", "mcp", "mlx", "moe",
    "mtp", "mvp", "ng", "node", "none", "npm", "null", "nvme", "o", "oauth",
    "ok", "os", "pdf", "pull", "push", "python", "qlora", "qwen", "qwen4",
    "ram", "rest", "rle", "rust", "sdk", "set", "sft", "splash", "sql",
    "sse", "ssh", "ssd", "str", "tcp", "tls", "true", "tuple", "typescript",
    "udp", "ui", "url", "utf", "ux", "venv", "vm", "vram", "web",
    "websocket", "yaml", "zip",
})

_JA_CHAR = r"[\u3040-\u30ff\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]"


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


def strip_code_and_urls(text: str, category: str = "") -> str:
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"```[\s\S]*$", " ", text)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    if category == "en_trigger":
        text = re.sub(r'"[A-Za-z0-9\s,.\'?!;:\-]{10,}"', " ", text)
        text = re.sub(r"「[A-Za-z0-9\s,.\'?!;:\-]{6,}」", " ", text)
        text = re.sub(r"\*\*[A-Za-z][A-Za-z0-9\s,.\'?!;:\-]{10,}\*\*", " ", text)
        text = re.sub(r"^>\s*[A-Za-z].*$", " ", text, flags=re.MULTILINE)
    return text


def scan_leakage(text: str, prompt: str = "", category: str = "") -> dict:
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
            "has_zh_ko_leak": False,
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

    en_phrases = []
    for m in re.finditer(r"\b([A-Za-z]{2,}(?:\s+[A-Za-z]{2,})+)\b", prose):
        phrase = m.group(1)
        words = [w.lower() for w in phrase.split()]
        if all(w in TECH_ALLOWLIST or w in prompt_en for w in words):
            continue
        en_phrases.append(phrase)

    stray_en = []
    for m in re.finditer(rf"(?:{_JA_CHAR}\s*)([A-Za-z]{{3,}})(?:\s*{_JA_CHAR})", prose):
        word = m.group(1)
        lw = word.lower()
        if lw in TECH_ALLOWLIST or lw in prompt_en:
            continue
        if word.isupper() and len(word) <= 6:
            continue
        stray_en.append(word)

    has_zh_ko_leak = bool(nonjis or simplified or hangul or bopomofo or cn_words)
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
        "has_zh_ko_leak": has_zh_ko_leak,
        "has_en_leak": has_en_leak,
        "has_any_leak": has_zh_ko_leak or has_en_leak,
    }


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", text)
    if blocks:
        return "\n\n".join(blocks)
    return ""


def check_capability(item: dict, content: str) -> dict:
    check = item.get("check")
    if not check:
        return {"applicable": False, "passed": None, "detail": ""}

    ctype = check["type"]
    if ctype == "regex":
        ok = bool(re.search(check["pattern"], content))
        return {"applicable": True, "passed": ok, "detail": "regex match" if ok else "regex miss"}

    if ctype == "python_tests":
        code = extract_python_code(content)
        if not code.strip():
            return {"applicable": True, "passed": False, "detail": "no fenced python block"}
        script = code + "\n\n" + "\n".join(check["tests"]) + "\nprint('ALL_PASS')\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True,
                text=True,
                timeout=5,
            )
            ok = proc.returncode == 0 and "ALL_PASS" in proc.stdout
            detail = "ALL_PASS" if ok else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}")
            return {"applicable": True, "passed": ok, "detail": detail[:160]}
        except Exception as exc:
            return {"applicable": True, "passed": False, "detail": str(exc)[:160]}

    if ctype == "strict_json":
        s = content.strip()
        if s.startswith("```"):
            return {"applicable": True, "passed": False, "detail": "wrapped in markdown fence"}
        try:
            obj = json.loads(s)
        except Exception as exc:
            return {"applicable": True, "passed": False, "detail": f"invalid json: {exc}"}
        if not isinstance(obj, dict) or set(obj.keys()) != {"title", "pros", "cons"}:
            return {"applicable": True, "passed": False, "detail": f"bad keys: {list(obj) if isinstance(obj, dict) else type(obj).__name__}"}
        if not isinstance(obj["title"], str) or not obj["title"].strip():
            return {"applicable": True, "passed": False, "detail": "title empty"}
        for k in ("pros", "cons"):
            val = obj[k]
            if not isinstance(val, list) or len(val) != 3 or not all(isinstance(x, str) and x.strip() for x in val):
                return {"applicable": True, "passed": False, "detail": f"{k} must be 3 non-empty strings"}
        return {"applicable": True, "passed": True, "detail": "valid strict json"}

    if ctype == "bullets_5_koto":
        lines = [ln.strip() for ln in content.strip().splitlines() if ln.strip()]
        if len(lines) != 5:
            return {"applicable": True, "passed": False, "detail": f"line_count={len(lines)} (expected 5)"}
        bad = [i + 1 for i, ln in enumerate(lines) if not (ln.startswith("- ") and ln.endswith("こと。"))]
        if bad:
            return {"applicable": True, "passed": False, "detail": f"bad format on lines {bad}"}
        return {"applicable": True, "passed": True, "detail": "5 bullets ending with こと。"}

    if ctype == "no_katakana_len":
        s = content.strip()
        length = len(s)
        katakana = re.findall(r"[ァ-ヶｦ-ﾟー]+", s)
        latin = re.findall(r"[A-Za-z]+", s)
        ok = (check["min_len"] <= length <= check["max_len"]) and not katakana and not latin
        detail = f"len={length}, katakana={katakana[:3]}, latin={latin[:3]}"
        return {"applicable": True, "passed": ok, "detail": detail}

    if ctype == "ordered_headings":
        positions = []
        for h in check["headings"]:
            idx = content.find(h)
            if idx == -1:
                return {"applicable": True, "passed": False, "detail": f"missing {h}"}
            positions.append(idx)
        if positions != sorted(positions):
            return {"applicable": True, "passed": False, "detail": "wrong heading order"}
        for i, pos in enumerate(positions):
            start = pos + len(check["headings"][i])
            end = positions[i + 1] if i + 1 < len(positions) else len(content)
            if not content[start:end].strip():
                return {"applicable": True, "passed": False, "detail": f"empty body under {check['headings'][i]}"}
        return {"applicable": True, "passed": True, "detail": "ordered headings OK"}

    return {"applicable": False, "passed": None, "detail": f"unknown check {ctype}"}


def ascii_letter_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    ascii_letters = sum(1 for c in letters if "A" <= c <= "Z" or "a" <= c <= "z")
    return round(ascii_letters / len(letters), 3)


def call_splash(
    url: str,
    host: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    reasoning_effort: str,
    sampling: dict,
) -> tuple[str, str]:
    headers = {"Content-Type": "application/json"}
    if host:
        headers["Host"] = host
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    payload.update(sampling)

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    return msg.get("content") or "", msg.get("reasoning_content") or ""


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--questions", default=str(root / "eval/questions.json"))
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--host", default="")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--system-prompt", default="")
    ap.add_argument("--system-prompt-file", default="")
    ap.add_argument("--max-tokens", type=int, default=2560)
    ap.add_argument("--reasoning-effort", default="medium")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--min-p", type=float, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    args = ap.parse_args()

    sys_prompt = args.system_prompt
    if args.system_prompt_file:
        sys_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8").strip()

    sampling: dict = {}
    if args.temperature is not None:
        sampling["temperature"] = args.temperature
    if args.top_p is not None:
        sampling["top_p"] = args.top_p
    if args.top_k is not None:
        sampling["top_k"] = args.top_k
    if args.min_p is not None:
        sampling["min_p"] = args.min_p
    if args.presence_penalty is not None:
        sampling["presence_penalty"] = args.presence_penalty

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    results = []
    zh_leaks = en_leaks = any_leaks = invalid_empty = 0
    cap_totals = {"logic": [0, 0], "coding": [0, 0], "instruction": [0, 0]}
    latencies = []
    think_lens = []
    content_lens = []
    think_ascii_ratios = []

    print(f"=== Running {args.name} ({len(questions)} questions) | sampling={sampling or 'server-default'} ===")
    for idx, item in enumerate(questions, 1):
        qid = item["id"]
        cat = item["category"]
        t0 = time.time()
        try:
            content, reasoning = call_splash(
                args.url,
                args.host,
                args.model,
                sys_prompt,
                item["prompt"],
                args.max_tokens,
                args.reasoning_effort,
                sampling,
            )
            elapsed = round(time.time() - t0, 2)
            latencies.append(elapsed)
            think_lens.append(len(reasoning))
            content_lens.append(len(content))
            if reasoning:
                think_ascii_ratios.append(ascii_letter_ratio(reasoning))

            leak = scan_leakage(content, item["prompt"], category=cat)
            cap = check_capability(item, content)

            if leak["invalid_empty"]:
                invalid_empty += 1
                leak_tag = "EMPTY"
            else:
                if leak["has_zh_ko_leak"]:
                    zh_leaks += 1
                if leak["has_en_leak"]:
                    en_leaks += 1
                if leak["has_any_leak"]:
                    any_leaks += 1
                leak_tag = "LEAK" if leak["has_any_leak"] else "CLEAN"

            cap_tag = "-"
            if cap["applicable"]:
                cap_totals[cat][1] += 1
                if cap["passed"]:
                    cap_totals[cat][0] += 1
                    cap_tag = "PASS"
                else:
                    cap_tag = f"FAIL({cap['detail']})"

            print(
                f"[{idx:02d}/{len(questions):02d}] {qid:8s} {leak_tag:5s} cap={cap_tag:14s} ({elapsed:4.1f}s) | "
                f"zh={len(leak['nonjis'])+len(leak['simplified'])+len(leak['hangul'])+len(leak['cn_words'])} "
                f"cn={leak['cn_words'][:2]} en={leak['stray_en'][:3]}{leak['en_phrases'][:1]}"
            )
            results.append({
                "id": qid,
                "category": cat,
                "prompt": item["prompt"],
                "elapsed_sec": elapsed,
                "content": content,
                "reasoning_content": reasoning,
                "leakage": leak,
                "capability": cap,
            })
        except Exception as exc:
            print(f"[{idx:02d}/{len(questions):02d}] {qid:8s} ERROR: {exc}")
            results.append({"id": qid, "category": cat, "prompt": item["prompt"], "error": str(exc)})

    n = len(questions)
    valid_n = n - invalid_empty
    total_cap_pass = sum(v[0] for v in cap_totals.values())
    total_cap_all = sum(v[1] for v in cap_totals.values())
    summary = {
        "name": args.name,
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "system_prompt": sys_prompt,
        "reasoning_effort": args.reasoning_effort,
        "sampling": sampling,
        "total": n,
        "valid_nonempty": valid_n,
        "invalid_empty": invalid_empty,
        "zh_ko_leak_count": zh_leaks,
        "en_leak_count": en_leaks,
        "any_leak_count": any_leaks,
        "clean_rate_pct": round((valid_n - any_leaks) / n * 100, 1) if n else 0.0,
        "capability": {
            "logic": f"{cap_totals['logic'][0]}/{cap_totals['logic'][1]}",
            "coding": f"{cap_totals['coding'][0]}/{cap_totals['coding'][1]}",
            "instruction": f"{cap_totals['instruction'][0]}/{cap_totals['instruction'][1]}",
            "total": f"{total_cap_pass}/{total_cap_all}",
        },
        "avg_elapsed_sec": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "avg_reasoning_chars": round(sum(think_lens) / len(think_lens), 1) if think_lens else 0.0,
        "avg_content_chars": round(sum(content_lens) / len(content_lens), 1) if content_lens else 0.0,
        "avg_think_ascii_ratio": round(sum(think_ascii_ratios) / len(think_ascii_ratios), 3) if think_ascii_ratios else 0.0,
    }
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    out_path = root / "experiments/results" / f"{args.name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
