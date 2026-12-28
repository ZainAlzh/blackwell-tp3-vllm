#!/usr/bin/env python3
"""Quality + speed probe for one live endpoint. Thinking default stays high."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:8001/v1"
DEFAULT_MODEL = "glm-5.3-flash"

GSM8K = [
    (
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
        72,
    ),
    (
        "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?",
        10,
    ),
    (
        "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?",
        5,
    ),
    (
        "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read?",
        42,
    ),
    (
        "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?",
        624,
    ),
]


def chat(body: dict, *, base_url: str, model: str, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, **body}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    ch = (data.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    return {
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
        "tool_calls": msg.get("tool_calls") or [],
        "usage": data.get("usage") or {},
    }


def stream_speed(*, base_url: str, model: str, timeout: int = 60) -> dict:
    body = {
        "messages": [{"role": "user", "content": "Count from 1 to 80 as digits separated by spaces. No other text."}],
        "max_tokens": 128,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, **body}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    usage: dict | None = None
    text: list[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                d = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if d.get("usage"):
                usage = d["usage"]
            piece = ((d.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(piece)
    elapsed = time.perf_counter() - t0
    ct = int((usage or {}).get("completion_tokens") or 0)
    decode_s = (elapsed - ttft) if ttft is not None else None
    decode_tps = (
        round((ct - 1) / decode_s, 2)
        if ct > 1 and decode_s is not None and decode_s > 0
        else None
    )
    wall_tps = round(ct / elapsed, 2) if ct > 0 and elapsed > 0 else None
    return {
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": ct,
        "decode_tok_per_s": decode_tps,
        "wall_tok_per_s": wall_tps,
        "preview": "".join(text)[:160],
    }


def last_num(text: str) -> int | None:
    """Extract the final numeric answer, honoring `####` and normalizing `$10.00` -> 10."""
    target = text.split("####")[-1] if "####" in text else text
    matches = re.findall(r"-?\d+(?:\.\d+)?", target.replace(",", ""))
    if not matches:
        return None
    raw = matches[-1]
    if "." in raw:
        val = float(raw)
        return int(val) if val.is_integer() else int(round(val))
    return int(raw)


def load_report(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "trials": []}


def save_trial(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = load_report(path)
    data["trials"].append(row)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_probe(*, label: str, base_url: str, model: str) -> dict:
    parser = chat(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Think briefly, then put ONLY this sentence in the final answer: The capital of France is Paris.",
                }
            ],
            "max_tokens": 256,
            "temperature": 0,
        },
        base_url=base_url,
        model=model,
        timeout=90,
    )
    tool = chat(
        {
            "messages": [{"role": "user", "content": "What is the weather in Boston right now? You must call the get_weather tool."}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "max_tokens": 128,
            "temperature": 0,
        },
        base_url=base_url,
        model=model,
        timeout=90,
    )
    names = [(c.get("function") or {}).get("name") for c in (tool.get("tool_calls") or [])]
    args_blob = " ".join((c.get("function") or {}).get("arguments") or "" for c in (tool.get("tool_calls") or [])).lower()
    gsm = []
    for q, ans in GSM8K:
        r = chat(
            {
                "messages": [{"role": "user", "content": q + " Put the final numeric answer after ####."}],
                "max_tokens": 256,
                "temperature": 0,
            },
            base_url=base_url,
            model=model,
            timeout=240,
        )
        text = (r.get("content") or "").strip()
        got = last_num(text)
        gsm.append({"expect": ans, "got": got, "ok": got == ans})
    speed = stream_speed(base_url=base_url, model=model)
    parser_ok = bool(parser.get("reasoning") and "paris" in (parser.get("content") or "").lower())
    tool_ok = "get_weather" in names and "boston" in args_blob
    gsm_ok = all(g["ok"] for g in gsm)
    return {
        "label": label,
        "boot_ok": True,
        "parser_ok": parser_ok,
        "tool_ok": tool_ok,
        "gsm8k": f"{sum(1 for g in gsm if g['ok'])}/5",
        "gsm_ok": gsm_ok,
        "quality_ok": parser_ok and tool_ok and gsm_ok,
        "has_reasoning": bool(parser.get("reasoning")),
        "parser_content": (parser.get("content") or "")[:120],
        "speed": speed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Quality + single-stream decode speed probe for vLLM OpenAI endpoints.")
    ap.add_argument("--label", default="run", help="Trial label recorded in the JSON output (default: run)")
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", DEFAULT_BASE_URL), help="OpenAI-compatible base URL")
    ap.add_argument("--model", default=os.environ.get("MODEL", DEFAULT_MODEL), help="Served model name")
    ap.add_argument("--out", default=os.environ.get("BENCH_OUT", ""), help="Optional JSON file to append the trial result into")
    ap.add_argument("--fail", default="", help="Record a boot/startup failure without calling the endpoint")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if quality_ok is false")
    args = ap.parse_args(argv)

    out_path = Path(args.out) if args.out else None

    if args.fail:
        row = {"label": args.label, "boot_ok": False, "fail": args.fail[:400], "quality_ok": False}
    else:
        try:
            row = run_probe(label=args.label, base_url=args.base_url, model=args.model)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            print(f"probe error: {exc}", file=sys.stderr)
            return 1

    if out_path is not None:
        save_trial(out_path, row)
    print(json.dumps(row, ensure_ascii=False))
    if args.strict and not row.get("quality_ok"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
