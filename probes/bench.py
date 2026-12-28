#!/usr/bin/env python3
"""Quality + speed probe for one live endpoint. Thinking default stays high."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = "http://127.0.0.1:8001/v1"
DEFAULT_MODEL = "glm-5.3-flash"
DEFAULT_LONG_CONTEXT_WORDS = 3200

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


def build_counting_prompt() -> dict:
    """Deterministic counting smoke probe (inflates speculative draft acceptance)."""
    return {
        "name": "counting_smoke",
        "category": "synthetic_counting",
        "description": "128-token deterministic integer count stream (thinking off)",
        "body": {
            "messages": [
                {
                    "role": "user",
                    "content": "Count from 1 to 80 as digits separated by spaces. No other text.",
                }
            ],
            "max_tokens": 128,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
    }


def build_code_generation_prompt() -> dict:
    """Non-counting Python code generation workload (512 tokens, thinking off)."""
    return {
        "name": "code_generation",
        "category": "code",
        "description": "512-token Python implementation with edge cases and unit checks",
        "body": {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a self-contained Python 3.12 module implementing a thread-safe TTL LRU cache "
                        "with O(1) get/put/evict using only the standard library. Include type annotations, "
                        "monotonic clock injection for deterministic testing, a stats() snapshot returning "
                        "hits/misses/evictions, and three concise assert-based self-tests. Output code and "
                        "brief comments only."
                    ),
                }
            ],
            "max_tokens": 512,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
    }


def build_math_reasoning_prompt() -> dict:
    """Non-counting multi-step math reasoning workload (512 tokens, thinking on)."""
    return {
        "name": "math_reasoning",
        "category": "reasoning",
        "description": "512-token multi-step combinatorics and recurrence reasoning (thinking on)",
        "body": {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "A distributed inference cluster has 6 independent workers. In each round, a router "
                        "assigns 3 distinct tasks (A, B, C) such that no worker receives more than one task, "
                        "and worker 1 cannot run task C. After 2 independent rounds, what is the probability "
                        "that worker 1 was assigned at least one task across the two rounds? Show every "
                        "combinatorial step cleanly and give the exact reduced fraction after ####."
                    ),
                }
            ],
            "max_tokens": 512,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True},
        },
    }


def build_structured_json_prompt() -> dict:
    """Non-counting strict JSON generation workload (512 tokens, thinking off)."""
    return {
        "name": "structured_json",
        "category": "structured_output",
        "description": "512-token strict JSON telemetry report (thinking off)",
        "body": {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return ONLY a single valid JSON object (no markdown fences, no commentary) describing "
                        "a 6-stage GPU inference deployment checklist. Required top-level keys: "
                        '"schema_version" (int 1), "service" (string), "stages" (array of 6 objects each with '
                        '"id", "name", "owner_role", "timeout_s", "checks" [array of 2 short strings], '
                        '"rollback_action"), and "summary" (object with "total_stages", "max_timeout_s").'
                    ),
                }
            ],
            "max_tokens": 512,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
    }


def build_long_context_prompt(target_words: int = DEFAULT_LONG_CONTEXT_WORDS) -> dict:
    """Deterministic ~4K-token long-context prefill + grounded synthesis workload."""
    if target_words < 200:
        raise ValueError(f"target_words must be >= 200, got {target_words}")

    sections: list[str] = []
    word_count = 0
    idx = 0
    while word_count < target_words:
        idx += 1
        latency = 18.0 + (idx % 17) * 1.25
        accept_len = 2.1 + (idx % 9) * 0.15
        if idx == 42:
            block = (
                f"[Entry {idx:04d}] Subsystem: sparse_mla_router | status=ALERT | "
                f"p99_ms=94.75 | mean_accept_len=1.82 | note=canary_token_ALPHA_7391 "
                f"triggered fallback from fp8_kv to bf16_kv after head padding mismatch on rank 2."
            )
        elif idx == 87:
            block = (
                f"[Entry {idx:04d}] Subsystem: moe_dispatch | status=ALERT | "
                f"p99_ms=61.40 | mean_accept_len=2.45 | note=canary_token_BETA_4029 "
                f"recorded swiglu clamp saturation before switching to marlin kernels."
            )
        else:
            block = (
                f"[Entry {idx:04d}] Subsystem: worker_pool_{idx % 5} | status=OK | "
                f"p99_ms={latency:.2f} | mean_accept_len={accept_len:.2f} | "
                f"note=steady batch decode window with prefix cache hit rate {(62 + idx % 31)}% "
                f"and zero kv cache evictions across active tensor parallel shards."
            )
        sections.append(block)
        word_count += len(block.split())

    context = "\n".join(sections)
    question = (
        "Read the telemetry log above carefully. Identify every entry with status=ALERT, "
        "quote both canary tokens verbatim, state their p99_ms values, and write a concise "
        "4-bullet incident summary explaining the root causes and remediation steps."
    )
    return {
        "name": "long_context",
        "category": "long_context",
        "description": f"Deterministic ~{word_count}-word (~{int(word_count * 1.35)} tok) prefill + 256-token grounded summary",
        "expected_needles": ["canary_token_ALPHA_7391", "canary_token_BETA_4029"],
        "body": {
            "messages": [
                {
                    "role": "user",
                    "content": f"{context}\n\nQuestion:\n{question}",
                }
            ],
            "max_tokens": 256,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        },
    }


def build_full_suite_workloads(
    *, long_context_words: int = DEFAULT_LONG_CONTEXT_WORDS
) -> list[dict]:
    """Return the four non-counting streaming workloads run under `--suite full`."""
    return [
        build_code_generation_prompt(),
        build_math_reasoning_prompt(),
        build_structured_json_prompt(),
        build_long_context_prompt(target_words=long_context_words),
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


def stream_workload(
    body: dict,
    *,
    base_url: str,
    model: str,
    timeout: int = 180,
) -> dict:
    """Stream one chat completion request and measure TTFT, decode tok/s, and wall tok/s."""
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, **body}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft: float | None = None
    usage: dict | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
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
            delta = (d.get("choices") or [{}])[0].get("delta") or {}
            piece = delta.get("content") or ""
            r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if piece or r_piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
            if piece:
                content_chunks.append(piece)
            if r_piece:
                reasoning_chunks.append(r_piece)
    elapsed = time.perf_counter() - t0
    ct = int((usage or {}).get("completion_tokens") or 0)
    decode_s = (elapsed - ttft) if ttft is not None else None
    decode_tps = (
        round((ct - 1) / decode_s, 2)
        if ct > 1 and decode_s is not None and decode_s > 0
        else None
    )
    wall_tps = round(ct / elapsed, 2) if ct > 0 and elapsed > 0 else None
    full_content = "".join(content_chunks)
    return {
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": ct,
        "decode_tok_per_s": decode_tps,
        "wall_tok_per_s": wall_tps,
        "has_reasoning": bool(reasoning_chunks),
        "preview": full_content[:160],
        "_full_content": full_content,
    }


def stream_speed(*, base_url: str, model: str, timeout: int = 60) -> dict:
    """Backward-compatible 128-token counting smoke stream."""
    res = stream_workload(
        build_counting_prompt()["body"],
        base_url=base_url,
        model=model,
        timeout=timeout,
    )
    return {
        "ttft_s": res["ttft_s"],
        "elapsed_s": res["elapsed_s"],
        "prompt_tokens": res["prompt_tokens"],
        "completion_tokens": res["completion_tokens"],
        "decode_tok_per_s": res["decode_tok_per_s"],
        "wall_tok_per_s": res["wall_tok_per_s"],
        "preview": res["preview"],
    }


def _check_json_valid(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    try:
        parsed = json.loads(stripped)
        return isinstance(parsed, dict)
    except json.JSONDecodeError:
        return False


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


def run_probe(
    *,
    label: str,
    base_url: str,
    model: str,
    suite: str = "smoke",
    long_context_words: int = DEFAULT_LONG_CONTEXT_WORDS,
) -> dict:
    if suite not in ("smoke", "full"):
        raise ValueError(f"unsupported suite: {suite!r}")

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
    row: dict = {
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

    if suite == "full":
        workloads_out: dict[str, dict] = {}
        decode_rates: list[float] = []
        for spec in build_full_suite_workloads(long_context_words=long_context_words):
            res = stream_workload(spec["body"], base_url=base_url, model=model, timeout=240)
            full_content = res.pop("_full_content")
            entry = {
                "category": spec["category"],
                "description": spec["description"],
                **res,
            }
            if spec["name"] == "structured_json":
                entry["json_valid"] = _check_json_valid(full_content)
            if "expected_needles" in spec:
                entry["needles_found"] = sum(
                    1 for token in spec["expected_needles"] if token in full_content
                )
                entry["needles_total"] = len(spec["expected_needles"])
            workloads_out[spec["name"]] = entry
            if entry["decode_tok_per_s"] is not None:
                decode_rates.append(float(entry["decode_tok_per_s"]))
        row["suite"] = "full"
        row["workloads"] = workloads_out
        row["workloads_summary"] = {
            "count": len(workloads_out),
            "median_decode_tok_per_s": round(statistics.median(decode_rates), 2) if decode_rates else None,
            "mean_decode_tok_per_s": round(statistics.mean(decode_rates), 2) if decode_rates else None,
        }

    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Quality + single-stream decode speed probe for vLLM OpenAI endpoints.")
    ap.add_argument("--label", default="run", help="Trial label recorded in the JSON output (default: run)")
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", DEFAULT_BASE_URL), help="OpenAI-compatible base URL")
    ap.add_argument("--model", default=os.environ.get("MODEL", DEFAULT_MODEL), help="Served model name")
    ap.add_argument("--suite", choices=("smoke", "full"), default="smoke", help="Probe suite: smoke (default counting + 5-item gate) or full (adds 4 non-counting workloads)")
    ap.add_argument("--long-context-words", type=int, default=DEFAULT_LONG_CONTEXT_WORDS, help="Target word count for the full-suite long-context prompt (default: 3200)")
    ap.add_argument("--out", default=os.environ.get("BENCH_OUT", ""), help="Optional JSON file to append the trial result into")
    ap.add_argument("--fail", default="", help="Record a boot/startup failure without calling the endpoint")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if quality_ok is false")
    args = ap.parse_args(argv)

    out_path = Path(args.out) if args.out else None

    if args.fail:
        row = {"label": args.label, "boot_ok": False, "fail": args.fail[:400], "quality_ok": False}
    else:
        try:
            row = run_probe(
                label=args.label,
                base_url=args.base_url,
                model=args.model,
                suite=args.suite,
                long_context_words=args.long_context_words,
            )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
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
