"""End-to-end mocked HTTP tests for probes/bench.py."""
from __future__ import annotations

import http.server
import importlib.util
import json
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH_PATH = ROOT / "probes" / "bench.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("bench", BENCH_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load_bench()


def test_last_num_handles_markers_currency_commas_and_empty() -> None:
    assert bench.last_num("Work... #### 72") == 72
    assert bench.last_num("She earned $10.00 in 50 minutes. #### $10.00") == 10
    assert bench.last_num("Total is 1,234 units.") == 1234
    assert bench.last_num("Answer: -42") == -42
    assert bench.last_num("no digits here") is None


def _start_mock_server(*, fail_tool: bool = False, empty_stream: bool = False):
    gsm_answers = {
        "Natalia": "She sold 48 + 24 = 72.\n#### 72",
        "Weng": "50/60 * $12 = $10.00.\n#### $10.00",
        "Betty": "100 - 50 - 15 - 30 = 5.\n#### 5",
        "Julie": "120 - 12 - 24 = 84; half is 42.\n#### 42",
        "James": "3 * 2 * 2 * 52 = 624.\n#### 624",
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = req["messages"][0]["content"]

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if empty_stream:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                time.sleep(0.02)
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"1 2 "}}]}\n\n')
                self.wfile.flush()
                time.sleep(0.04)
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"3 4"}}]}\n\n')
                self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":29,"completion_tokens":128}}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if "capital of France" in prompt:
                msg = {
                    "reasoning_content": "France's capital is Paris.",
                    "content": "The capital of France is Paris.",
                }
            elif req.get("tools"):
                if fail_tool:
                    msg = {"content": "It is sunny in Boston."}
                else:
                    msg = {
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "Boston"}'},
                            }
                        ],
                    }
            else:
                reply = "#### 0"
                for key, ans in gsm_answers.items():
                    if key in prompt:
                        reply = ans
                        break
                msg = {"content": reply}

            payload = json.dumps({"choices": [{"message": msg}], "usage": {"completion_tokens": 12}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_probe_end_to_end_does_not_mutate_committed_report(capsys, tmp_path: Path) -> None:
    report_path = ROOT / "reports" / "2026-08-28" / "glm-moe-ab.json"
    before = report_path.read_text(encoding="utf-8")

    srv, base_url = _start_mock_server()
    try:
        # Default invocation (no --label, no --out) succeeds and does NOT mutate committed report.
        rc = bench.main(["--base-url", base_url, "--strict"])
        assert rc == 0
        row = json.loads(capsys.readouterr().out)
        assert row["label"] == "run"
        assert row["boot_ok"] is True
        assert row["parser_ok"] is True
        assert row["tool_ok"] is True
        assert row["gsm8k"] == "5/5"
        assert row["quality_ok"] is True
        assert row["speed"]["completion_tokens"] == 128
        assert row["speed"]["ttft_s"] is not None and row["speed"]["ttft_s"] > 0
        assert row["speed"]["decode_tok_per_s"] is not None and row["speed"]["decode_tok_per_s"] > 0
        assert report_path.read_text(encoding="utf-8") == before

        # Explicit --out writes to the requested file only.
        out_file = tmp_path / "out.json"
        rc2 = bench.main(["--label", "custom_trial", "--base-url", base_url, "--out", str(out_file)])
        assert rc2 == 0
        capsys.readouterr()
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert len(saved["trials"]) == 1
        assert saved["trials"][0]["label"] == "custom_trial"
    finally:
        srv.shutdown()
        srv.server_close()


def test_probe_strict_fails_on_tool_regression_and_empty_stream(capsys) -> None:
    srv, base_url = _start_mock_server(fail_tool=True, empty_stream=True)
    try:
        rc = bench.main(["--base-url", base_url, "--strict"])
        assert rc == 1
        row = json.loads(capsys.readouterr().out)
        assert row["tool_ok"] is False
        assert row["quality_ok"] is False
        assert row["speed"]["ttft_s"] is None
        assert row["speed"]["decode_tok_per_s"] is None
        assert row["speed"]["wall_tok_per_s"] is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_probe_fail_flag_records_without_network(tmp_path: Path, capsys) -> None:
    out_file = tmp_path / "fail.json"
    rc = bench.main(["--label", "dead_backend", "--fail", "boot_dead", "--out", str(out_file)])
    assert rc == 0
    row = json.loads(capsys.readouterr().out)
    assert row == {"label": "dead_backend", "boot_ok": False, "fail": "boot_dead", "quality_ok": False}
    assert json.loads(out_file.read_text(encoding="utf-8"))["trials"][0] == row
