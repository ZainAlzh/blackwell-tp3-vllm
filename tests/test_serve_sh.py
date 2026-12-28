"""Tests for bin/serve.sh launcher checks, flag parsing, and overlay bijection."""
from __future__ import annotations

import json
import os
import re
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVE_SH = ROOT / "bin" / "serve.sh"


def _make_fake_weights(dst: Path, *, heads: int = 64, moe: int = 2048, shards: int = 120) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    cfg = {
        "vocab_size": 154880,
        "text_config": {
            "num_attention_heads": heads,
            "num_key_value_heads": heads,
            "linear_num_heads": heads,
            "moe_intermediate_size": moe,
            "vocab_size": 154880,
        },
    }
    (dst / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (dst / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    for i in range(1, shards + 1):
        (dst / f"model-{i:05d}-of-00120.safetensors").write_bytes(b"")
    return dst


def _make_stub_docker(bin_dir: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    stub = bin_dir / "docker"
    stub.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    return bin_dir


def test_serve_sh_is_executable_and_valid_bash() -> None:
    mode = SERVE_SH.stat().st_mode
    assert mode & stat.S_IXUSR, "bin/serve.sh must be executable"
    res = subprocess.run(["bash", "-n", str(SERVE_SH)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_help_and_unknown_flag() -> None:
    ok = subprocess.run([str(SERVE_SH), "--help"], capture_output=True, text=True)
    assert ok.returncode == 0
    assert "--check-overlays" in ok.stdout

    bad = subprocess.run([str(SERVE_SH), "--not-a-flag"], capture_output=True, text=True)
    assert bad.returncode == 2
    assert "unknown option" in bad.stderr


def test_check_overlays_passes_cpu_only() -> None:
    res = subprocess.run([str(SERVE_SH), "--check-overlays"], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "SM120_OK" in res.stdout
    assert "B12X_OK" in res.stdout


def test_full_check_passes_with_synthetic_weights_and_spaces_in_path(tmp_path: Path) -> None:
    # Spaces and single-quote in path regress-test safe heredoc argv passing.
    weights = _make_fake_weights(tmp_path / "weights with 'quotes' & spaces")
    stub_bin = _make_stub_docker(tmp_path / "bin")
    env = {**os.environ, "MODEL_PATH": str(weights), "PATH": f"{stub_bin}:{os.environ['PATH']}"}
    res = subprocess.run([str(SERVE_SH), "--check"], capture_output=True, text=True, env=env)
    assert res.returncode == 0, res.stderr
    assert "PAD_OK stock=64/2048 padded=66/2112 vocab=154880" in res.stdout
    assert "CHECK_OK" in res.stdout


def test_full_check_rejects_mutated_stock_config_and_missing_shards(tmp_path: Path) -> None:
    stub_bin = _make_stub_docker(tmp_path / "bin")
    base_env = {**os.environ, "PATH": f"{stub_bin}:{os.environ['PATH']}"}

    mutated = _make_fake_weights(tmp_path / "mutated", heads=66, moe=2048)
    r1 = subprocess.run([str(SERVE_SH), "--check"], capture_output=True, text=True, env={**base_env, "MODEL_PATH": str(mutated)})
    assert r1.returncode == 3
    assert "stock config.json was mutated" in r1.stderr

    short = _make_fake_weights(tmp_path / "short", shards=119)
    r2 = subprocess.run([str(SERVE_SH), "--check"], capture_output=True, text=True, env={**base_env, "MODEL_PATH": str(short)})
    assert r2.returncode == 3
    assert "expected 120 shards, got 119" in r2.stderr


def test_overlay_bijection_and_hf_overrides_match_padded_config() -> None:
    src = SERVE_SH.read_text(encoding="utf-8")
    on_disk = {
        str(p.relative_to(ROOT))
        for sub in ("overlay-sm120", "overlay-tp3")
        for p in (ROOT / sub).rglob("*.py")
    }
    checked = set()
    mounted = set()
    for m in re.finditer(r'"\$(SM120|OVERLAY)/([^":]+\.py)(?::\$\{SITE\}/([^":]+\.py):ro)?"', src):
        prefix = "overlay-sm120" if m.group(1) == "SM120" else "overlay-tp3"
        rel = f"{prefix}/{m.group(2)}"
        line_start = src.rfind("\n", 0, m.start()) + 1
        line = src[line_start : src.find("\n", m.end())]
        if "-v " in line:
            assert m.group(3) == m.group(2), f"container path mismatch on {line.strip()}"
            mounted.add(rel)
        else:
            checked.add(rel)
    assert checked == on_disk, f"check() drift: {checked ^ on_disk}"
    assert mounted == on_disk, f"docker mount drift: {mounted ^ on_disk}"

    m_hf = re.search(r"HF_OVERRIDES='([^']+)'", src)
    assert m_hf, "HF_OVERRIDES missing"
    hf = json.loads(m_hf.group(1))
    pad = json.loads((ROOT / "overlay-tp3" / "config.padded.json").read_text(encoding="utf-8"))
    assert hf["num_attention_heads"] == pad["text_config"]["num_attention_heads"] == 66
    assert hf["moe_intermediate_size"] == pad["text_config"]["moe_intermediate_size"] == 2112
    assert hf["text_config"]["linear_attn_config"]["num_heads"] == pad["text_config"]["linear_attn_config"]["num_heads"] == 66
