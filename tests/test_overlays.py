"""Static syntax, SPDX/Apache-2.0 Sec 4(b) notice, and TP=3 padding math checks."""
from __future__ import annotations

import ast
import json
import math
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_all_python_files_compile_and_parse(tmp_path: Path) -> None:
    py_files = [
        p
        for sub in ("overlay-sm120", "overlay-tp3", "probes", "scripts")
        for p in sorted((ROOT / sub).rglob("*.py"))
    ]
    assert len(py_files) == 16
    for i, path in enumerate(py_files):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        py_compile.compile(str(path), cfile=str(tmp_path / f"mod_{i}.pyc"), doraise=True)


def test_overlay_files_carry_spdx_and_apache_modification_notice() -> None:
    overlay_files = [
        p
        for sub in ("overlay-sm120", "overlay-tp3")
        for p in sorted((ROOT / sub).rglob("*.py"))
    ]
    assert len(overlay_files) == 14
    for path in overlay_files:
        head = "\n".join(path.read_text(encoding="utf-8").splitlines()[:6])
        assert "SPDX-License-Identifier: Apache-2.0" in head, f"missing SPDX in {path}"
        assert "Modified in blackwell-tp3-vllm" in head, f"missing Sec 4(b) notice in {path}"


def test_padded_config_tp3_divisibility_invariants() -> None:
    pad = json.loads((ROOT / "overlay-tp3" / "config.padded.json").read_text(encoding="utf-8"))
    tc = pad["text_config"]
    assert tc["num_attention_heads"] == 66
    assert tc["num_key_value_heads"] == 66
    assert tc["linear_num_heads"] == 66
    assert tc["linear_attn_config"]["num_heads"] == 66
    assert tc["moe_intermediate_size"] == 2112
    assert tc["vocab_size"] == 154880
    assert pad.get("vocab_size", 154880) == 154880
    assert tc["qk_rope_head_dim"] == 0
    assert tc["kv_lora_rank"] == 512

    for key in ("num_attention_heads", "num_key_value_heads", "linear_num_heads", "moe_intermediate_size", "intermediate_size"):
        assert tc[key] % 3 == 0, f"{key}={tc[key]} must be divisible by TP=3"

    # Vocab stays unpadded at 154880; embedding layer pads dynamically to lcm(64, 3) = 192.
    vocab_pad = 64 * 3 // math.gcd(64, 3)
    assert vocab_pad == 192
    padded_vocab = ((154880 + vocab_pad - 1) // vocab_pad) * vocab_pad
    assert padded_vocab % 3 == 0 and padded_vocab % 64 == 0
