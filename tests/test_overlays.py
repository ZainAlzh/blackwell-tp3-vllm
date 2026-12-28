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


def _collect_ast_symbols(path: Path) -> dict[str, tuple[int, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    symbols: dict[str, tuple[int, int]] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.end_lineno is not None
            symbols[node.name] = (node.lineno, node.end_lineno)
        elif isinstance(node, ast.ClassDef):
            assert node.end_lineno is not None
            symbols[node.name] = (node.lineno, node.end_lineno)
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    assert sub.end_lineno is not None
                    symbols[f"{node.name}.{sub.name}"] = (sub.lineno, sub.end_lineno)
    return symbols


def test_patch_manifest_matches_overlays_on_disk() -> None:
    manifest_path = ROOT / "docs" / "patch-manifest.json"
    summary_path = ROOT / "docs" / "PATCH_SUMMARY.md"
    assert manifest_path.is_file(), "missing docs/patch-manifest.json"
    assert summary_path.is_file(), "missing docs/PATCH_SUMMARY.md"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "—" not in summary_text, "docs/PATCH_SUMMARY.md must not contain em-dashes"

    disk_py_overlays = sorted(
        str(p.relative_to(ROOT))
        for sub in ("overlay-sm120", "overlay-tp3")
        for p in (ROOT / sub).rglob("*.py")
    )
    manifest_py_entries = manifest["python_overlays"]
    manifest_py_paths = sorted(entry["path"] for entry in manifest_py_entries)
    assert len(disk_py_overlays) == 14
    assert manifest_py_paths == disk_py_overlays, (
        f"patch-manifest.json python_overlays drift: {set(manifest_py_paths) ^ set(disk_py_overlays)}"
    )

    for entry in manifest_py_entries:
        rel_path = entry["path"]
        assert rel_path in summary_text, f"{rel_path} missing from docs/PATCH_SUMMARY.md"
        file_path = ROOT / rel_path
        assert file_path.is_file(), f"manifest path missing on disk: {rel_path}"
        lines = file_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == entry["total_lines"], (
            f"{rel_path}: line count drift ({len(lines)} on disk vs {entry['total_lines']} in manifest)"
        )
        symbols = _collect_ast_symbols(file_path)
        assert entry["patches"], f"{rel_path}: manifest entry must index at least one patch"
        for patch in entry["patches"]:
            symbol = patch["symbol"]
            start = patch["line_start"]
            end = patch["line_end"]
            anchor = patch["anchor"]
            assert 1 <= start <= end <= len(lines), f"{rel_path}:{symbol} invalid range {start}-{end}"
            assert symbol in symbols, f"{rel_path}: symbol {symbol!r} not found in AST"
            sym_start, sym_end = symbols[symbol]
            assert sym_start <= start and end <= sym_end, (
                f"{rel_path}:{symbol} range L{start}-{end} falls outside AST span L{sym_start}-{sym_end}"
            )
            snippet = "\n".join(lines[start - 1 : end])
            assert anchor in snippet, (
                f"{rel_path}:{symbol} L{start}-{end} missing anchor {anchor!r}"
            )

    config_entries = manifest["config_overlays"]
    assert [c["path"] for c in config_entries] == ["overlay-tp3/config.padded.json"]
    for cfg in config_entries:
        cfg_path = ROOT / cfg["path"]
        cfg_lines = cfg_path.read_text(encoding="utf-8").splitlines()
        assert len(cfg_lines) == cfg["total_lines"]
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        for ov in cfg["overrides"]:
            cur = data
            for key in ov["json_path"].split("."):
                cur = cur[key]
            assert cur == ov["padded_value"], (
                f"{cfg['path']} {ov['json_path']}: expected {ov['padded_value']}, got {cur}"
            )
            leaf_key = ov["json_path"].split(".")[-1]
            line_text = cfg_lines[ov["line"] - 1]
            assert f'"{leaf_key}"' in line_text and str(ov["padded_value"]) in line_text, (
                f"{cfg['path']} L{ov['line']} drift: {line_text!r}"
            )
