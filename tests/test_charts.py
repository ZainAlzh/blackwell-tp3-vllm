"""Reproducible chart-generation tests for scripts/make_charts.py."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAKE_CHARTS = ROOT / "scripts" / "make_charts.py"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_make_charts_regenerates_all_four_pngs(tmp_path: Path) -> None:
    env = {**os.environ, "MPLBACKEND": "Agg"}
    res = subprocess.run(
        [sys.executable, str(MAKE_CHARTS), "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stderr
    for name in ("hero.png", "moe-ab.png", "mtp-ab.png", "compare.png"):
        out = tmp_path / name
        assert out.is_file(), f"missing generated chart {name}"
        raw = out.read_bytes()
        assert raw.startswith(PNG_MAGIC), f"{name} is not a valid PNG"
        assert len(raw) > 10_000, f"{name} unexpectedly small ({len(raw)} bytes)"
