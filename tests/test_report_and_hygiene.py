"""Report data integrity, documentation consistency, and public-hygiene guards."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "2026-08-28" / "glm-moe-ab.json"


def test_report_math_matches_inter_token_decode_formula() -> None:
    data = json.loads(REPORT.read_text(encoding="utf-8"))
    trials = data["trials"]
    assert len(trials) == 13
    by_label = {t["label"]: t for t in trials if t.get("boot_ok") and t.get("speed")}

    for label, t in by_label.items():
        sp = t["speed"]
        ct = sp["completion_tokens"]
        decode_s = sp["elapsed_s"] - sp["ttft_s"]
        expected_decode = (ct - 1) / decode_s
        expected_wall = ct / sp["elapsed_s"]
        # Recorded elapsed_s/ttft_s are rounded to 3 decimal places, so allow rounding slack.
        assert abs(sp["decode_tok_per_s"] - expected_decode) < 1.5, f"{label}: decode mismatch"
        assert abs(sp["wall_tok_per_s"] - expected_wall) < 1.0, f"{label}: wall mismatch"

    land = by_label["marlin_mtp5"]
    assert land["quality_ok"] is True
    assert land["gsm8k"] == "5/5"
    assert land["speed"]["decode_tok_per_s"] == 342.49
    assert land["speed"]["wall_tok_per_s"] == 274.45
    assert land["speed"]["ttft_s"] == 0.096


def test_docs_numbers_and_relative_links_match_report() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    ladder = (ROOT / "LADDER.md").read_text(encoding="utf-8")
    speed = (ROOT / "docs" / "SPEED.md").read_text(encoding="utf-8")

    assert "—" not in readme, "README.md should not contain em-dashes"
    for num in ("342.5", "274.5", "0.096"):
        assert num in readme and num in speed
    for num in ("298.8", "267.0", "279.3", "68.1", "277.0", "342.5", "343.0", "287.5"):
        assert num in ladder and num in speed

    # Check every relative Markdown link resolves to an existing file.
    for md_path in [ROOT / "README.md", ROOT / "LADDER.md", *(ROOT / "docs").glob("*.md")]:
        text = md_path.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", text):
            if target.startswith(("http://", "https://", "#")):
                continue
            resolved = (md_path.parent / target.split("#", 1)[0]).resolve()
            assert resolved.exists(), f"broken link {target!r} in {md_path.relative_to(ROOT)}"


def test_public_hygiene_no_local_paths_or_private_ips() -> None:
    banned = re.compile(
        r"/mnt/|/home/|/Users/|co-authored-by|10\.0\.0\.|192\.168\.",
        re.IGNORECASE,
    )
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in {".git", ".pytest_cache", "__pycache__", ".venv"} for part in path.parts):
            continue
        if path.suffix in {".png", ".jpg", ".pyc"} or path == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        m = banned.search(text)
        assert m is None, f"hygiene hit {m.group(0)!r} in {path.relative_to(ROOT)}"
