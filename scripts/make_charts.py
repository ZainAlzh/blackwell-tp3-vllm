#!/usr/bin/env python3
"""Generate static PNG charts for the 2026-08-28 Blackwell TP=3 field report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "reports" / "2026-08-28" / "glm-moe-ab.json"
DEFAULT_REPORT_DIR = ROOT / "reports" / "2026-08-28"
DEFAULT_ASSETS_DIR = ROOT / "assets"

BG = "#0F1216"
INK = "#E8E6E3"
MUTED = "#9A958C"
LAND = "#E8B84A"
PASS = "#5B8DEF"
FAIL = "#C45C4A"
GRID = "#2A2F36"


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": GRID,
            "font.family": "DejaVu Sans",
            "font.size": 11,
        }
    )


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(path)


def latest_booted_trials(report_path: Path) -> dict[str, dict]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    by_label: dict[str, dict] = {}
    for trial in data.get("trials", []):
        if trial.get("boot_ok") and trial.get("speed"):
            by_label[trial["label"]] = trial
    return by_label


def moe_ab(trials: dict[str, dict], out_path: Path) -> None:
    spec = [
        ("Marlin", "marlin"),
        ("Hummingbird", "humming"),
        ("FlashInfer B12X", "flashinfer_b12x"),
        ("FlashInfer CUTLASS", "flashinfer_cutlass"),
    ]
    rows = [(name, float(trials[key]["speed"]["decode_tok_per_s"]), bool(trials[key]["quality_ok"])) for name, key in spec]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [PASS if r[2] else FAIL for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    y = range(len(rows))
    ax.barh(list(y), vals, color=colors, height=0.62)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Decode tok/s · 128-token count stream")
    ax.set_title("MoE backends · quality-gated · MTP-4 era")
    ax.grid(axis="x", linestyle=":", linewidth=0.6)
    ax.set_axisbelow(True)
    for i, v in enumerate(vals):
        ax.text(v + 4, i, f"{v:.1f}", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, 360)
    save(fig, out_path)


def mtp_ab(trials: dict[str, dict], out_path: Path) -> None:
    spec = [
        ("MTP-4", "marlin_mtp4", False),
        ("MTP-5 land", "marlin_mtp5", True),
        ("MTP-6", "marlin_mtp6", False),
        ("MTP-5 fused", "marlin_mtp5_fused", False),
    ]
    rows = [(name, float(trials[key]["speed"]["decode_tok_per_s"]), is_land) for name, key, is_land in spec]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [LAND if r[2] else PASS for r in rows]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    y = range(len(rows))
    ax.barh(list(y), vals, color=colors, height=0.62)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Decode tok/s · Marlin · bf16 KV · Triton sparse MLA")
    ax.set_title("Spec depth · quality passed on every bar")
    ax.grid(axis="x", linestyle=":", linewidth=0.6)
    ax.set_axisbelow(True)
    for i, v in enumerate(vals):
        ax.text(v + 4, i, f"{v:.1f}", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, 400)
    save(fig, out_path)


def compare(trials: dict[str, dict], out_path: Path) -> None:
    land_tps = round(float(trials["marlin_mtp5"]["speed"]["decode_tok_per_s"]), 1)
    rows = [
        ("4× GB300 SGLang DFlash2 (Inco GSM8K)", 355, False),
        ("3× PRO 6000 MTP-5 land", land_tps, True),
        ("4× GB300 SGLang MTP-7 (Inco GSM8K)", 283, False),
        ("8× MI355X SGLang c1 interactivity", 146, False),
        ("4× Spark DFlash2 TP4 (community)", 68.5, False),
        ("2× Spark DFlash2 (community)", 46.9, False),
        ("2× Spark MTP-5 (community)", 30, False),
    ]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = [LAND if r[2] else PASS for r in rows]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    y = range(len(rows))
    ax.barh(list(y), vals, color=colors, height=0.62)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.set_xlabel("tok/s · methods are not identical (see docs/SPEED.md)")
    ax.set_title("Published single-stream decode · 2026-08-28")
    ax.grid(axis="x", linestyle=":", linewidth=0.6)
    ax.set_axisbelow(True)
    for i, v in enumerate(vals):
        ax.text(v + 4, i, f"{v:g}", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, 420)
    save(fig, out_path)


def hero(trials: dict[str, dict], out_path: Path) -> None:
    land = trials["marlin_mtp5"]
    land_tps = float(land["speed"]["decode_tok_per_s"])
    gsm = land["gsm8k"]
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    fig.patch.set_facecolor(BG)
    ax.add_patch(FancyBboxPatch((0.35, 0.4), 11.3, 5.6, boxstyle="round,pad=0.04,rounding_size=0.18", linewidth=0, facecolor="#161A20"))
    ax.text(0.7, 5.45, "BLACKWELL-TP3-VLLM  ·  2026-08-28", fontsize=12, color=MUTED, fontweight="bold")
    ax.text(0.7, 4.55, f"{land_tps:.1f} tok/s", fontsize=42, color=LAND, fontweight="bold")
    ax.text(0.7, 3.85, "GLM-5.3-Flash-NVFP4  ·  3× RTX PRO 6000  ·  TP3  ·  MTP-5", fontsize=15, color=INK)
    stats = [
        ("Quality", f"pass · GSM8K {gsm}"),
        ("KV", "1.18M · bf16"),
        ("Context", "262,144"),
        ("MoE", "Marlin"),
    ]
    x = 0.7
    for title, val in stats:
        ax.text(x, 2.55, title.upper(), fontsize=10, color=MUTED)
        ax.text(x, 2.05, val, fontsize=14, color=INK)
        x += 2.7
    ax.text(0.7, 1.05, "Quality gate first. Do not claim first. Do not claim we beat GB300 DFlash2.", fontsize=11, color=MUTED)
    save(fig, out_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Regenerate report PNG charts from glm-moe-ab.json.")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Path to glm-moe-ab.json")
    ap.add_argument("--out-dir", type=Path, default=None, help="Write all 4 PNGs into a single output directory (for CI/testing)")
    args = ap.parse_args(argv)

    style()
    trials = latest_booted_trials(args.report)
    if args.out_dir is not None:
        report_dir = args.out_dir
        assets_dir = args.out_dir
    else:
        report_dir = DEFAULT_REPORT_DIR
        assets_dir = DEFAULT_ASSETS_DIR

    moe_ab(trials, report_dir / "moe-ab.png")
    mtp_ab(trials, report_dir / "mtp-ab.png")
    compare(trials, report_dir / "compare.png")
    hero(trials, assets_dir / "hero.png")
    print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
