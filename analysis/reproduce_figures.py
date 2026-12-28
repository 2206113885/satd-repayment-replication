#!/usr/bin/env python3
"""Reproduce all three empirical figures (Figures 2, 3, and 5) from results/*.csv.

Figures 1 and 4 are workflow diagrams and Figures 6 and 7 are qualitative diff
case studies. Each quantitative plot below is generated directly from
results/*.csv at 6.50 in single-column width.

Usage:
    python analysis/reproduce_figures.py
    python analysis/reproduce_figures.py --figure 5 --out-dir outputs/figures --formats pdf,png
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = PKG_ROOT / "results"

# Muted, colorblind-safe publication palette harmonized across Figures 2, 3, and 5.
INK = "#111827"
AXIS_INK = "#1F2937"
SLATE = "#4B5563"
MUTED = "#64748B"
GRID = "#E5E7EB"
MISSING = "#F1F5F9"
POS_BLUE = "#2B5C8F"
NEG_RED = "#A8483A"
OCHRE = "#D9822B"
NEUTRAL_GRAY = "#9AA5B1"
INVALID = "#4B5563"
PLUM = "#7B5E8B"

MODELS = ["Gemma", "Qwen", "Mellum", "DeepSeek"]
LANGUAGES = ["Python", "Java"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans", "Liberation Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "axes.edgecolor": AXIS_INK,
        "axes.linewidth": 0.65,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": AXIS_INK,
        "ytick.color": AXIS_INK,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def fmt_half_up(val: float, dec: int = 3, signed: bool = True) -> str:
    q = Decimal("10") ** -dec
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    if signed:
        if d > 0:
            return f"+{d}"
        if d < 0:
            return f"\u2212{abs(d)}"
        return f"{d}"
    return str(d)


def load_csv(name: str) -> list[dict]:
    with open(RESULTS / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_figure(fig: plt.Figure, out_dir: pathlib.Path, stem: str, formats: list[str]) -> list[pathlib.Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in formats:
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def plot_fig2(out_dir: pathlib.Path, formats: list[str]) -> list[pathlib.Path]:
    """Figure 2: Per-target delta LEMOD-F1 (BM25/comment - Zero-shot under CoT)."""
    rows = {(r["model"], r["language"]): r for r in load_csv("rq1_mechanisms.csv")}
    left_cols = [
        ("exact_non_stub_delta_f1", "Exact"),
        ("java_ide_stub_delta_f1", "IDE\nstubs"),
        ("unseen_delta_f1", "Unseen"),
    ]
    right_cols = [
        ("pure_deletion_delta_f1", "Pure\ndel."),
        ("small_edit_delta_f1", "Small\nedit"),
        ("pure_addition_delta_f1", "Pure\nadd."),
        ("large_rewrite_delta_f1", "Large\nrewrite"),
    ]
    order = [(m, l) for l in LANGUAGES for m in MODELS]
    cmap = LinearSegmentedColormap.from_list("satd_div", [NEG_RED, "#F9FAFB", POS_BLUE])

    def build_matrix(cols: list[tuple[str, str]]) -> np.ndarray:
        mat = np.full((8, len(cols)), np.nan, dtype=float)
        for i, key in enumerate(order):
            for j, (col, _) in enumerate(cols):
                raw = rows[key][col]
                if raw != "NA":
                    mat[i, j] = float(raw)
        return mat

    mat_l = build_matrix(left_cols)
    mat_r = build_matrix(right_cols)

    fig = plt.figure(figsize=(6.50, 2.65))
    gs = fig.add_gridspec(1, 3, width_ratios=[3.0, 4.0, 0.22], wspace=0.14)
    ax_l = fig.add_subplot(gs[0, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    y_coords = [0.0, 1.0, 2.0, 3.0, 4.45, 5.45, 6.45, 7.45]

    for ax, mat, cols, title in [
        (ax_l, mat_l, left_cols, "(a) Comment recurrence"),
        (ax_r, mat_r, right_cols, "(b) Developer edit archetype"),
    ]:
        ax.set_xlim(-0.5, len(cols) - 0.5)
        ax.set_ylim(7.98, -0.52)
        ax.set_title(title, pad=22, fontsize=8.5, fontweight="normal")
        for i, y in enumerate(y_coords):
            for j in range(len(cols)):
                v = mat[i, j]
                if np.isnan(v):
                    color = MISSING
                    txt = "\u2013"
                    tcol = MUTED
                else:
                    clipped = np.clip(v, -0.08, 0.08)
                    color = cmap((clipped + 0.08) / 0.16)
                    txt = fmt_half_up(v, 3, signed=True)
                    tcol = "white" if abs(v) >= 0.060 else INK
                ax.add_patch(
                    plt.Rectangle((j - 0.48, y - 0.44), 0.96, 0.88, facecolor=color, edgecolor="white", lw=0.8)
                )
                ax.text(j, y, txt, ha="center", va="center", fontsize=7.2, color=tcol)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([lbl for _, lbl in cols], fontsize=7.4)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=4)
        ax.tick_params(axis="y", length=0, pad=4)
        for sp in ax.spines.values():
            sp.set_visible(False)

    ax_l.set_yticks(y_coords)
    ax_l.set_yticklabels([m for m, _ in order], fontsize=7.6)
    ax_r.set_yticks([])

    ax_l.text(-1.42, 1.5, "Python", rotation=90, ha="center", va="center", fontsize=8.0, color=INK)
    ax_l.text(-1.42, 5.95, "Java", rotation=90, ha="center", va="center", fontsize=8.0, color=INK)

    norm = plt.Normalize(vmin=-0.08, vmax=0.08)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, ticks=[-0.08, -0.04, 0.0, 0.04, 0.08])
    cb.ax.set_yticklabels(["\u2264 \u22120.08", "\u22120.04", "0", "+0.04", "\u2265 +0.08"], fontsize=7.2)
    cb.ax.set_title("\u0394LEMOD-F1", fontsize=7.8, pad=6, fontweight="normal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, pad=3)

    return save_figure(fig, out_dir, "fig2_rq1_mechanisms", formats)


def plot_fig3(out_dir: pathlib.Path, formats: list[str]) -> list[pathlib.Path]:
    """Figure 3: Greedy failure profiles and zero-origin unmatched edit asymmetry."""
    rows = {(r["model"], r["language"]): r for r in load_csv("rq2_prompt_shifts_and_failures.csv")}
    order = [(m, l) for m in MODELS for l in LANGUAGES]
    y_pos = np.array([0.0, 1.0, 2.45, 3.45, 4.90, 5.90, 7.35, 8.35])

    inv = np.array([float(rows[k]["cot_greedy_invalid_pct"]) for k in order])
    zc = np.array(
        [float(rows[k]["cot_greedy_zero_edit_pct"]) + float(rows[k]["cot_greedy_comment_only_pct"]) for k in order]
    )
    om = np.array([float(rows[k]["cot_greedy_valid_omission_proxy_pct"]) for k in order])
    udel = np.array([float(rows[k]["cot_greedy_unmatched_del_atoms"]) for k in order])
    uins = np.array([float(rows[k]["cot_greedy_unmatched_ins_atoms"]) for k in order])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.50, 2.85), gridspec_kw={"wspace": 0.22})

    # Panel (a) Failure composition (stacked horizontal bars)
    bar_h = 0.62
    ax1.barh(y_pos, inv, height=bar_h, color=INVALID, edgecolor="none", label="Invalid")
    ax1.barh(y_pos, zc, left=inv, height=bar_h, color=OCHRE, edgecolor="none", label="Zero / Cmt-only")
    ax1.barh(y_pos, om, left=inv + zc, height=bar_h, color=PLUM, edgecolor="none", label="Omission-proxy")
    for y, s1, s2 in zip(y_pos, inv, inv + zc):
        ax1.plot([s1, s1], [y - bar_h / 2, y + bar_h / 2], color="white", lw=0.7)
        ax1.plot([s2, s2], [y - bar_h / 2, y + bar_h / 2], color="white", lw=0.7)
    for y, tot in zip(y_pos, inv + zc + om):
        ax1.text(tot + 0.7, y, f"{tot:.1f}%", va="center", ha="left", fontsize=7.1, color="#374151")
    ax1.set_xlim(0, 41)
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_xlabel("Share of test targets (%)", fontsize=8.0)
    ax1.set_title("(a) Failure composition", pad=18, fontsize=8.5, fontweight="normal")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=3,
        frameon=False,
        fontsize=7.3,
        handlelength=1.0,
        handleheight=0.7,
        columnspacing=0.9,
        handletextpad=0.35,
    )

    # Panel (b) Zero-origin grouped horizontal Del. / Ins. bars
    pair_off = 0.165
    pair_h = 0.24
    ax2.barh(y_pos - pair_off, udel, height=pair_h, color=NEG_RED, edgecolor="none", label="Del.")
    ax2.barh(y_pos + pair_off, uins, height=pair_h, color=POS_BLUE, edgecolor="none", label="Ins.")
    ax2.set_xlim(0, 50)
    ax2.set_xticks([0, 10, 20, 30, 40, 50])
    ax2.set_xlabel("Mean unmatched atoms", fontsize=8.0)
    ax2.set_title("(b) Unmatched edit asymmetry", pad=18, fontsize=8.5, fontweight="normal")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        frameon=False,
        fontsize=7.3,
        handlelength=1.0,
        handleheight=0.7,
        columnspacing=1.1,
        handletextpad=0.35,
    )

    for ax, is_left in [(ax1, True), (ax2, False)]:
        ax.set_ylim(9.05, -0.68)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(AXIS_INK)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_color(AXIS_INK)
        ax.spines["bottom"].set_linewidth(0.65)
        ax.tick_params(axis="x", labelsize=7.5, length=2.5, width=0.6)
        ax.tick_params(axis="y", length=0, pad=3.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(["Py", "Ja"] * 4, fontsize=7.1 if not is_left else 7.3, color=SLATE if not is_left else AXIS_INK)

    for idx, m in enumerate(MODELS):
        ymid = 0.5 * (y_pos[2 * idx] + y_pos[2 * idx + 1])
        ax1.text(-5.6, ymid, m, ha="right", va="center", fontsize=7.8, color=INK)

    return save_figure(fig, out_dir, "fig3_rq2_failures", formats)


def plot_fig5(out_dir: pathlib.Path, formats: list[str]) -> list[pathlib.Path]:
    """Figure 5: Retrieval gain (BM25 - None) stratified by comment recurrence."""
    strat = {
        (r["recurrence_stratum"], r["model"], r["language"]): r
        for r in load_csv("rq5_recurrence_strata.csv")
    }
    x = np.arange(len(MODELS), dtype=float)
    bar_w = 0.293
    off = 0.18

    fig, axes = plt.subplots(1, 3, figsize=(7.55, 2.55), gridspec_kw={"wspace": 0.25})

    specs = [
        (
            axes[0],
            "(a) Exact templates",
            [float(strat[("Exact_template", m, "Python")]["eb_learned_delta_f1"]) for m in MODELS],
            [strat[("Exact_template", m, "Python")]["eb_learned_sig_holm"] == "True" for m in MODELS],
            [float(strat[("Exact_template", m, "Java")]["eb_learned_delta_f1"]) for m in MODELS],
            [strat[("Exact_template", m, "Java")]["eb_learned_sig_holm"] == "True" for m in MODELS],
            POS_BLUE,
            OCHRE,
            (0.0, 0.34),
            [0.0, 0.10, 0.20, 0.30],
        ),
        (
            axes[1],
            "(b) Java IDE stubs",
            [float(strat[("Java_IDE_stub", m, "Java")]["cot_greedy_delta_f1"]) for m in MODELS],
            [float(strat[("Java_IDE_stub", m, "Java")]["cot_greedy_p_holm"]) < 0.05 for m in MODELS],
            [float(strat[("Java_IDE_stub", m, "Java")]["eb_learned_delta_f1"]) for m in MODELS],
            [strat[("Java_IDE_stub", m, "Java")]["eb_learned_sig_holm"] == "True" for m in MODELS],
            NEUTRAL_GRAY,
            OCHRE,
            (-0.006, 0.100),
            [0.0, 0.03, 0.06, 0.09],
        ),
        (
            axes[2],
            "(c) Unseen debt",
            [float(strat[("Unseen_debt", m, "Python")]["eb_learned_delta_f1"]) for m in MODELS],
            [strat[("Unseen_debt", m, "Python")]["eb_learned_sig_holm"] == "True" for m in MODELS],
            [float(strat[("Unseen_debt", m, "Java")]["eb_learned_delta_f1"]) for m in MODELS],
            [strat[("Unseen_debt", m, "Java")]["eb_learned_sig_holm"] == "True" for m in MODELS],
            POS_BLUE,
            OCHRE,
            (-0.026, 0.003),
            [-0.02, -0.01, 0.0],
        ),
    ]

    for idx, (ax, title, v_l, sig_l, v_r, sig_r, col_l, col_r, ylim, yticks) in enumerate(specs):
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0.0, color=AXIS_INK, lw=0.85, zorder=2)
        ax.bar(x - off, v_l, width=bar_w, color=col_l, edgecolor="none", zorder=3)
        ax.bar(x + off, v_r, width=bar_w, color=col_r, edgecolor="none", zorder=3)

        span = ylim[1] - ylim[0]
        for xi, val, is_sig in list(zip(x - off, v_l, sig_l)) + list(zip(x + off, v_r, sig_r)):
            if is_sig:
                dy = 0.026 * span if val >= 0 else -0.048 * span
                ax.text(xi, val + dy, "*", ha="center", va="center", fontsize=9.2, color=INK, zorder=4)

        ax.set_title(title, fontsize=8.5, fontweight="normal", pad=6)
        ax.set_xlim(-0.55, 3.55)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{t:.2f}".replace("-", "\u2212") for t in yticks], fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(MODELS, fontsize=6.7)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.tick_params(axis="y", length=2.5, width=0.6, pad=2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_color(AXIS_INK)
        ax.spines["left"].set_linewidth(0.65)
        if idx == 0:
            ax.set_ylabel("\u0394LEMOD-F1 (BM25 \u2212 None)", fontsize=8.0, labelpad=3)

    handles = [
        Patch(facecolor=POS_BLUE, edgecolor="none", label="Python (EB + Learned)"),
        Patch(facecolor=OCHRE, edgecolor="none", label="Java (EB + Learned)"),
        Patch(facecolor=NEUTRAL_GRAY, edgecolor="none", label="Java (CoT + Greedy)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.07),
        ncol=3,
        frameon=False,
        fontsize=7.8,
        handlelength=1.1,
        handleheight=0.75,
        columnspacing=1.5,
        handletextpad=0.4,
    )

    return save_figure(fig, out_dir, "fig5_rq5_recurrence", formats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce empirical manuscript figures (Figures 2, 3, and 5).")
    parser.add_argument("--figure", default="all", choices=["all", "2", "3", "5"])
    parser.add_argument("--out-dir", type=pathlib.Path, default=PKG_ROOT / "outputs" / "figures")
    parser.add_argument("--formats", default="pdf,png", help="Comma-separated output formats (default: pdf,png).")
    args = parser.parse_args()

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    builders = {"2": plot_fig2, "3": plot_fig3, "5": plot_fig5}
    selected = list(builders.keys()) if args.figure == "all" else [args.figure]
    written = []
    for key in selected:
        written.extend(builders[key](args.out_dir, formats))
    for p in written:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
