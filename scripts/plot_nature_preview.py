#!/usr/bin/env python3
"""Draw Nature-style preview figures for the VCI/Ekphrasis manuscript."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ekphrasis-cache/matplotlib")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
TEX_FIG_DIR = ROOT / "paper" / "figures"
OUT_DIR = ROOT / "analysis" / "nature_preview_figures_20260525"

COLORS = {
    "navy": "#1B2430",
    "ink": "#2F3A45",
    "gray": "#6B7280",
    "light_gray": "#EEF1F4",
    "line": "#D5DAE0",
    "teal": "#2A9D8F",
    "aqua": "#6EC6C4",
    "amber": "#E9A23B",
    "coral": "#D96C5F",
    "purple": "#7E6AAE",
    "blue": "#4C78A8",
}

FAMILY_COLORS = {
    "Abstraction": COLORS["teal"],
    "Combination": COLORS["amber"],
    "Transformation": COLORS["purple"],
    "Adaptation": COLORS["coral"],
}


def setup() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "svg", "pdf"):
        kwargs = {"bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(OUT_DIR / f"{name}.{ext}", **kwargs)
    plt.close(fig)


def panel_label(ax: plt.Axes, label: str, x: float = -0.04, y: float = 1.04) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontweight="bold", fontsize=8)


def add_card(ax: plt.Axes, xy, width, height, color, title, body="", alpha=0.11, lw=0.8):
    rect = patches.FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        ec=color,
        fc=mpl.colors.to_rgba(color, alpha),
        lw=lw,
    )
    ax.add_patch(rect)
    ax.text(xy[0] + 0.03 * width, xy[1] + height - 0.23 * height, title, fontweight="bold", color=color)
    if body:
        ax.text(xy[0] + 0.03 * width, xy[1] + 0.16 * height, body, color=COLORS["ink"], fontsize=6.5, va="bottom")


def draw_arrow(ax: plt.Axes, start, end, color=COLORS["gray"], lw=0.9):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, shrinkA=3, shrinkB=3, mutation_scale=8),
    )


def figure_1_overview() -> None:
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[0.95, 1.25], hspace=0.25, wspace=0.25)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_tasks = fig.add_subplot(gs[0, 1])
    ax_flow = fig.add_subplot(gs[1, :])

    fig.suptitle("Ekphrasis measures pre-image Visual Creative Ideation", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    ax_map.set_xlim(0, 2)
    ax_map.set_ylim(0, 2)
    ax_map.axvline(1, color=COLORS["line"], lw=1)
    ax_map.axhline(1, color=COLORS["line"], lw=1)
    ax_map.set_xticks([0.5, 1.5], ["Verbal target", "Visual target"])
    ax_map.set_yticks([0.5, 1.5], ["Artifact", "Ideation"])
    ax_map.tick_params(length=0)
    ax_map.set_title("Benchmark position", loc="left", fontweight="bold", fontsize=8)
    labels = {
        (0.5, 0.5): ("Creative writing", COLORS["gray"]),
        (1.5, 0.5): ("Image quality", COLORS["gray"]),
        (0.5, 1.5): ("Prompt fluency", COLORS["gray"]),
        (1.5, 1.5): ("VCI", COLORS["teal"]),
    }
    for (x, y), (txt, col) in labels.items():
        ax_map.add_patch(patches.Rectangle((x - 0.43, y - 0.28), 0.86, 0.56, fc=mpl.colors.to_rgba(col, 0.1), ec=col, lw=0.8))
        ax_map.text(x, y, txt, ha="center", va="center", color=col, fontweight="bold" if txt == "VCI" else "normal")
    panel_label(ax_map, "a")

    ax_tasks.axis("off")
    ax_tasks.set_xlim(0, 1)
    ax_tasks.set_ylim(0, 1)
    ax_tasks.set_title("Task families", loc="left", fontweight="bold", fontsize=8)
    cards = [
        ("Abstraction", "120", "abstract concept -> concrete image"),
        ("Combination", "90", "two sources -> fused visual entity"),
        ("Transformation", "90", "object + condition -> rewritten form"),
        ("Adaptation", "100", "applied brief -> visual strategy"),
    ]
    y0 = 0.73
    for i, (fam, n, body) in enumerate(cards):
        y = y0 - i * 0.22
        color = FAMILY_COLORS[fam]
        add_card(ax_tasks, (0.02, y), 0.23, 0.16, color, n, fam, alpha=0.12)
        ax_tasks.text(0.30, y + 0.105, fam, color=color, fontweight="bold", fontsize=8)
        ax_tasks.text(0.30, y + 0.045, body, color=COLORS["ink"], fontsize=6.5)
    ax_tasks.text(0.02, 0.02, "400 tasks, 14 models, 16,800 generated samples, 5,600 official primary responses", fontsize=6.5, color=COLORS["gray"])
    panel_label(ax_tasks, "b")

    ax_flow.axis("off")
    ax_flow.set_xlim(0, 1)
    ax_flow.set_ylim(0, 1)
    ax_flow.set_title("Measurement logic", loc="left", fontweight="bold", fontsize=8)
    nodes = [
        "Brief",
        ("Text-only\nLLM"),
        ("Core idea\n+\nVisual description"),
        ("Checklist\nA/B"),
        ("BT scores\nU / E / N"),
        ("TIG novelty\n+\nvalidation"),
    ]
    xs = np.linspace(0.07, 0.93, len(nodes))
    for idx, x in enumerate(xs):
        color = [COLORS["gray"], COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["purple"], COLORS["coral"]][idx]
        ax_flow.add_patch(patches.FancyBboxPatch((x - 0.065, 0.42), 0.13, 0.24, boxstyle="round,pad=0.012,rounding_size=0.015", fc=mpl.colors.to_rgba(color, 0.10), ec=color, lw=0.9))
        ax_flow.text(x, 0.54, nodes[idx], ha="center", va="center", fontsize=6.5, color=COLORS["ink"], fontweight="bold" if idx in (4, 5) else "normal")
        if idx < len(xs) - 1:
            draw_arrow(ax_flow, (x + 0.067, 0.54), (xs[idx + 1] - 0.067, 0.54))
    ax_flow.text(0.05, 0.22, "U and N inspect Core Idea", ha="left", fontsize=6.5, color=COLORS["gray"])
    ax_flow.text(0.38, 0.22, "E inspects Visual Description", ha="left", fontsize=6.5, color=COLORS["gray"])
    ax_flow.text(0.72, 0.22, "Human and image checks test validity", ha="left", fontsize=6.5, color=COLORS["gray"])
    panel_label(ax_flow, "c")
    save(fig, "fig1_vci_overview_preview")


def figure_2_main_results() -> None:
    df = pd.read_csv(TEX_FIG_DIR / "source_data_main_results_figures.csv")
    df = df.sort_values("overall_z", ascending=False).reset_index(drop=True)
    cmap = LinearSegmentedColormap.from_list("vci_div", [COLORS["coral"], "#F7F7F7", COLORS["teal"]])
    norm = Normalize(vmin=-2.4, vmax=1.7)

    fig = plt.figure(figsize=(7.4, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.62, 1.0], wspace=0.22)
    ax_rank = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_scatter = fig.add_subplot(gs[0, 2])
    fig.suptitle("Official VCI scores separate model signatures", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    y = np.arange(len(df))
    colors = [COLORS["teal"] if v > 0.65 else COLORS["blue"] if v > 0.25 else COLORS["coral"] if v < -0.8 else COLORS["gray"] for v in df["overall_z"]]
    ax_rank.axvline(0, color=COLORS["line"], lw=0.9)
    ax_rank.scatter(df["overall_z"], y, s=38, c=colors, edgecolor="white", lw=0.6, zorder=3)
    for yi, row in enumerate(df.itertuples()):
        ax_rank.plot([0, row.overall_z], [yi, yi], color=mpl.colors.to_rgba(colors[yi], 0.55), lw=1.2, zorder=2)
    ax_rank.set_yticks(y, df["model"])
    ax_rank.invert_yaxis()
    ax_rank.set_xlabel("Overall VCI z-score")
    ax_rank.set_title("Leaderboard", loc="left", fontweight="bold", fontsize=8)
    ax_rank.grid(axis="x", color=COLORS["light_gray"], lw=0.7)
    ax_rank.set_xlim(-1.95, 1.35)
    panel_label(ax_rank, "a")

    dims = ["usefulness_z", "expressiveness_z", "novelty_z"]
    mat = df[dims].to_numpy()
    ax_heat.imshow(mat, aspect="auto", cmap=cmap, norm=norm)
    ax_heat.set_xticks(range(3), ["U", "E", "N"])
    ax_heat.set_yticks([])
    ax_heat.set_title("Dimension profile", loc="left", fontweight="bold", fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax_heat.text(j, i, f"{val:+.1f}", ha="center", va="center", fontsize=5.7, color=COLORS["ink"])
    for sp in ax_heat.spines.values():
        sp.set_visible(False)
    panel_label(ax_heat, "b")

    plot_df = df.sort_values("overall_z", ascending=False)
    sizes = 55 + (plot_df["overall_z"] - plot_df["overall_z"].min()) / (plot_df["overall_z"].max() - plot_df["overall_z"].min()) * 130
    ax_scatter.axhline(0, color=COLORS["line"], lw=0.9)
    ax_scatter.axvline(0, color=COLORS["line"], lw=0.9)
    ax_scatter.scatter(plot_df["usefulness_centered_rank"], plot_df["novelty_centered_rank"], s=sizes, c=plot_df["overall_z"], cmap=cmap, norm=Normalize(-1.7, 1.0), ec="white", lw=0.7)
    label_models = {"GPT-5.4", "Gemini-3.1 Pro", "Kimi-K2.6", "Grok-4.3", "Llama-4-Mav", "Qwen3-8B"}
    for row in plot_df.itertuples():
        if row.model in label_models:
            ax_scatter.text(row.usefulness_centered_rank + 2, row.novelty_centered_rank + 2, row.model, fontsize=5.8)
    ax_scatter.set_xlabel("Usefulness centered rank")
    ax_scatter.set_ylabel("Novelty centered rank")
    ax_scatter.set_title("Usefulness vs novelty", loc="left", fontweight="bold", fontsize=8)
    ax_scatter.set_xlim(-58, 58)
    ax_scatter.set_ylim(-58, 58)
    ax_scatter.grid(color=COLORS["light_gray"], lw=0.7)
    ax_scatter.text(46, 51, "useful + novel", ha="right", va="top", fontsize=6, color=COLORS["teal"])
    ax_scatter.text(46, -52, "useful but cliched", ha="right", va="bottom", fontsize=6, color=COLORS["coral"])
    panel_label(ax_scatter, "c")
    save(fig, "fig2_main_results_preview")


def figure_3_dimension_family() -> None:
    corr = pd.read_csv(TEX_FIG_DIR / "source_data_dimension_coupling.csv", index_col=0)
    resid = pd.read_csv(TEX_FIG_DIR / "source_data_task_family_residuals.csv", index_col=0)
    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.9, 1.25], wspace=0.35)
    ax_corr = fig.add_subplot(gs[0, 0])
    ax_resid = fig.add_subplot(gs[0, 1])
    fig.suptitle("VCI dimensions are related but not redundant", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    cmap_corr = LinearSegmentedColormap.from_list("corr", ["#F1F3F5", COLORS["teal"]])
    im = ax_corr.imshow(corr.values, vmin=0.45, vmax=1.0, cmap=cmap_corr)
    ax_corr.set_xticks(range(3), corr.columns)
    ax_corr.set_yticks(range(3), corr.index)
    ax_corr.set_title("Dimension coupling", loc="left", fontweight="bold", fontsize=8)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax_corr.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7, fontweight="bold" if i == j else "normal")
    for sp in ax_corr.spines.values():
        sp.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman rho", fontsize=6)
    cbar.ax.tick_params(labelsize=6)
    panel_label(ax_corr, "a", y=1.10)

    cmap_res = LinearSegmentedColormap.from_list("res", [COLORS["coral"], "#FFFFFF", COLORS["teal"]])
    im2 = ax_resid.imshow(resid.values, vmin=-9, vmax=9, cmap=cmap_res, aspect="auto")
    ax_resid.set_xticks(range(3), resid.columns)
    ax_resid.set_yticks(range(len(resid.index)), resid.index)
    ax_resid.set_title("Task-family residuals", loc="left", fontweight="bold", fontsize=8)
    for i in range(resid.shape[0]):
        for j in range(resid.shape[1]):
            val = resid.values[i, j]
            ax_resid.text(j, i, f"{val:+.0f}", ha="center", va="center", fontsize=7, color=COLORS["ink"])
    for sp in ax_resid.spines.values():
        sp.set_visible(False)
    cbar2 = fig.colorbar(im2, ax=ax_resid, fraction=0.046, pad=0.04)
    cbar2.set_label("Centered residual", fontsize=6)
    cbar2.ax.tick_params(labelsize=6)
    ax_resid.text(0.02, -0.18, "Combination is below average across dimensions; Transformation is strongest for U and N.", transform=ax_resid.transAxes, fontsize=6.5, color=COLORS["gray"])
    panel_label(ax_resid, "b", y=1.10)
    save(fig, "fig3_dimension_family_preview")


def figure_4_reliability() -> None:
    dims = ["U", "E", "N"]
    repair = np.array([0.41, 1.01, 1.36])
    tie = np.array([13.26, 9.90, 10.28])
    abias = np.array([9.9, 11.8, 3.9])
    swap_rank = np.array([0.974, 0.991, 0.991])
    winner_longer = np.array([0.591, 0.668, 0.564])
    duplicate = np.array([np.nan, 0.675, 0.765])

    text_pkg = ROOT / "outputs" / "text_tig_annotation_package_20260525" / "package_summary.json"
    cross_pkg = ROOT / "outputs" / "cross_modal_annotation_package_20260525" / "package_summary.json"
    text_counts = json.loads(text_pkg.read_text()) if text_pkg.exists() else {}
    cross_counts = json.loads(cross_pkg.read_text()) if cross_pkg.exists() else {}

    fig = plt.figure(figsize=(7.2, 4.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.45, wspace=0.38)
    ax_rates = fig.add_subplot(gs[0, 0])
    ax_stab = fig.add_subplot(gs[0, 1])
    ax_scale = fig.add_subplot(gs[1, 0])
    ax_readout = fig.add_subplot(gs[1, 1])
    fig.suptitle("Reliability checks make the scalable evaluator auditable", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    x = np.arange(len(dims))
    ax_rates.plot(x, repair, marker="o", color=COLORS["teal"], label="JSON repair")
    ax_rates.plot(x, tie, marker="o", color=COLORS["amber"], label="Tie rate")
    ax_rates.plot(x, abias, marker="o", color=COLORS["coral"], label="A-position bias")
    ax_rates.set_xticks(x, dims)
    ax_rates.set_ylabel("Percent / percentage points")
    ax_rates.set_title("Format and order diagnostics", loc="left", fontweight="bold", fontsize=8)
    ax_rates.grid(axis="y", color=COLORS["light_gray"], lw=0.7)
    ax_rates.legend(frameon=False, fontsize=6, loc="upper left")
    panel_label(ax_rates, "a")

    ax_stab.plot(x, swap_rank, marker="o", color=COLORS["teal"], label="Swap BT rank corr.")
    ax_stab.plot(x, winner_longer, marker="o", color=COLORS["coral"], label="Winner-longer rate")
    ax_stab.plot(x, duplicate, marker="o", color=COLORS["purple"], label="Duplicate consistency")
    ax_stab.set_xticks(x, dims)
    ax_stab.set_ylim(0.45, 1.03)
    ax_stab.set_ylabel("Rate or correlation")
    ax_stab.set_title("Stability and residual confounds", loc="left", fontweight="bold", fontsize=8)
    ax_stab.grid(axis="y", color=COLORS["light_gray"], lw=0.7)
    ax_stab.legend(frameon=False, fontsize=6, loc="lower right")
    panel_label(ax_stab, "b")

    labels = ["Text validation", "TIG audit", "Faithfulness", "Image pairs"]
    values = [
        text_counts.get("text_validation_rows", 720),
        text_counts.get("tig_audit_rows", 300),
        cross_counts.get("faithfulness_rows", 240),
        cross_counts.get("preference_rows", 160),
    ]
    bars = ax_scale.barh(np.arange(len(labels)), values, color=[COLORS["blue"], COLORS["purple"], COLORS["teal"], COLORS["amber"]], alpha=0.9)
    ax_scale.set_yticks(np.arange(len(labels)), labels)
    ax_scale.invert_yaxis()
    ax_scale.set_xlabel("Rows / items")
    ax_scale.set_title("Validation package scale", loc="left", fontweight="bold", fontsize=8)
    ax_scale.grid(axis="x", color=COLORS["light_gray"], lw=0.7)
    for bar, val in zip(bars, values):
        ax_scale.text(val + 12, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=6.5)
    panel_label(ax_scale, "c")

    ax_readout.axis("off")
    ax_readout.set_xlim(0, 1)
    ax_readout.set_ylim(0, 1)
    ax_readout.set_title("Main reliability message", loc="left", fontweight="bold", fontsize=8)
    messages = [
        ("Low parser intervention", "JSON repair <= 1.36%", COLORS["teal"]),
        ("Stable ranking under swaps", "rank corr. >= 0.974", COLORS["blue"]),
        ("Residual length confound", "winner-longer strongest for E", COLORS["coral"]),
        ("Human/image validation", "report after labels complete", COLORS["purple"]),
    ]
    for i, (head, body, col) in enumerate(messages):
        y0 = 0.78 - i * 0.22
        add_card(ax_readout, (0.02, y0), 0.94, 0.16, col, head, body, alpha=0.10)
    panel_label(ax_readout, "d")
    save(fig, "fig4_reliability_validation_preview")


def read_image_square(path: Path, size: int = 420) -> Image.Image:
    img = Image.open(path).convert("RGB")
    img = ImageOps.fit(img, (size, size), method=Image.Resampling.LANCZOS)
    return img


def figure_5_cross_modal() -> None:
    map_path = ROOT / "outputs" / "cross_modal_annotation_package_20260525" / "admin_image_mapping.csv"
    package_dir = ROOT / "outputs" / "cross_modal_annotation_package_20260525"
    mapping = pd.read_csv(map_path) if map_path.exists() else pd.DataFrame()
    selected = []
    if not mapping.empty:
        for fam in ["abstraction", "combination", "transformation", "adaption"]:
            sub = mapping[mapping["task_type"].astype(str).str.lower() == fam]
            if not sub.empty:
                selected.append(sub.iloc[0])
        if len(selected) < 6:
            for _, row in mapping.head(6).iterrows():
                selected.append(row)
        selected = selected[:6]

    fig = plt.figure(figsize=(7.4, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.15], width_ratios=[1.05, 1.25], hspace=0.28, wspace=0.25)
    ax_pipe = fig.add_subplot(gs[0, 0])
    ax_agree = fig.add_subplot(gs[0, 1])
    ax_imgs = fig.add_subplot(gs[1, :])
    fig.suptitle("Cross-modal grounding tests whether text-level VCI survives rendering", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    ax_pipe.axis("off")
    ax_pipe.set_xlim(0, 1)
    ax_pipe.set_ylim(0, 1)
    ax_pipe.set_title("Protocol", loc="left", fontweight="bold", fontsize=8)
    nodes = [("Text plan", COLORS["blue"]), ("T2I render", COLORS["teal"]), ("Faithfulness\ngate", COLORS["amber"]), ("Blind image\npreference", COLORS["purple"])]
    xs = [0.12, 0.38, 0.64, 0.88]
    for i, ((txt, col), x) in enumerate(zip(nodes, xs)):
        ax_pipe.add_patch(patches.FancyBboxPatch((x - 0.09, 0.40), 0.18, 0.25, boxstyle="round,pad=0.012,rounding_size=0.015", fc=mpl.colors.to_rgba(col, 0.10), ec=col, lw=0.9))
        ax_pipe.text(x, 0.525, txt, ha="center", va="center", fontsize=6.4, fontweight="bold", color=COLORS["ink"])
        if i < len(xs) - 1:
            draw_arrow(ax_pipe, (x + 0.09, 0.525), (xs[i + 1] - 0.09, 0.525))
    panel_label(ax_pipe, "a")

    ax_agree.set_title("Agreement readout", loc="left", fontweight="bold", fontsize=8)
    ax_agree.axhline(0.5, color=COLORS["line"], lw=0.9)
    ax_agree.axvline(0, color=COLORS["line"], lw=0.9)
    ax_agree.set_xlim(-2, 2)
    ax_agree.set_ylim(0, 1)
    ax_agree.set_xlabel("Text-level BT difference")
    ax_agree.set_ylabel("Image preference rate")
    ax_agree.grid(color=COLORS["light_gray"], lw=0.7)
    ax_agree.text(0.03, 0.93, "Filled after image-level labels", transform=ax_agree.transAxes, fontsize=6.5, color=COLORS["gray"])
    ax_agree.text(0.60, 0.08, "rho / tau / pairwise agreement", transform=ax_agree.transAxes, fontsize=6.5, color=COLORS["gray"])
    panel_label(ax_agree, "b")

    ax_imgs.axis("off")
    ax_imgs.set_title("Rendered image pool examples", loc="left", fontweight="bold", fontsize=8)
    ax_imgs.set_xlim(0, 6)
    ax_imgs.set_ylim(0, 1)
    for i, row in enumerate(selected[:6]):
        path = package_dir / str(row["image_file"])
        x0 = i + 0.05
        if path.exists():
            img = np.asarray(read_image_square(path, 400))
            ax_imgs.imshow(img, extent=(x0, x0 + 0.84, 0.14, 0.98), zorder=1)
        else:
            ax_imgs.add_patch(patches.Rectangle((x0, 0.14), 0.84, 0.84, fc=COLORS["light_gray"], ec=COLORS["line"]))
        fam = str(row.get("task_type", "")).capitalize()
        tier = str(row.get("model_tier", ""))
        ax_imgs.text(x0, 0.07, f"{fam}\n{tier}", fontsize=5.7, va="top", color=COLORS["ink"])
    panel_label(ax_imgs, "c")
    save(fig, "fig5_cross_modal_preview")


def main() -> None:
    setup()
    figure_1_overview()
    figure_2_main_results()
    figure_3_dimension_family()
    figure_4_reliability()
    figure_5_cross_modal()
    print(OUT_DIR)
    for p in sorted(OUT_DIR.glob("*.png")):
        print(p)


if __name__ == "__main__":
    main()
