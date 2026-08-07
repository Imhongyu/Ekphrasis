#!/usr/bin/env python3
"""Generate data-driven manuscript figures and LaTeX tables for VCI/Ekphrasis."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-vci-data-driven")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd
import openpyxl


ROOT = Path(__file__).resolve().parents[1]
TEX_FIG_DIR = ROOT / "paper" / "figures"
RUN_DIR = ROOT / "final_complete_experiment_clean_data" / "data" / "runs" / "final_primary_activebt_400"
CLEAN_XLSX = ROOT / "final_complete_experiment_clean_data" / "clean_generation_dataset.xlsx"
TOKEN_ROWS = ROOT / "analysis" / "figures" / "token_length_distributions_20260524" / "final_complete_clean_data" / "token_lengths_official_extracted_all.csv"
OUT = ROOT / "analysis" / "data_driven_figures_tables_20260525"
FIG_DIR = OUT / "figures"
TABLE_DIR = OUT / "tables"
SOURCE_DIR = OUT / "source_data"

COLORS = {
    "ink": "#2F3A45",
    "gray": "#6B7280",
    "light": "#EEF1F4",
    "line": "#D5DAE0",
    "teal": "#2A9D8F",
    "blue": "#4C78A8",
    "amber": "#E9A23B",
    "coral": "#D96C5F",
    "purple": "#7E6AAE",
}

FAMILY_DISPLAY = {
    "abstraction": "Abstraction",
    "combination": "Combination",
    "transformation": "Transformation",
    "adaption": "Adaptation",
}

FAMILY_COLORS = {
    "Abstraction": COLORS["teal"],
    "Combination": COLORS["amber"],
    "Transformation": COLORS["purple"],
    "Adaptation": COLORS["coral"],
}

MODEL_DISPLAY = {
    "gemini-3.1-pro-preview-openrouter": "Gemini-3.1 Pro",
    "gpt-5.4-openrouter": "GPT-5.4",
    "claude-opus-4.7-openrouter": "Claude-4.7",
    "deepseek-v4-pro-openrouter": "DeepSeek-V4",
    "kimi-k2.6-openrouter": "Kimi-K2.6",
    "deepseek-r1-openrouter": "DeepSeek-R1",
    "grok-4.3-openrouter": "Grok-4.3",
    "glm-5.1-openrouter": "GLM-5.1",
    "qwen3.6-max-preview-openrouter": "Qwen3.6-Max",
    "minimax-m2.7-openrouter": "MiniMax-M2.7",
    "qwen3-8b-openrouter": "Qwen3-8B",
    "llama-3.1-8b-instruct-openrouter": "Llama-3.1-8B",
    "phi-4-openrouter": "Phi-4",
    "llama-4-maverick-openrouter": "Llama-4-Mav",
}


def setup() -> None:
    for d in (FIG_DIR, TABLE_DIR, SOURCE_DIR):
        d.mkdir(parents=True, exist_ok=True)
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


def save_figure(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "svg", "pdf"):
        kwargs = {"bbox_inches": "tight"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(FIG_DIR / f"{name}.{ext}", **kwargs)
    plt.close(fig)


def panel_label(ax: plt.Axes, label: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")


def escape_latex(value) -> str:
    s = "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for a, b in repl.items():
        s = s.replace(a, b)
    return s


def write_latex_table(
    df: pd.DataFrame,
    path: Path,
    caption: str,
    label: str,
    align: str | None = None,
    small: str = r"\small",
) -> None:
    align = align or ("l" + "r" * (len(df.columns) - 1))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        small,
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.08}",
        rf"\begin{{tabular}}{{@{{}}{align}@{{}}}}",
        r"\toprule",
        " & ".join(rf"\textbf{{{escape_latex(c)}}}" for c in df.columns) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(" & ".join(escape_latex(v) for v in row.tolist()) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{escape_latex(caption)}}}",
            rf"\label{{{label}}}",
            r"\end{table}",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def read_xlsx_sheet(path: Path, sheet_name: str) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    wb.close()
    header = [str(v) if v is not None else "" for v in rows[0]]
    data = [list(r) for r in rows[1:]]
    return pd.DataFrame(data, columns=header)


def load_official_tasks() -> pd.DataFrame:
    official = read_xlsx_sheet(CLEAN_XLSX, "Official Extracted")
    tasks = official[["task_id", "task_type", "task_subtype"]].drop_duplicates("task_id").copy()
    tasks["family"] = tasks["task_type"].map(FAMILY_DISPLAY)
    tasks["subtype_clean"] = tasks["task_subtype"].astype(str).str.replace(
        "Commercial Communication \\(Commercial Communication\\)", "Commercial Communication", regex=True
    )
    tasks["subtype_display"] = (
        tasks["subtype_clean"]
        .str.replace("_", " ", regex=False)
        .str.replace("abstract abstract", "abstract-abstract", regex=False)
        .str.replace("abstract concrete", "abstract-concrete", regex=False)
        .str.replace("concrete concrete", "concrete-concrete", regex=False)
    )
    return tasks


def plot_task_distribution() -> None:
    tasks = load_official_tasks()
    family_order = ["Abstraction", "Combination", "Transformation", "Adaptation"]
    fam_counts = tasks["family"].value_counts().reindex(family_order).reset_index()
    fam_counts.columns = ["Family", "Tasks"]
    fam_counts["Share"] = fam_counts["Tasks"] / fam_counts["Tasks"].sum() * 100
    fam_counts["Official responses"] = fam_counts["Tasks"] * 14
    fam_counts["Generated samples"] = fam_counts["Tasks"] * 14 * 3
    fam_counts.to_csv(SOURCE_DIR / "source_data_task_family_counts.csv", index=False)

    subtype = tasks.groupby(["family", "subtype_clean", "subtype_display"]).size().reset_index(name="Tasks")
    subtype["family"] = pd.Categorical(subtype["family"], categories=family_order, ordered=True)
    subtype = subtype.sort_values(["family", "subtype_clean"])
    subtype.to_csv(SOURCE_DIR / "source_data_subtype_counts.csv", index=False)

    fig = plt.figure(figsize=(8.0, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.68, 1.55], wspace=0.48)
    ax_fam = fig.add_subplot(gs[0, 0])
    ax_sub = fig.add_subplot(gs[0, 1])
    fig.suptitle("Benchmark task distribution", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    y = np.arange(len(fam_counts))
    colors = [FAMILY_COLORS[f] for f in fam_counts["Family"]]
    bars = ax_fam.barh(y, fam_counts["Tasks"], color=colors, alpha=0.92)
    ax_fam.set_yticks(y, fam_counts["Family"])
    ax_fam.invert_yaxis()
    ax_fam.set_xlabel("Tasks")
    ax_fam.set_title("Family counts", loc="left", fontsize=8, fontweight="bold")
    ax_fam.grid(axis="x", color=COLORS["light"], lw=0.7)
    for bar, n, share in zip(bars, fam_counts["Tasks"], fam_counts["Share"]):
        ax_fam.text(n - 2, bar.get_y() + bar.get_height() / 2, f"{n} ({share:.1f}%)", va="center", ha="right", fontsize=6.5, color="white")
    ax_fam.set_xlim(0, 135)
    panel_label(ax_fam, "a")

    subtype_plot = subtype.copy()
    subtype_plot["Label"] = subtype_plot["family"].astype(str) + " | " + subtype_plot["subtype_display"]
    ypos = np.arange(len(subtype_plot))
    sub_colors = [FAMILY_COLORS[str(f)] for f in subtype_plot["family"]]
    ax_sub.barh(ypos, subtype_plot["Tasks"], color=sub_colors, alpha=0.85)
    ax_sub.set_yticks(ypos, subtype_plot["subtype_display"])
    ax_sub.invert_yaxis()
    ax_sub.set_xlabel("Tasks")
    ax_sub.set_title("Subtype counts", loc="left", fontsize=8, fontweight="bold")
    ax_sub.grid(axis="x", color=COLORS["light"], lw=0.7)
    for yi, n in zip(ypos, subtype_plot["Tasks"]):
        ax_sub.text(n + 0.5, yi, str(n), va="center", fontsize=5.8)
    ax_sub.set_xlim(0, max(subtype_plot["Tasks"]) + 6)
    panel_label(ax_sub, "b")
    save_figure(fig, "fig_task_distribution_data")

    table = fam_counts.copy()
    table["Share"] = table["Share"].map(lambda x: f"{x:.1f}%")
    write_latex_table(
        table[["Family", "Tasks", "Share", "Official responses", "Generated samples"]],
        TABLE_DIR / "tab_task_family_distribution.tex",
        "Task-family distribution and generated-response accounting.",
        "tab:data-task-family-distribution",
        align="lrrrr",
    )

    subtype_table = subtype[["family", "subtype_display", "Tasks"]].copy()
    subtype_table["family"] = subtype_table["family"].astype(str)
    subtype_table.columns = ["Family", "Subtype", "Tasks"]
    write_latex_table(
        subtype_table,
        TABLE_DIR / "tab_subtype_distribution.tex",
        "Subtype distribution in the 400-task benchmark.",
        "tab:data-subtype-distribution",
        align="llr",
        small=r"\scriptsize",
    )


def plot_main_scores() -> None:
    scores = pd.read_csv(RUN_DIR / "primary_activebt_model_scores.csv")
    scores["Model"] = scores["model"].map(MODEL_DISPLAY).fillna(scores["model"])
    scores = scores.sort_values("overall_rank").reset_index(drop=True)
    scores.to_csv(SOURCE_DIR / "source_data_primary_activebt_model_scores.csv", index=False)

    fig = plt.figure(figsize=(7.6, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 0.72, 1.0], wspace=0.25)
    ax_overall = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[0, 1])
    ax_scatter = fig.add_subplot(gs[0, 2])
    fig.suptitle("Official active-BT model scores", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    y = np.arange(len(scores))
    colors = [COLORS["teal"] if r <= 5 else COLORS["blue"] if r <= 10 else COLORS["coral"] for r in scores["overall_rank"]]
    ax_overall.scatter(scores["overall_vci"], y, s=36, c=colors, edgecolor="white", lw=0.6, zorder=3)
    for yi, row in scores.iterrows():
        ax_overall.plot([50, row["overall_vci"]], [yi, yi], color=mpl.colors.to_rgba(colors[yi], 0.55), lw=1.1)
    ax_overall.axvline(50, color=COLORS["line"], lw=0.9)
    ax_overall.set_yticks(y, scores["Model"])
    ax_overall.invert_yaxis()
    ax_overall.set_xlabel("Overall VCI score")
    ax_overall.set_title("Overall ranking", loc="left", fontsize=8, fontweight="bold")
    ax_overall.grid(axis="x", color=COLORS["light"], lw=0.7)
    ax_overall.set_xlim(10, 82)
    panel_label(ax_overall, "a")

    mat = scores[["usefulness_score", "expressiveness_score", "novelty_score"]].to_numpy()
    cmap = LinearSegmentedColormap.from_list("score", [COLORS["coral"], "#F7F7F7", COLORS["teal"]])
    ax_heat.imshow(mat, cmap=cmap, vmin=10, vmax=80, aspect="auto")
    ax_heat.set_xticks(range(3), ["U", "E", "N"])
    ax_heat.set_yticks([])
    ax_heat.set_title("Dimension scores", loc="left", fontsize=8, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax_heat.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=5.7)
    for spine in ax_heat.spines.values():
        spine.set_visible(False)
    panel_label(ax_heat, "b")

    size = 40 + (scores["overall_vci"] - scores["overall_vci"].min()) / (scores["overall_vci"].max() - scores["overall_vci"].min()) * 130
    ax_scatter.scatter(
        scores["usefulness_score"],
        scores["novelty_score"],
        s=size,
        c=scores["overall_vci"],
        cmap=cmap,
        norm=Normalize(20, 70),
        ec="white",
        lw=0.7,
    )
    ax_scatter.axhline(scores["novelty_score"].median(), color=COLORS["line"], lw=0.9)
    ax_scatter.axvline(scores["usefulness_score"].median(), color=COLORS["line"], lw=0.9)
    label_models = {"Gemini-3.1 Pro", "GPT-5.4", "Kimi-K2.6", "Grok-4.3", "Llama-4-Mav", "Qwen3-8B"}
    for _, row in scores.iterrows():
        if row["Model"] in label_models:
            ax_scatter.text(row["usefulness_score"] + 1.0, row["novelty_score"] + 1.0, row["Model"], fontsize=5.8)
    ax_scatter.set_xlabel("Usefulness score")
    ax_scatter.set_ylabel("Novelty score")
    ax_scatter.set_title("Usefulness-Novelty tradeoff", loc="left", fontsize=8, fontweight="bold")
    ax_scatter.grid(color=COLORS["light"], lw=0.7)
    ax_scatter.set_xlim(10, 84)
    ax_scatter.set_ylim(8, 82)
    panel_label(ax_scatter, "c")
    save_figure(fig, "fig_main_scores_data")

    table_raw = scores[
        [
            "overall_rank",
            "Model",
            "overall_vci",
            "usefulness_score",
            "expressiveness_score",
            "novelty_score",
        ]
    ].copy()
    table_raw.columns = ["Rank", "Model", "Overall", "U", "E", "N"]
    for c in ["Overall", "U", "E", "N"]:
        table_raw[c] = table_raw[c].map(lambda x: f"{x:.1f}")
    write_latex_table(
        table_raw,
        TABLE_DIR / "tab_main_leaderboard_raw_scores.tex",
        "Official active-BT leaderboard. Scores are BT-derived expected-winrate scores on a 0--100 scale.",
        "tab:data-main-leaderboard-raw",
        align="rlrrrr",
        small=r"\footnotesize",
    )

    z = pd.read_csv(TEX_FIG_DIR / "source_data_main_results_figures.csv").sort_values("overall_rank")
    z_table = z[["overall_rank", "model", "overall_z", "usefulness_z", "expressiveness_z", "novelty_z"]].copy()
    z_table.columns = ["Rank", "Model", "Overall z", "U z", "E z", "N z"]
    for c in ["Overall z", "U z", "E z", "N z"]:
        z_table[c] = z_table[c].map(lambda x: f"{x:+.2f}")
    write_latex_table(
        z_table,
        TABLE_DIR / "tab_main_leaderboard_zscores.tex",
        "Official active-BT leaderboard with standardized dimension scores.",
        "tab:data-main-leaderboard-z",
        align="rlrrrr",
        small=r"\footnotesize",
    )


def plot_dimension_family() -> None:
    corr = pd.read_csv(TEX_FIG_DIR / "source_data_dimension_coupling.csv", index_col=0)
    resid = pd.read_csv(TEX_FIG_DIR / "source_data_task_family_residuals.csv", index_col=0)
    corr.to_csv(SOURCE_DIR / "source_data_dimension_correlation.csv")
    resid.to_csv(SOURCE_DIR / "source_data_task_family_residuals.csv")

    fig = plt.figure(figsize=(7.2, 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.85, 1.2], wspace=0.36)
    ax_corr = fig.add_subplot(gs[0, 0])
    ax_resid = fig.add_subplot(gs[0, 1])
    fig.suptitle("Dimension coupling and task-family residuals", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    cmap_corr = LinearSegmentedColormap.from_list("corr", ["#F1F3F5", COLORS["teal"]])
    im = ax_corr.imshow(corr.values, vmin=0.45, vmax=1.0, cmap=cmap_corr)
    ax_corr.set_xticks(range(3), corr.columns)
    ax_corr.set_yticks(range(3), corr.index)
    ax_corr.set_title("Spearman correlation", loc="left", fontsize=8, fontweight="bold")
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax_corr.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    for spine in ax_corr.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=6)
    panel_label(ax_corr, "a", y=1.08)

    cmap_res = LinearSegmentedColormap.from_list("res", [COLORS["coral"], "#FFFFFF", COLORS["teal"]])
    im2 = ax_resid.imshow(resid.values, vmin=-9, vmax=9, cmap=cmap_res, aspect="auto")
    ax_resid.set_xticks(range(3), resid.columns)
    ax_resid.set_yticks(range(len(resid.index)), resid.index)
    ax_resid.set_title("Task-family residual", loc="left", fontsize=8, fontweight="bold")
    for i in range(resid.shape[0]):
        for j in range(resid.shape[1]):
            ax_resid.text(j, i, f"{resid.values[i, j]:+g}", ha="center", va="center", fontsize=7)
    for spine in ax_resid.spines.values():
        spine.set_visible(False)
    cbar2 = fig.colorbar(im2, ax=ax_resid, fraction=0.046, pad=0.04)
    cbar2.ax.tick_params(labelsize=6)
    panel_label(ax_resid, "b", y=1.08)
    save_figure(fig, "fig_dimension_family_data")

    corr_table = corr.reset_index().rename(columns={"index": "Dimension"})
    for c in corr.columns:
        corr_table[c] = corr_table[c].map(lambda x: f"{x:.2f}")
    write_latex_table(
        corr_table,
        TABLE_DIR / "tab_dimension_correlation.tex",
        "Spearman correlations among standardized VCI dimension scores.",
        "tab:data-dimension-correlation",
        align="lrrr",
    )

    resid_table = resid.reset_index().rename(columns={"index": "Family"})
    for c in ["U", "E", "N"]:
        resid_table[c] = resid_table[c].map(lambda x: f"{x:+.0f}")
    write_latex_table(
        resid_table,
        TABLE_DIR / "tab_task_family_residuals.tex",
        "Task-family residuals after subtracting each dimension mean.",
        "tab:data-task-family-residuals",
        align="lrrr",
    )


def plot_output_length_qc() -> None:
    rows = pd.read_csv(TOKEN_ROWS)
    rows["Family"] = rows["task_type"].map(FAMILY_DISPLAY)
    rows["Model"] = rows["model_id"].map(MODEL_DISPLAY).fillna(rows["model"])
    rows.to_csv(SOURCE_DIR / "source_data_official_output_token_lengths.csv", index=False)

    family_order = ["Abstraction", "Combination", "Transformation", "Adaptation"]
    model_med = rows.groupby("Model", as_index=False).agg(
        idea_median=("idea_tokens", "median"),
        visual_median=("visual_tokens", "median"),
        total_median=("total_tokens", "median"),
    )
    score_order = pd.read_csv(RUN_DIR / "primary_activebt_model_scores.csv")
    score_order["Model"] = score_order["model"].map(MODEL_DISPLAY).fillna(score_order["model"])
    order = score_order.sort_values("overall_rank")["Model"].tolist()
    model_med["Model"] = pd.Categorical(model_med["Model"], categories=order, ordered=True)
    model_med = model_med.sort_values("Model")
    model_med.to_csv(SOURCE_DIR / "source_data_output_length_model_medians.csv", index=False)

    fig = plt.figure(figsize=(8.2, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.8, 0.8, 1.2], wspace=0.56)
    ax_idea = fig.add_subplot(gs[0, 0])
    ax_visual = fig.add_subplot(gs[0, 1])
    ax_model = fig.add_subplot(gs[0, 2])
    fig.suptitle("Official extracted output length diagnostics", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    def box_by_family(ax, col, title, ylabel):
        data = [rows.loc[rows["Family"] == fam, col].dropna().values for fam in family_order]
        bp = ax.boxplot(data, vert=True, widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": COLORS["ink"], "lw": 1})
        for patch, fam in zip(bp["boxes"], family_order):
            patch.set_facecolor(mpl.colors.to_rgba(FAMILY_COLORS[fam], 0.35))
            patch.set_edgecolor(FAMILY_COLORS[fam])
        for key in ["whiskers", "caps"]:
            for item in bp[key]:
                item.set_color(COLORS["gray"])
                item.set_linewidth(0.8)
        ax.set_xticks(range(1, len(family_order) + 1), ["Abs", "Comb", "Trans", "Adap"])
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
        ax.grid(axis="y", color=COLORS["light"], lw=0.7)

    box_by_family(ax_idea, "idea_tokens", "Core Idea", "Tokens")
    panel_label(ax_idea, "a")
    box_by_family(ax_visual, "visual_tokens", "Visual Description", "Tokens")
    panel_label(ax_visual, "b")

    y = np.arange(len(model_med))
    ax_model.barh(y, model_med["total_median"], color=COLORS["blue"], alpha=0.75)
    ax_model.set_yticks(y, model_med["Model"])
    ax_model.invert_yaxis()
    ax_model.set_xlabel("Median total tokens")
    ax_model.set_title("Model median length", loc="left", fontsize=8, fontweight="bold")
    ax_model.grid(axis="x", color=COLORS["light"], lw=0.7)
    ax_model.tick_params(axis="y", labelsize=6.5)
    ax_model.set_xlim(0, 215)
    for yi, val in zip(y, model_med["total_median"]):
        ax_model.text(val + 2, yi, f"{val:.0f}", va="center", fontsize=5.7)
    panel_label(ax_model, "c")
    save_figure(fig, "fig_output_length_qc_data")

    length_table = model_med.copy()
    length_table.columns = ["Model", "Core median", "Visual median", "Total median"]
    for c in ["Core median", "Visual median", "Total median"]:
        length_table[c] = length_table[c].map(lambda x: f"{x:.0f}")
    write_latex_table(
        length_table,
        TABLE_DIR / "tab_output_length_by_model.tex",
        "Median token lengths for official extracted outputs.",
        "tab:data-output-length-by-model",
        align="lrrr",
        small=r"\scriptsize",
    )


def plot_reliability() -> None:
    report = json.loads((RUN_DIR / "reliability_diagnostics_report.json").read_text())
    dims = ["usefulness", "expressiveness", "novelty"]
    dlabel = {"usefulness": "U", "expressiveness": "E", "novelty": "N"}
    primary = []
    for d in dims:
        rec = report["primary_pairwise"][d]
        order = report["order_effects"][d]
        primary.append(
            {
                "Dimension": dlabel[d],
                "Comparisons": rec["comparison_count"],
                "JSON repair (%)": rec["json_repair_rate"] * 100,
                "Tie rate (%)": rec["tie_rate"] * 100,
                "A-win minus B-win (pp)": (rec["a_win_rate_including_ties"] - rec["b_win_rate_including_ties"]) * 100,
                "Winner longer": rec["winner_longer_rate"],
                "Swap decisive consistency": order["decisive_model_winner_stability"],
                "Swap flip rate (%)": order["decisive_flip_rate"] * 100,
            }
        )
    rel = pd.DataFrame(primary)
    rel.to_csv(SOURCE_DIR / "source_data_reliability_primary.csv", index=False)

    aux_rows = []
    for judge, vals in report["auxiliary_rank_correlations"].items():
        judge_name = "GPT-5.4-mini" if "gpt" in judge else "Claude-Sonnet-4.6"
        for d in dims:
            aux_rows.append({"Judge": judge_name, "Dimension": dlabel[d], "Spearman": vals[d]["spearman_bt_skill"]})
    aux = pd.DataFrame(aux_rows)
    aux.to_csv(SOURCE_DIR / "source_data_auxiliary_rank_correlations.csv", index=False)

    dup = report["doublecheck_duplicate_consistency"]
    dup_rows = [
        {"Dimension": dlabel[k], "Duplicate consistency": v["duplicate_consistency"], "N duplicate groups": v["groups_with_duplicates"]}
        for k, v in dup.items()
    ]
    dup_df = pd.DataFrame(dup_rows)
    dup_df.to_csv(SOURCE_DIR / "source_data_duplicate_consistency.csv", index=False)

    fig = plt.figure(figsize=(7.4, 4.5))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.34)
    ax_rate = fig.add_subplot(gs[0, 0])
    ax_swap = fig.add_subplot(gs[0, 1])
    ax_aux = fig.add_subplot(gs[1, 0])
    ax_dup = fig.add_subplot(gs[1, 1])
    fig.suptitle("Evaluator reliability diagnostics", x=0.02, y=0.99, ha="left", fontsize=11, fontweight="bold")

    x = np.arange(len(rel))
    ax_rate.plot(x, rel["JSON repair (%)"], marker="o", color=COLORS["teal"], label="JSON repair")
    ax_rate.plot(x, rel["Tie rate (%)"], marker="o", color=COLORS["amber"], label="Tie rate")
    ax_rate.plot(x, rel["A-win minus B-win (pp)"], marker="o", color=COLORS["coral"], label="A-B win gap")
    ax_rate.set_xticks(x, rel["Dimension"])
    ax_rate.set_ylabel("Percent / percentage points")
    ax_rate.set_title("Primary pairwise rates", loc="left", fontsize=8, fontweight="bold")
    ax_rate.grid(axis="y", color=COLORS["light"], lw=0.7)
    ax_rate.legend(frameon=False, fontsize=6)
    panel_label(ax_rate, "a")

    ax_swap.plot(x, rel["Swap decisive consistency"], marker="o", color=COLORS["blue"], label="Consistency")
    ax_swap.plot(x, rel["Winner longer"], marker="o", color=COLORS["purple"], label="Winner longer")
    ax_swap.set_xticks(x, rel["Dimension"])
    ax_swap.set_ylim(0.5, 1.0)
    ax_swap.set_ylabel("Rate")
    ax_swap.set_title("Swap and length diagnostics", loc="left", fontsize=8, fontweight="bold")
    ax_swap.grid(axis="y", color=COLORS["light"], lw=0.7)
    ax_swap.legend(frameon=False, fontsize=6)
    panel_label(ax_swap, "b")

    width = 0.34
    for i, judge in enumerate(aux["Judge"].unique()):
        sub = aux[aux["Judge"] == judge]
        ax_aux.bar(x + (i - 0.5) * width, sub["Spearman"], width=width, color=[COLORS["teal"], COLORS["blue"]][i], label=judge, alpha=0.85)
    ax_aux.set_xticks(x, rel["Dimension"])
    ax_aux.set_ylim(0, 1.0)
    ax_aux.set_ylabel("Spearman rho")
    ax_aux.set_title("Auxiliary judge rank correlation", loc="left", fontsize=8, fontweight="bold")
    ax_aux.grid(axis="y", color=COLORS["light"], lw=0.7)
    ax_aux.legend(frameon=False, fontsize=6)
    panel_label(ax_aux, "c")

    ax_dup.bar(dup_df["Dimension"], dup_df["Duplicate consistency"], color=[COLORS["purple"], COLORS["coral"]], alpha=0.85)
    ax_dup.set_ylim(0, 1.0)
    ax_dup.set_ylabel("Duplicate consistency")
    ax_dup.set_title("Doublecheck duplicate consistency", loc="left", fontsize=8, fontweight="bold")
    ax_dup.grid(axis="y", color=COLORS["light"], lw=0.7)
    for i, row in dup_df.iterrows():
        ax_dup.text(i, row["Duplicate consistency"] + 0.03, f"{row['Duplicate consistency']:.3f}\nN={int(row['N duplicate groups'])}", ha="center", fontsize=6)
    panel_label(ax_dup, "d")
    save_figure(fig, "fig_reliability_diagnostics_data")

    rel_table = rel.copy()
    rel_table["Comparisons"] = rel_table["Comparisons"].map(lambda x: f"{int(x):,}")
    for c in ["JSON repair (%)", "Tie rate (%)", "A-win minus B-win (pp)", "Swap flip rate (%)"]:
        rel_table[c] = rel_table[c].map(lambda x: f"{x:.1f}")
    for c in ["Winner longer", "Swap decisive consistency"]:
        rel_table[c] = rel_table[c].map(lambda x: f"{x:.3f}")
    write_latex_table(
        rel_table[
            [
                "Dimension",
                "Comparisons",
                "JSON repair (%)",
                "Tie rate (%)",
                "A-win minus B-win (pp)",
                "Winner longer",
                "Swap decisive consistency",
            ]
        ],
        TABLE_DIR / "tab_reliability_diagnostics.tex",
        "Primary pairwise reliability diagnostics by dimension.",
        "tab:data-reliability-diagnostics",
        align="lrrrrrr",
        small=r"\scriptsize",
    )


def write_data_completeness_and_validation_tables() -> None:
    summary = read_xlsx_sheet(CLEAN_XLSX, "Model Summary")
    summary["Model"] = summary["model_id"].map(MODEL_DISPLAY).fillna(summary["model_id"])
    table = summary[
        [
            "Model",
            "idea_samples_valid",
            "idea_samples_expected",
            "raw_valid",
            "raw_expected",
            "extracted_valid",
            "extracted_expected",
            "manual_review",
            "format_issue",
            "content_issue",
        ]
    ].copy()
    table.columns = [
        "Model",
        "Samples valid",
        "Samples expected",
        "Raw valid",
        "Raw expected",
        "Extracted valid",
        "Extracted expected",
        "Manual review",
        "Format issue",
        "Content issue",
    ]
    table.to_csv(SOURCE_DIR / "source_data_model_completion_audit.csv", index=False)
    for c in table.columns[1:]:
        table[c] = table[c].map(lambda x: f"{int(x):,}")
    write_latex_table(
        table,
        TABLE_DIR / "tab_data_completeness_audit.tex",
        "Generation, extraction and audit completeness by model.",
        "tab:data-completeness-audit",
        align="lrrrrrrrrr",
        small=r"\scriptsize",
    )

    text_pkg = json.loads((ROOT / "outputs" / "text_tig_annotation_package_20260525" / "package_summary.json").read_text())
    cross_pkg = json.loads((ROOT / "outputs" / "cross_modal_annotation_package_20260525" / "package_summary.json").read_text())
    validation = pd.DataFrame(
        [
            ["Text validation rows", text_pkg["text_validation_rows"]],
            ["Text LLM answer rows", text_pkg["text_llm_answer_rows"]],
            ["TIG audit rows", text_pkg["tig_audit_rows"]],
            ["Text validation tasks", text_pkg["text_tasks"]],
            ["TIG audit tasks", text_pkg["tig_tasks"]],
            ["Faithfulness rows", cross_pkg["faithfulness_rows"]],
            ["Image preference rows", cross_pkg["preference_rows"]],
            ["Rendered images", cross_pkg["images"]],
        ],
        columns=["Component", "N"],
    )
    validation.to_csv(SOURCE_DIR / "source_data_validation_package_scale.csv", index=False)
    validation["N"] = validation["N"].map(lambda x: f"{int(x):,}")
    write_latex_table(
        validation,
        TABLE_DIR / "tab_validation_package_scale.tex",
        "Text/TIG and cross-modal annotation package scale.",
        "tab:data-validation-package-scale",
        align="lr",
    )


def main() -> None:
    setup()
    plot_task_distribution()
    plot_main_scores()
    plot_dimension_family()
    plot_output_length_qc()
    plot_reliability()
    write_data_completeness_and_validation_tables()
    print(OUT)
    for p in sorted(FIG_DIR.glob("*.png")):
        print(p)
    for p in sorted(TABLE_DIR.glob("*.tex")):
        print(p)


if __name__ == "__main__":
    main()
