#!/usr/bin/env python3
"""Add text-ranking reference answers for image-level preference annotation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROOT = Path(__file__).resolve().parents[1]
CROSS_MODAL_DIR = ROOT / "outputs" / "cross_modal_annotation_package_20260525"
COMBINED_CROSS_MODAL_DIR = (
    ROOT
    / "outputs"
    / "annotation_release_complete_20260525"
    / "cross_modal_annotation_package_20260525"
)
SCORE_CSV = (
    ROOT
    / "final_complete_experiment_clean_data"
    / "data"
    / "runs"
    / "final_primary_activebt_400"
    / "primary_activebt_model_scores.csv"
)
OUTPUT_NAME = "image_level_preference_reference_answers.xlsx"


def read_scores(path: Path) -> dict[str, dict[str, Any]]:
    scores: dict[str, dict[str, Any]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = str(row["model"])
            scores[model] = {
                "overall_rank": int(row["overall_rank"]),
                "overall_vci": float(row["overall_vci"]),
                "usefulness_score": float(row["usefulness_score"]),
                "expressiveness_score": float(row["expressiveness_score"]),
                "novelty_score": float(row["novelty_score"]),
            }
    return scores


def sheet_rows(path: Path, sheet_name: str) -> list[dict[str, Any]]:
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet_name]
    headers = [str(cell.value) for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    rows: list[dict[str, Any]] = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        rows.append({headers[idx]: value for idx, value in enumerate(row)})
    return rows


def answer_from_scores(a_score: float, b_score: float, tie_band: float | None = None) -> str:
    diff = a_score - b_score
    if tie_band is not None and abs(diff) < tie_band:
        return "Tie"
    return "A" if diff > 0 else "B"


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    headers = [
        "pair_id",
        "task_uid",
        "pair_type",
        "image_A_id",
        "image_A_file",
        "A_model",
        "A_tier",
        "A_overall_rank",
        "A_overall_vci",
        "image_B_id",
        "image_B_file",
        "B_model",
        "B_tier",
        "B_overall_rank",
        "B_overall_vci",
        "reference_answer_strict",
        "reference_answer_tie_band_2_vci",
        "reference_model_winner",
        "score_margin_abs",
        "reference_basis",
        "notes",
    ]
    wb = Workbook()
    ws = wb.active
    ws.title = "Reference Answers"
    ws.append(headers)
    for row in rows:
        ws.append([row.get(header, "") for header in headers])

    header_fill = PatternFill("solid", fgColor="7030A0")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    widths = {
        "A": 12,
        "B": 12,
        "C": 20,
        "D": 12,
        "E": 26,
        "F": 34,
        "G": 12,
        "H": 14,
        "I": 14,
        "J": 12,
        "K": 26,
        "L": 34,
        "M": 12,
        "N": 14,
        "O": 14,
        "P": 18,
        "Q": 24,
        "R": 34,
        "S": 16,
        "T": 58,
        "U": 80,
    }
    for col_idx in range(1, len(headers) + 1):
        col = get_column_letter(col_idx)
        ws.column_dimensions[col].width = widths.get(col, 18)
    ws.sheet_view.showGridLines = False

    meta = wb.create_sheet("Read Me")
    meta_rows = [
        ["Purpose", "Reference answers for image-level preference pairs, aligned by pair_id."],
        ["Strict answer", "Chooses the side whose source text model has higher final overall_vci."],
        ["Tie-band answer", "Returns Tie when the absolute overall_vci margin is under 2 points; otherwise chooses higher overall_vci."],
        ["Important", "This is not a separate image LLM judge. It is the text-ranking reference used for human-image preference consistency analysis."],
        ["Do not share with annotators", "This file reveals source models and reference answers."],
    ]
    for row in meta_rows:
        meta.append(row)
    meta["A1"].font = Font(bold=True)
    meta.column_dimensions["A"].width = 24
    meta.column_dimensions["B"].width = 110
    for row in meta.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    wb.save(path)


def main() -> None:
    scores = read_scores(SCORE_CSV)
    pref_path = CROSS_MODAL_DIR / "image_level_preference_annotation.xlsx"
    visible = {str(row["pair_id"]): row for row in sheet_rows(pref_path, "Image Preference")}
    admin = sheet_rows(pref_path, "Admin Pair Map")

    rows: list[dict[str, Any]] = []
    for row in admin:
        pair_id = str(row["pair_id"])
        vis = visible[pair_id]
        a_model = str(row["A_model"])
        b_model = str(row["B_model"])
        a_score = scores[a_model]["overall_vci"]
        b_score = scores[b_model]["overall_vci"]
        strict = answer_from_scores(a_score, b_score)
        band = answer_from_scores(a_score, b_score, tie_band=2.0)
        winner_model = a_model if strict == "A" else b_model
        rows.append(
            {
                "pair_id": pair_id,
                "task_uid": row["task_uid"],
                "pair_type": row["pair_type"],
                "image_A_id": vis["image_A_id"],
                "image_A_file": vis["image_A_file"],
                "A_model": a_model,
                "A_tier": row["A_tier"],
                "A_overall_rank": scores[a_model]["overall_rank"],
                "A_overall_vci": round(a_score, 4),
                "image_B_id": vis["image_B_id"],
                "image_B_file": vis["image_B_file"],
                "B_model": b_model,
                "B_tier": row["B_tier"],
                "B_overall_rank": scores[b_model]["overall_rank"],
                "B_overall_vci": round(b_score, 4),
                "reference_answer_strict": strict,
                "reference_answer_tie_band_2_vci": band,
                "reference_model_winner": winner_model,
                "score_margin_abs": round(abs(a_score - b_score), 4),
                "reference_basis": "final_primary_activebt_400 overall_vci",
                "notes": "Use pair_id to join with image_level_preference_annotation.xlsx.",
            }
        )

    for output_dir in [CROSS_MODAL_DIR, COMBINED_CROSS_MODAL_DIR]:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_rows(output_dir / OUTPUT_NAME, rows)

    print({"rows": len(rows), "output": str(CROSS_MODAL_DIR / OUTPUT_NAME)})


if __name__ == "__main__":
    main()
