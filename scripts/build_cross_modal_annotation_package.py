#!/usr/bin/env python3
"""Build human annotation package for cross-modal grounding validation."""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


DEFAULT_MANIFEST = "outputs/cross_modal_grounding_20260525/render_manifest.json"
DEFAULT_AUDIT = "outputs/poe_image_batch_nano_banana_full_20260525/poe_full_run_audit.json"
DEFAULT_OUTPUT = "outputs/cross_modal_annotation_package_20260525"

MODEL_TIERS = {
    "gpt-5.4-openrouter": "top",
    "claude-opus-4.7-openrouter": "top",
    "deepseek-v4-pro-openrouter": "middle",
    "gemini-3.1-pro-preview-openrouter": "middle",
    "qwen3-8b-openrouter": "bottom",
    "llama-3.1-8b-instruct-openrouter": "bottom",
}

TASK_TYPE_ORDER = {
    "abstraction": 0,
    "combination": 1,
    "transformation": 2,
    "adaption": 3,
}


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def safe_sheet_title(title: str) -> str:
    return title[:31].replace("/", "-").replace("\\", "-").replace("*", "-").replace("?", "-")


def style_sheet(ws, freeze: str = "A2") -> None:
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    ws.freeze_panes = freeze
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.sheet_view.showGridLines = False


def set_widths(ws, widths: dict[str, int]) -> None:
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


def add_validation(ws, cell_range: str, values: list[str]) -> None:
    formula = '"' + ",".join(values) + '"'
    dv = DataValidation(type="list", formula1=formula, allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(cell_range)


def write_rows(ws, headers: list[str], rows: list[dict[str, Any]]) -> None:
    ws.append(headers)
    for row in rows:
        ws.append([row.get(header, "") for header in headers])


def build_entries(manifest: dict[str, Any], audit: dict[str, Any], package_dir: Path) -> list[dict[str, Any]]:
    audit_by_case = {row["case_id"]: row for row in audit["rows"]}
    tasks = sorted(
        {entry["task_id"]: entry for entry in manifest["entries"]}.values(),
        key=lambda e: (TASK_TYPE_ORDER.get(e["task_type"], 99), e["task_id"]),
    )
    task_uid = {entry["task_id"]: f"TASK_{idx:03d}" for idx, entry in enumerate(tasks, 1)}

    images_dir = package_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    enriched: list[dict[str, Any]] = []
    for image_idx, entry in enumerate(
        sorted(
            manifest["entries"],
            key=lambda e: (
                TASK_TYPE_ORDER.get(e["task_type"], 99),
                e["task_id"],
                e["model_id"],
            ),
        ),
        1,
    ):
        case_id = entry["case_id"]
        audit_row = audit_by_case[case_id]
        src = Path(audit_row["image_path"])
        if not src.exists():
            raise FileNotFoundError(src)
        image_id = f"IMG_{image_idx:04d}"
        image_name = f"{image_id}.png"
        rel_image = f"images/{image_name}"
        dst = images_dir / image_name
        shutil.copy2(src, dst)
        enriched.append(
            {
                **entry,
                **audit_row,
                "image_id": image_id,
                "image_file": rel_image,
                "task_uid": task_uid[entry["task_id"]],
                "model_tier_resolved": MODEL_TIERS.get(entry["model_id"], entry.get("model_tier", "")),
            }
        )
    return enriched


def make_faithfulness_workbook(entries: list[dict[str, Any]], output_path: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Faithfulness Gate"
    headers = [
        "annotation_id",
        "annotator_id",
        "task_uid",
        "task_family",
        "task_brief",
        "core_idea",
        "visual_description",
        "image_id",
        "image_file",
        "faithfulness_score_1_5",
        "hardfail_semantic_drift",
        "hardfail_core_object_missing",
        "hardfail_combination_split_apart",
        "hardfail_transformation_identity_lost",
        "hardfail_application_style_context_mismatch",
        "auto_pass_fail",
        "notes",
    ]
    rows = []
    for idx, entry in enumerate(entries, 1):
        rows.append(
            {
                "annotation_id": f"FG_{idx:04d}",
                "annotator_id": "",
                "task_uid": entry["task_uid"],
                "task_family": entry["task_type"],
                "task_brief": entry.get("brief", ""),
                "core_idea": entry.get("core_idea", ""),
                "visual_description": entry.get("visual_description", ""),
                "image_id": entry["image_id"],
                "image_file": entry["image_file"],
                "faithfulness_score_1_5": "",
                "hardfail_semantic_drift": "",
                "hardfail_core_object_missing": "",
                "hardfail_combination_split_apart": "",
                "hardfail_transformation_identity_lost": "",
                "hardfail_application_style_context_mismatch": "",
                "auto_pass_fail": f'=IF(OR(J{idx+1}="",COUNTBLANK(K{idx+1}:O{idx+1})>0),"",IF(AND(J{idx+1}>=4,COUNTIF(K{idx+1}:O{idx+1},"Yes")=0),"PASS","FAIL"))',
                "notes": "",
            }
        )
    write_rows(ws, headers, rows)
    for row_idx in range(2, len(rows) + 2):
        ws[f"I{row_idx}"].hyperlink = ws[f"I{row_idx}"].value
        ws[f"I{row_idx}"].style = "Hyperlink"

    style_sheet(ws)
    set_widths(
        ws,
        {
            "A": 14,
            "B": 14,
            "C": 12,
            "D": 14,
            "E": 42,
            "F": 48,
            "G": 70,
            "H": 12,
            "I": 28,
            "J": 18,
            "K": 18,
            "L": 22,
            "M": 26,
            "N": 28,
            "O": 32,
            "P": 14,
            "Q": 30,
        },
    )
    add_validation(ws, f"J2:J{len(rows)+1}", ["1", "2", "3", "4", "5"])
    for col in ["K", "L", "M", "N", "O"]:
        add_validation(ws, f"{col}2:{col}{len(rows)+1}", ["No", "Yes"])
    ws.conditional_formatting.add(
        f"P2:P{len(rows)+1}",
        CellIsRule(operator="equal", formula=['"PASS"'], fill=PatternFill("solid", fgColor="E2F0D9")),
    )
    ws.conditional_formatting.add(
        f"P2:P{len(rows)+1}",
        CellIsRule(operator="equal", formula=['"FAIL"'], fill=PatternFill("solid", fgColor="FCE4D6")),
    )
    wb.save(output_path)


def choose_preference_pairs(task_entries: list[dict[str, Any]], rng: random.Random) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in task_entries:
        by_tier[entry["model_tier_resolved"]].append(entry)
    for items in by_tier.values():
        items.sort(key=lambda e: e["model_id"])

    pair_specs = [
        ("top_vs_middle", "top", "middle"),
        ("top_vs_bottom", "top", "bottom"),
        ("middle_vs_bottom", "middle", "bottom"),
    ]
    selected: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    seen: set[tuple[str, str]] = set()
    for label, left_tier, right_tier in pair_specs:
        left = rng.choice(by_tier[left_tier])
        right = rng.choice(by_tier[right_tier])
        key = tuple(sorted([left["image_id"], right["image_id"]]))
        selected.append((left, right, label))
        seen.add(key)

    all_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    sorted_entries = sorted(task_entries, key=lambda e: e["image_id"])
    for idx, left in enumerate(sorted_entries):
        for right in sorted_entries[idx + 1 :]:
            key = tuple(sorted([left["image_id"], right["image_id"]]))
            if key not in seen:
                all_pairs.append((left, right))
    left, right = rng.choice(all_pairs)
    selected.append((left, right, "seeded_extra_pair"))
    return selected


def make_preference_workbook(entries: list[dict[str, Any]], output_path: Path, seed: int) -> None:
    rng = random.Random(seed)
    wb = Workbook()
    ws = wb.active
    ws.title = "Image Preference"
    headers = [
        "pair_id",
        "annotator_id",
        "task_uid",
        "task_family",
        "task_brief",
        "image_A_id",
        "image_A_file",
        "image_B_id",
        "image_B_file",
        "overall_preference",
        "confidence_1_5",
        "notes",
    ]
    rows: list[dict[str, Any]] = []
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_task[entry["task_uid"]].append(entry)

    admin_pair_rows: list[dict[str, Any]] = []
    pair_idx = 1
    for task_uid in sorted(by_task):
        task_entries = by_task[task_uid]
        for left, right, pair_type in choose_preference_pairs(task_entries, rng):
            a, b = (left, right) if rng.random() < 0.5 else (right, left)
            rows.append(
                {
                    "pair_id": f"IP_{pair_idx:04d}",
                    "annotator_id": "",
                    "task_uid": task_uid,
                    "task_family": a["task_type"],
                    "task_brief": a.get("brief", ""),
                    "image_A_id": a["image_id"],
                    "image_A_file": a["image_file"],
                    "image_B_id": b["image_id"],
                    "image_B_file": b["image_file"],
                    "overall_preference": "",
                    "confidence_1_5": "",
                    "notes": "",
                }
            )
            admin_pair_rows.append(
                {
                    "pair_id": f"IP_{pair_idx:04d}",
                    "pair_type": pair_type,
                    "task_uid": task_uid,
                    "A_case_id": a["case_id"],
                    "A_model": a["model_id"],
                    "A_tier": a["model_tier_resolved"],
                    "B_case_id": b["case_id"],
                    "B_model": b["model_id"],
                    "B_tier": b["model_tier_resolved"],
                }
            )
            pair_idx += 1
    write_rows(ws, headers, rows)
    for row_idx in range(2, len(rows) + 2):
        for col in ["G", "I"]:
            ws[f"{col}{row_idx}"].hyperlink = ws[f"{col}{row_idx}"].value
            ws[f"{col}{row_idx}"].style = "Hyperlink"
    style_sheet(ws)
    set_widths(
        ws,
        {
            "A": 12,
            "B": 14,
            "C": 12,
            "D": 14,
            "E": 50,
            "F": 12,
            "G": 28,
            "H": 12,
            "I": 28,
            "J": 18,
            "K": 15,
            "L": 34,
        },
    )
    add_validation(ws, f"J2:J{len(rows)+1}", ["A", "B", "Tie"])
    add_validation(ws, f"K2:K{len(rows)+1}", ["1", "2", "3", "4", "5"])

    admin = wb.create_sheet("Admin Pair Map")
    admin_headers = list(admin_pair_rows[0].keys())
    write_rows(admin, admin_headers, admin_pair_rows)
    style_sheet(admin)
    set_widths(admin, {get_column_letter(i): 20 for i in range(1, len(admin_headers) + 1)})
    admin.sheet_state = "hidden"
    wb.save(output_path)


def make_guidelines_workbook(output_path: Path, summary: dict[str, Any]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Overview"
    rows = [
        ["Cross-modal annotation package", ""],
        ["Faithfulness gate rows", summary["faithfulness_rows"]],
        ["Image-level preference rows", summary["preference_rows"]],
        ["Images", summary["images"]],
        ["Task sampling", "40 tasks: 10 per family, fixed seed 42"],
        ["Models per task", "6 representative models covering top/middle/bottom tiers"],
        ["Do not share with annotators", "admin_mapping.csv and hidden admin sheets"],
    ]
    for row in rows:
        ws.append(row)
    ws["A1"].font = Font(size=16, bold=True)
    set_widths(ws, {"A": 28, "B": 90})
    ws.sheet_view.showGridLines = False

    fg = wb.create_sheet("Faithfulness Gate")
    fg_rows = [
        ["Goal", "Judge whether the rendered image is faithful to the original text idea and visual description."],
        ["What annotators see", "Task brief, core idea, visual description, and one anonymous image."],
        ["Score", "Use 1-5. 5 = very faithful; 4 = mostly faithful; 3 = partially faithful; 2 = weak; 1 = not faithful."],
        ["Pass rule", "Pass(I,y) = faithfulness_score >= 4 and no HardFail."],
        ["HardFail: semantic drift", "The image depicts a substantially different meaning or concept."],
        ["HardFail: core object missing", "The main object/person/scene required by the text is absent."],
        ["HardFail: combination split apart", "For combination tasks, concepts are shown as separate pieces rather than one integrated visual idea."],
        ["HardFail: transformation identity lost", "For transformation tasks, the target object loses its identity."],
        ["HardFail: application style/context mismatch", "For application/adaption tasks, the design no longer fits the requested medium, audience, or use context."],
        ["Instruction", "Fill annotator_id, score, all HardFail Yes/No fields, and optional notes. The PASS/FAIL cell is automatic."],
    ]
    for row in fg_rows:
        fg.append(row)
    fg["A1"].font = Font(size=14, bold=True)
    set_widths(fg, {"A": 34, "B": 110})
    fg.sheet_view.showGridLines = False
    for row in fg.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    pref = wb.create_sheet("Image Preference")
    pref_rows = [
        ["Goal", "Blindly choose which image is the better visual realization for the same task."],
        ["What annotators see", "Task brief and two anonymous images. They do not see model names, text outputs, text rankings, or checklist scores."],
        ["Judgment", "Choose A, B, or Tie."],
        ["Criterion", "Overall visual preference: which image better realizes a useful, expressive, and non-cliched visual solution for the task."],
        ["Use Tie when", "The two images are genuinely similar in quality, or each wins on different aspects and no overall winner is clear."],
        ["Instruction", "Fill annotator_id, overall_preference, confidence_1_5, and optional notes."],
    ]
    for row in pref_rows:
        pref.append(row)
    pref["A1"].font = Font(size=14, bold=True)
    set_widths(pref, {"A": 34, "B": 110})
    pref.sheet_view.showGridLines = False
    for row in pref.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    wb.save(output_path)


def make_admin_mapping(entries: list[dict[str, Any]], output_path: Path) -> None:
    headers = [
        "image_id",
        "image_file",
        "case_id",
        "task_uid",
        "task_id",
        "task_type",
        "task_subtype",
        "model_id",
        "model_tier",
        "sanitized_retry",
        "original_image_path",
        "response_path",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for entry in entries:
            writer.writerow(
                {
                    "image_id": entry["image_id"],
                    "image_file": entry["image_file"],
                    "case_id": entry["case_id"],
                    "task_uid": entry["task_uid"],
                    "task_id": entry["task_id"],
                    "task_type": entry["task_type"],
                    "task_subtype": entry.get("task_subtype", ""),
                    "model_id": entry["model_id"],
                    "model_tier": entry["model_tier_resolved"],
                    "sanitized_retry": entry.get("sanitized_retry", False),
                    "original_image_path": entry.get("image_path", ""),
                    "response_path": entry.get("response_path", ""),
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--audit", default=DEFAULT_AUDIT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    package_dir = Path(args.output_dir)
    if package_dir.exists():
        shutil.rmtree(package_dir)
    package_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_json(args.manifest)
    audit = load_json(args.audit)
    entries = build_entries(manifest, audit, package_dir)

    if len(entries) != 240:
        raise SystemExit(f"Expected 240 image entries, found {len(entries)}")
    per_task = Counter(entry["task_uid"] for entry in entries)
    if set(per_task.values()) != {6}:
        raise SystemExit(f"Expected 6 images per task, got {Counter(per_task.values())}")

    make_faithfulness_workbook(entries, package_dir / "faithfulness_gate_annotation.xlsx")
    make_preference_workbook(entries, package_dir / "image_level_preference_annotation.xlsx", args.seed)
    make_admin_mapping(entries, package_dir / "admin_image_mapping.csv")

    summary = {
        "faithfulness_rows": 240,
        "preference_rows": 160,
        "images": 240,
        "package_dir": str(package_dir),
        "seed": args.seed,
    }
    make_guidelines_workbook(package_dir / "annotation_guidelines.xlsx", summary)
    (package_dir / "package_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    archive = shutil.make_archive(str(package_dir), "zip", package_dir)
    print(json.dumps({**summary, "archive": archive}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
