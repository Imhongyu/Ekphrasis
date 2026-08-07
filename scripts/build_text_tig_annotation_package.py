#!/usr/bin/env python3
"""Build text-level validation and TIG checklist audit annotation package."""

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
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


DEFAULT_RUNS_ROOT = "data/runs"
DEFAULT_EXTRACTED = "final_complete_experiment_clean_data/official_extracted_all.jsonl"
DEFAULT_TIG_ROOT = "final_complete_experiment_clean_data/tig_task_cache_full_v1/cliche_profiles_l2mo"
DEFAULT_OUTPUT = "outputs/text_tig_annotation_package_20260525"

DIMENSIONS = ["usefulness", "expressiveness", "novelty"]
TASK_TYPES = ["abstraction", "combination", "transformation", "adaption"]
SHARDS_FOR_TEXT = ["001", "002", "003"]

DIMENSION_DEFINITIONS = {
    "usefulness": "Usefulness: judge the Core Idea only. Which response better satisfies the brief, constraints, audience, medium, source concept, and intended use?",
    "expressiveness": "Expressiveness: judge the Visual Description only. Which response is more concrete, stable, and drawable so two readers would picture nearly the same image?",
    "novelty": "Novelty: judge the Core Idea with the cliche references. Which response better avoids common visual routines for the same task?",
}

DIMENSION_SCOPE = {
    "usefulness": "Core Idea",
    "expressiveness": "Visual Description",
    "novelty": "Core Idea + cliche references",
}

MODEL_TIERS = {
    "gpt-5.4-openrouter": "top",
    "claude-opus-4.7-openrouter": "top",
    "deepseek-v4-pro-openrouter": "middle",
    "gemini-3.1-pro-preview-openrouter": "middle",
    "deepseek-r1-openrouter": "middle",
    "qwen3.6-max-preview-openrouter": "middle",
    "grok-4.3-openrouter": "middle",
    "llama-4-maverick-openrouter": "middle",
    "qwen3-8b-openrouter": "bottom",
    "llama-3.1-8b-instruct-openrouter": "bottom",
    "phi-4-openrouter": "bottom",
    "glm-5.1-openrouter": "bottom",
    "kimi-k2.6-openrouter": "bottom",
    "minimax-m2.7-openrouter": "bottom",
}


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalize_winner(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"a", "response_a", "left"}:
        return "A"
    if text in {"b", "response_b", "right"}:
        return "B"
    if text in {"tie", "draw", "equal", "both", "neither"}:
        return "tie"
    return text


def style_sheet(ws, freeze: str = "A2") -> None:
    ws.freeze_panes = freeze
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)


def set_widths(ws, widths: dict[str, int]) -> None:
    for col, width in widths.items():
        ws.column_dimensions[col].width = width


def add_validation(ws, cell_range: str, values: list[str]) -> None:
    dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(cell_range)


def write_rows(ws, headers: list[str], rows: list[dict[str, Any]]) -> None:
    ws.append(headers)
    for row in rows:
        ws.append([row.get(header, "") for header in headers])


def load_tasks(runs_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Path]]:
    tasks: dict[str, dict[str, Any]] = {}
    task_shard: dict[str, Path] = {}
    for sid in SHARDS_FOR_TEXT:
        shard = runs_root / f"full400_activebt_v2_singlepass_shard_{sid}"
        for path in (shard / "tasks_with_checklists").glob("*/*.json"):
            obj = load_json(path)
            tasks[obj["task_id"]] = obj
            task_shard[obj["task_id"]] = shard
    return tasks, task_shard


def full_task_brief(task: dict[str, Any]) -> str:
    props = task.get("task_properties") or {}
    task_type = task.get("task_type")
    if task_type == "abstraction":
        concept = props.get("abs_concept") or task.get("task_id")
        return f'Turn the abstract concept "{concept}" into a visual idea and image description.'
    if task_type == "combination":
        item = props.get("cob_item") or ""
        if "|" in item:
            left, right = [part.strip() for part in item.split("|", 1)]
            return f'Fuse the concepts or objects "{left}" and "{right}" into one unified visual idea and image description.'
        return f'Fuse the concepts or objects "{item}" into one unified visual idea and image description.'
    if task_type == "transformation":
        task_input = str(task.get("task_input") or "")
        if task_input:
            return task_input
        return f"Complete the transformation task for {task.get('task_id')} and create a visual idea and image description."
    if task_type == "adaption":
        return str(props.get("brief") or task.get("brief") or task.get("task_input") or task.get("task_id"))
    return str(task.get("brief") or task.get("task_input") or task.get("task_id"))


def load_extracted(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for obj in read_jsonl(path):
        out[(obj["task_id"], obj["model_id"])] = obj
    return out


def select_text_tasks(tasks: dict[str, dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in tasks.values():
        by_type[task["task_type"]].append(task)
    selected: list[dict[str, Any]] = []
    for task_type in TASK_TYPES:
        candidates = sorted(by_type[task_type], key=lambda x: x["task_id"])
        if len(candidates) < 10:
            raise SystemExit(f"Need 10 {task_type} tasks, found {len(candidates)}")
        selected.extend(rng.sample(candidates, 10))
    return sorted(selected, key=lambda x: (TASK_TYPES.index(x["task_type"]), x["task_id"]))


def collect_comparisons(task_shard: dict[str, Path]) -> dict[tuple[str, str, tuple[str, str]], dict[str, Any]]:
    comparisons: dict[tuple[str, str, tuple[str, str]], dict[str, Any]] = {}
    for task_id, shard in task_shard.items():
        for dim in DIMENSIONS:
            path = shard / "pairwise" / dim / "consensus_comparisons.jsonl"
            if not path.exists():
                continue
            for obj in read_jsonl(path):
                if obj.get("task_id") != task_id:
                    continue
                pair = tuple(sorted([obj["candidate_left"], obj["candidate_right"]]))
                comparisons[(task_id, dim, pair)] = obj
    return comparisons


def pairs_with_all_dimensions(task_id: str, comparisons: dict[tuple[str, str, tuple[str, str]], dict[str, Any]]) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for key in comparisons:
        tid, _dim, pair = key
        if tid == task_id:
            pairs.add(pair)
    out = [pair for pair in pairs if all((task_id, dim, pair) in comparisons for dim in DIMENSIONS)]
    return sorted(out)


def cliche_references_for_pair(task: dict[str, Any], task_shard: Path, pair: tuple[str, str]) -> str:
    path = task_shard / "cliche_profiles_l2mo" / task["task_type"] / task["task_id"] / f"{pair[0]}__{pair[1]}.json"
    if not path.exists():
        path = task_shard / "cliche_profiles_l2mo" / task["task_type"] / task["task_id"] / f"{pair[1]}__{pair[0]}.json"
    if not path.exists():
        return ""
    obj = load_json(path)
    lines = []
    for item in (obj.get("ranked_cliches") or [])[:5]:
        name = item.get("cliche_name") or item.get("name") or ""
        category = item.get("category") or ""
        description = item.get("description") or ""
        coverage = f"{item.get('model_coverage', '')} models; {item.get('response_coverage', '')} responses"
        lines.append(f"{item.get('rank')}. {name} [{category}]: {description} ({coverage})")
    return "\n".join(lines)


def model_winner_from_comparison(obj: dict[str, Any]) -> str:
    winner = normalize_winner(obj.get("winner"))
    if winner == "tie":
        return "tie"
    if winner == "A":
        return obj.get("presented_a", "")
    if winner == "B":
        return obj.get("presented_b", "")
    return ""


def annotation_winner(model_winner: str, a_model: str, b_model: str) -> str:
    if model_winner == "tie":
        return "tie"
    if model_winner == a_model:
        return "A"
    if model_winner == b_model:
        return "B"
    return ""


def build_text_validation(
    tasks: dict[str, dict[str, Any]],
    selected_tasks: list[dict[str, Any]],
    task_shard: dict[str, Path],
    extracted: dict[tuple[str, str], dict[str, Any]],
    comparisons: dict[tuple[str, str, tuple[str, str]], dict[str, Any]],
    output_dir: Path,
    seed: int,
) -> tuple[int, int]:
    rng = random.Random(seed + 100)
    response_map: dict[tuple[str, str], str] = {}
    response_rows: list[dict[str, Any]] = []

    def response_id(task_id: str, model_id: str) -> str:
        key = (task_id, model_id)
        if key not in response_map:
            rid = f"TXT_{len(response_map) + 1:04d}"
            response_map[key] = rid
            source = extracted[key]
            response_rows.append(
                {
                    "response_id": rid,
                    "task_id": task_id,
                    "model_id": model_id,
                    "model_tier": MODEL_TIERS.get(model_id, ""),
                    "core_idea": source.get("core_idea", ""),
                    "visual_description": source.get("visual_description", ""),
                    "raw_output": source.get("raw_output", ""),
                }
            )
        return response_map[key]

    pair_rows: list[dict[str, Any]] = []
    annotation_rows: list[dict[str, Any]] = []
    llm_rows: list[dict[str, Any]] = []
    pair_idx = 1
    row_idx = 1

    for task_idx, task in enumerate(selected_tasks, 1):
        task_id = task["task_id"]
        task_uid = f"TEXT_TASK_{task_idx:03d}"
        common_pairs = pairs_with_all_dimensions(task_id, comparisons)
        if len(common_pairs) < 6:
            raise SystemExit(f"{task_id} has only {len(common_pairs)} complete pairs")
        chosen_pairs = rng.sample(common_pairs, 6)
        for pair in chosen_pairs:
            a_model, b_model = pair if rng.random() < 0.5 else (pair[1], pair[0])
            a_rid = response_id(task_id, a_model)
            b_rid = response_id(task_id, b_model)
            pair_id = f"TP_{pair_idx:04d}"
            cliche_refs = cliche_references_for_pair(task, task_shard[task_id], pair)
            pair_rows.append(
                {
                    "pair_id": pair_id,
                    "task_uid": task_uid,
                    "task_id": task_id,
                    "task_type": task["task_type"],
                    "task_subtype": task.get("task_subtype", ""),
                    "task_brief": full_task_brief(task),
                    "A_response_id": a_rid,
                    "A_model_id": a_model,
                    "B_response_id": b_rid,
                    "B_model_id": b_model,
                    "canonical_model_pair": " || ".join(pair),
                }
            )
            for dim in DIMENSIONS:
                a_source = extracted[(task_id, a_model)]
                b_source = extracted[(task_id, b_model)]
                if dim == "expressiveness":
                    a_text = a_source.get("visual_description", "")
                    b_text = b_source.get("visual_description", "")
                else:
                    a_text = a_source.get("core_idea", "")
                    b_text = b_source.get("core_idea", "")
                annotation_id = f"TV_{row_idx:04d}"
                annotation_rows.append(
                    {
                        "annotation_id": annotation_id,
                        "annotator_id": "",
                        "task_uid": task_uid,
                        "pair_id": pair_id,
                        "dimension": dim,
                        "scope": DIMENSION_SCOPE[dim],
                        "dimension_definition": DIMENSION_DEFINITIONS[dim],
                        "task_family": task["task_type"],
                        "task_brief": full_task_brief(task),
                        "cliche_references_for_novelty": cliche_refs if dim == "novelty" else "",
                        "response_A_id": a_rid,
                        "response_A_text": a_text,
                        "response_B_id": b_rid,
                        "response_B_text": b_text,
                        "human_preference": "",
                        "confidence_1_5": "",
                        "notes": "",
                    }
                )
                comp = comparisons[(task_id, dim, pair)]
                model_winner = model_winner_from_comparison(comp)
                llm_rows.append(
                    {
                        "annotation_id": annotation_id,
                        "task_uid": task_uid,
                        "pair_id": pair_id,
                        "dimension": dim,
                        "llm_answer_for_annotation_AB": annotation_winner(model_winner, a_model, b_model),
                        "llm_model_winner": model_winner,
                        "llm_original_winner": normalize_winner(comp.get("winner")),
                        "llm_confidence": comp.get("confidence", ""),
                        "llm_judge_model": comp.get("judge_model", ""),
                        "llm_overall_rationale": comp.get("overall_rationale", ""),
                        "llm_comparison_key": comp.get("comparison_key", ""),
                        "llm_presented_a_model": comp.get("presented_a", ""),
                        "llm_presented_b_model": comp.get("presented_b", ""),
                        "annotation_A_model": a_model,
                        "annotation_B_model": b_model,
                        "per_item_outcomes_json": json.dumps(comp.get("per_item_outcomes", []), ensure_ascii=False),
                    }
                )
                row_idx += 1
            pair_idx += 1

    wb = Workbook()
    ws = wb.active
    ws.title = "Text Validation"
    headers = [
        "annotation_id",
        "annotator_id",
        "task_uid",
        "pair_id",
        "dimension",
        "scope",
        "dimension_definition",
        "task_family",
        "task_brief",
        "cliche_references_for_novelty",
        "response_A_id",
        "response_A_text",
        "response_B_id",
        "response_B_text",
        "human_preference",
        "confidence_1_5",
        "notes",
    ]
    write_rows(ws, headers, annotation_rows)
    style_sheet(ws)
    set_widths(
        ws,
        {
            "A": 14,
            "B": 14,
            "C": 14,
            "D": 12,
            "E": 16,
            "F": 22,
            "G": 54,
            "H": 14,
            "I": 48,
            "J": 64,
            "K": 14,
            "L": 60,
            "M": 14,
            "N": 60,
            "O": 16,
            "P": 14,
            "Q": 28,
        },
    )
    add_validation(ws, f"O2:O{len(annotation_rows)+1}", ["A", "tie", "B"])
    add_validation(ws, f"P2:P{len(annotation_rows)+1}", ["1", "2", "3", "4", "5"])
    wb.save(output_dir / "text_level_validation_annotation.xlsx")

    wb_ans = Workbook()
    ans = wb_ans.active
    ans.title = "LLM Answers"
    ans_headers = list(llm_rows[0].keys())
    write_rows(ans, ans_headers, llm_rows)
    style_sheet(ans)
    set_widths(ans, {get_column_letter(i): 22 for i in range(1, len(ans_headers) + 1)})
    ans.column_dimensions["H"].width = 60
    ans.column_dimensions["O"].width = 80
    wb_ans.save(output_dir / "text_level_llm_answers.xlsx")

    with (output_dir / "text_level_admin_pair_mapping.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pair_rows)
    with (output_dir / "text_response_admin_mapping.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(response_rows[0].keys()))
        writer.writeheader()
        writer.writerows(response_rows)

    return len(annotation_rows), len(llm_rows)


def choose_profile_for_task(tig_root: Path, task: dict[str, Any]) -> Path:
    task_dir = tig_root / task["task_type"] / task["task_id"]
    paths = sorted(task_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(task_dir)
    candidates = []
    for path in paths:
        obj = load_json(path)
        ranked = obj.get("ranked_cliches") or []
        status_ok = obj.get("summary_status") in {None, "done"} and not obj.get("summary_error")
        if status_ok and len(ranked) >= 5:
            candidates.append(path)
    return candidates[0] if candidates else paths[0]


def build_tig_audit(tasks: dict[str, dict[str, Any]], tig_root: Path, output_dir: Path) -> int:
    selected_tasks = sorted(tasks.values(), key=lambda x: (TASK_TYPES.index(x["task_type"]), x["task_id"]))
    rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    item_idx = 1
    for task_idx, task in enumerate(selected_tasks, 1):
        profile_path = choose_profile_for_task(tig_root, task)
        profile = load_json(profile_path)
        task_uid = f"TIG_TASK_{task_idx:03d}"
        for cliche in (profile.get("ranked_cliches") or [])[:5]:
            criteria = cliche.get("detection_criteria") or []
            item_id = f"TIG_{item_idx:04d}"
            rows.append(
                {
                    "checklist_item_id": item_id,
                    "annotator_id": "",
                    "task_uid": task_uid,
                    "task_family": task["task_type"],
                    "task_brief": full_task_brief(task),
                    "rank": cliche.get("rank", ""),
                    "cliche_name": cliche.get("cliche_name", ""),
                    "category": cliche.get("category", ""),
                    "description": cliche.get("description", ""),
                    "typical_example": cliche.get("typical_example", ""),
                    "detection_criteria": "\n".join(f"{i+1}. {x}" for i, x in enumerate(criteria)),
                    "why_cliched": cliche.get("why_cliched", ""),
                    "cluster_validity": "",
                    "visual_specificity": "",
                    "faithfulness": "",
                    "non_leakage": "",
                    "usefulness_for_judging": "",
                    "overall_action": "",
                    "revision_note": "",
                }
            )
            source_rows.append(
                {
                    "checklist_item_id": item_id,
                    "task_id": task["task_id"],
                    "profile_path": str(profile_path),
                    "excluded_models": " || ".join(profile.get("excluded_models") or []),
                    "score": cliche.get("score", ""),
                    "model_coverage": cliche.get("model_coverage", ""),
                    "response_coverage": cliche.get("response_coverage", ""),
                    "raw_cliche_json": json.dumps(cliche, ensure_ascii=False),
                }
            )
            item_idx += 1
    if len(rows) != 300:
        raise SystemExit(f"Expected 300 TIG audit rows, got {len(rows)}")

    wb = Workbook()
    ws = wb.active
    ws.title = "TIG Checklist Audit"
    headers = [
        "checklist_item_id",
        "annotator_id",
        "task_uid",
        "task_family",
        "task_brief",
        "rank",
        "cliche_name",
        "category",
        "description",
        "typical_example",
        "detection_criteria",
        "why_cliched",
        "cluster_validity",
        "visual_specificity",
        "faithfulness",
        "non_leakage",
        "usefulness_for_judging",
        "overall_action",
        "revision_note",
    ]
    write_rows(ws, headers, rows)
    style_sheet(ws)
    set_widths(
        ws,
        {
            "A": 18,
            "B": 14,
            "C": 14,
            "D": 14,
            "E": 48,
            "F": 10,
            "G": 24,
            "H": 16,
            "I": 62,
            "J": 48,
            "K": 48,
            "L": 54,
            "M": 18,
            "N": 18,
            "O": 18,
            "P": 18,
            "Q": 22,
            "R": 18,
            "S": 36,
        },
    )
    values = ["pass", "partial", "fail", "not_enough_evidence"]
    for col in ["M", "N", "O", "P", "Q"]:
        add_validation(ws, f"{col}2:{col}{len(rows)+1}", values)
    add_validation(ws, f"R2:R{len(rows)+1}", ["accept", "revise", "exclude"])
    wb.save(output_dir / "tig_cliche_checklist_audit.xlsx")

    wb_src = Workbook()
    src = wb_src.active
    src.title = "TIG Source Metadata"
    src_headers = list(source_rows[0].keys())
    write_rows(src, src_headers, source_rows)
    style_sheet(src)
    set_widths(src, {get_column_letter(i): 24 for i in range(1, len(src_headers) + 1)})
    src.column_dimensions["C"].width = 72
    src.column_dimensions["H"].width = 90
    wb_src.save(output_dir / "tig_cliche_checklist_source_metadata.xlsx")
    return len(rows)


def build_guidelines(output_dir: Path, summary: dict[str, Any]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Overview"
    for row in [
        ["Text + TIG annotation package", ""],
        ["Text-level validation", "40 tasks × 6 pairs × 3 dimensions = 720 rows. Give one copy to each of 3 annotators for 2160 judgments."],
        ["TIG checklist audit", "300 checklist items. Give one copy to each of 2 annotators for 600 judgments."],
        ["LLM answer file", "text_level_llm_answers.xlsx joins by annotation_id."],
        ["Admin files", "Do not share *_admin_mapping.csv or source metadata files with blind annotators unless needed for analysis."],
        ["Sampling seed", str(summary["seed"])],
    ]:
        ws.append(row)
    ws["A1"].font = Font(size=16, bold=True)
    set_widths(ws, {"A": 28, "B": 110})
    ws.sheet_view.showGridLines = False

    text = wb.create_sheet("Text Validation")
    for row in [
        ["Goal", "For each row, compare two anonymous text responses for exactly one dimension."],
        ["Usefulness", "Judge Core Idea only: which better satisfies the brief, constraints, audience, medium, source concept, and intended use?"],
        ["Expressiveness", "Judge Visual Description only: which is more concrete, stable, and drawable?"],
        ["Novelty", "Judge Core Idea with the provided cliche references: which better avoids common same-task visual routines?"],
        ["Choices", "A / tie / B. Use tie when neither side is clearly better for the target dimension."],
        ["Do not use", "Do not infer model identity. Do not judge visual beauty unless it affects the current text dimension."],
    ]:
        text.append(row)
    text["A1"].font = Font(size=14, bold=True)
    set_widths(text, {"A": 24, "B": 120})

    tig = wb.create_sheet("TIG Audit")
    for row in [
        ["Goal", "Audit whether each novelty cliche checklist item is a valid and useful description of a recurring visual routine."],
        ["cluster_validity", "Does the cluster item describe a coherent recurring pattern rather than an arbitrary mix?"],
        ["visual_specificity", "Is the item concrete enough to identify in a visual idea?"],
        ["faithfulness", "Is the natural-language item faithful to the cluster evidence and examples?"],
        ["non_leakage", "Does it avoid leaking a preference toward any compared A/B response or model?"],
        ["usefulness_for_judging", "Would this item help a judge decide whether a response is clichéd?"],
        ["overall_action", "accept / revise / exclude. Add revision_note when revise or exclude."],
    ]:
        tig.append(row)
    tig["A1"].font = Font(size=14, bold=True)
    set_widths(tig, {"A": 28, "B": 120})
    for sheet in [text, tig]:
        sheet.sheet_view.showGridLines = False
        for row in sheet.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
    wb.save(output_dir / "text_tig_annotation_guidelines.xlsx")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--extracted", default=DEFAULT_EXTRACTED)
    parser.add_argument("--tig-root", default=DEFAULT_TIG_ROOT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks, task_shard = load_tasks(Path(args.runs_root))
    selected_tasks = select_text_tasks(tasks, args.seed)
    extracted = load_extracted(Path(args.extracted))
    comparisons = collect_comparisons(task_shard)
    text_rows, llm_rows = build_text_validation(
        tasks,
        selected_tasks,
        task_shard,
        extracted,
        comparisons,
        output_dir,
        args.seed,
    )
    tig_rows = build_tig_audit(tasks, Path(args.tig_root), output_dir)
    summary = {
        "package_dir": str(output_dir),
        "seed": args.seed,
        "text_validation_rows": text_rows,
        "text_llm_answer_rows": llm_rows,
        "tig_audit_rows": tig_rows,
        "text_tasks": len(selected_tasks),
        "tig_tasks": len(tasks),
        "shards_for_text_and_tig": [f"full400_activebt_v2_singlepass_shard_{sid}" for sid in SHARDS_FOR_TEXT],
    }
    build_guidelines(output_dir, summary)
    (output_dir / "package_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = shutil.make_archive(str(output_dir), "zip", output_dir)
    print(json.dumps({**summary, "archive": archive}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
