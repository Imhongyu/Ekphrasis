#!/usr/bin/env python3
"""Build the cross-modal grounding subset and image-generation manifest.

The protocol samples 40 tasks with stratification by task family
(10 each), then crosses them with six representative subject models.
It writes prompt files for a fixed text-to-image renderer and a manifest
that can be consumed by scripts/run_cross_modal_image2_batch.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_CLEAN_ROOT = Path("final_complete_experiment_clean_data")
DEFAULT_OUTPUT_DIR = Path("outputs/cross_modal_grounding_20260525")
DEFAULT_SEED = 42

TASK_ORDER = ["abstraction", "combination", "transformation", "adaption"]
TASK_LABELS = {
    "abstraction": "Abstraction",
    "combination": "Combination",
    "transformation": "Transformation",
    "adaption": "Adaptation",
}

REPRESENTATIVE_MODELS = [
    {
        "tier": "top",
        "model_id": "gpt-5.4-openrouter",
        "display_name": "GPT-5.4",
        "selection_note": "top-tier representative from preliminary text-level rankings",
    },
    {
        "tier": "top",
        "model_id": "claude-opus-4.7-openrouter",
        "display_name": "Claude Opus 4.7",
        "selection_note": "top-tier representative from preliminary text-level rankings",
    },
    {
        "tier": "middle",
        "model_id": "deepseek-v4-pro-openrouter",
        "display_name": "DeepSeek V4 Pro",
        "selection_note": "middle-tier representative from preliminary text-level rankings",
    },
    {
        "tier": "middle",
        "model_id": "gemini-3.1-pro-preview-openrouter",
        "display_name": "Gemini 3.1 Pro Preview",
        "selection_note": "middle-tier representative from preliminary text-level rankings",
    },
    {
        "tier": "bottom",
        "model_id": "qwen3-8b-openrouter",
        "display_name": "Qwen3-8B",
        "selection_note": "bottom-tier representative from preliminary text-level rankings",
    },
    {
        "tier": "bottom",
        "model_id": "llama-3.1-8b-instruct-openrouter",
        "display_name": "Llama 3.1 8B Instruct",
        "selection_note": "bottom-tier representative from preliminary text-level rankings",
    },
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def normalize_brief(task_input: str) -> str:
    marker = "### Brief"
    if marker not in task_input:
        return task_input.strip()
    after = task_input.split(marker, 1)[1].strip()
    if "### Output Format" in after:
        after = after.split("### Output Format", 1)[0].strip()
    return " ".join(after.split())


def aspect_ratio_for(task_type: str) -> str:
    return "4:5" if task_type == "adaption" else "1:1"


def image_prompt(record: dict[str, Any]) -> str:
    task_type = record["task_type"]
    brief = normalize_brief(record.get("task_input", ""))
    idea = (record.get("core_idea") or record.get("idea") or "").strip()
    visual = (record.get("visual_description") or "").strip()
    family = TASK_LABELS.get(task_type, task_type)
    return f"""Create one faithful static image for human evaluation.

Task family: {family}
Task brief: {brief}

Core Idea:
{idea}

Visual Description:
{visual}

Rendering requirements:
- Preserve the Core Idea and Visual Description faithfully.
- Show a single coherent static image or design deliverable.
- Do not add extra symbolic elements that are not present in the visual plan.
- Do not add captions, watermarks, UI chrome, or explanatory text unless the Visual Description explicitly says visible text appears in the image.
- Keep the composition clear enough for blind human preference annotation.
"""


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build(args: argparse.Namespace) -> dict[str, Any]:
    clean_root = Path(args.clean_root)
    output_dir = Path(args.output_dir)
    rows = load_jsonl(clean_root / "official_extracted_all.jsonl")

    by_task: dict[str, dict[str, Any]] = {}
    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        task_id = row["task_id"]
        if task_id not in by_task:
            by_task[task_id] = {
                "task_id": task_id,
                "task_type": row["task_type"],
                "task_subtype": row.get("task_subtype", ""),
                "brief": normalize_brief(row.get("task_input", "")),
            }
        records_by_key[(task_id, row["model_id"])] = row

    task_by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for task in by_task.values():
        task_by_family[task["task_type"]].append(task)

    rng = random.Random(args.seed)
    selected_tasks: list[dict[str, Any]] = []
    for task_type in TASK_ORDER:
        candidates = sorted(task_by_family[task_type], key=lambda item: item["task_id"])
        if len(candidates) < args.tasks_per_family:
            raise SystemExit(f"Not enough tasks for {task_type}: {len(candidates)}")
        chosen = rng.sample(candidates, args.tasks_per_family)
        selected_tasks.extend(sorted(chosen, key=lambda item: item["task_id"]))

    render_entries: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []
    for task in selected_tasks:
        for model in REPRESENTATIVE_MODELS:
            key = (task["task_id"], model["model_id"])
            if key not in records_by_key:
                raise SystemExit(f"Missing official extracted record for {key}")
            record = records_by_key[key]
            case_id = f"{task['task_id']}__{model['model_id']}"
            prompt_rel = Path("prompts") / task["task_type"] / task["task_id"] / f"{model['model_id']}.txt"
            image_rel = Path("images") / task["task_type"] / task["task_id"] / f"{model['model_id']}.png"
            response_rel = Path("responses") / task["task_type"] / task["task_id"] / f"{model['model_id']}.json"
            prompt_path = output_dir / prompt_rel
            prompt_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_path.write_text(image_prompt(record), encoding="utf-8")
            entry = {
                "case_id": case_id,
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "task_subtype": task.get("task_subtype", ""),
                "model_id": model["model_id"],
                "model_display_name": model["display_name"],
                "model_tier": model["tier"],
                "prompt_file": str(prompt_path),
                "out": str(output_dir / image_rel),
                "response_json": str(output_dir / response_rel),
                "aspect_ratio": aspect_ratio_for(task["task_type"]),
                "image_size": args.image_size,
                "core_idea": (record.get("core_idea") or record.get("idea") or "").strip(),
                "visual_description": (record.get("visual_description") or "").strip(),
                "brief": task["brief"],
            }
            render_entries.append(entry)
            flat_rows.append(
                {
                    "case_id": case_id,
                    "task_id": entry["task_id"],
                    "task_type": entry["task_type"],
                    "task_subtype": entry["task_subtype"],
                    "model_tier": entry["model_tier"],
                    "model_id": entry["model_id"],
                    "model_display_name": entry["model_display_name"],
                    "aspect_ratio": entry["aspect_ratio"],
                    "image_size": entry["image_size"],
                    "prompt_file": entry["prompt_file"],
                    "out": entry["out"],
                    "response_json": entry["response_json"],
                    "brief": entry["brief"],
                    "core_idea": entry["core_idea"],
                    "visual_description": entry["visual_description"],
                }
            )

    task_rows = []
    for task in selected_tasks:
        task_rows.append(
            {
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "task_subtype": task.get("task_subtype", ""),
                "brief": task["brief"],
            }
        )

    manifest = {
        "protocol": "cross_modal_grounding_v1",
        "seed": args.seed,
        "clean_root": str(clean_root),
        "source": str(clean_root / "official_extracted_all.jsonl"),
        "tasks_per_family": args.tasks_per_family,
        "task_count": len(selected_tasks),
        "models": REPRESENTATIVE_MODELS,
        "image_model": args.image_model,
        "image_size": args.image_size,
        "render_count": len(render_entries),
        "entries": render_entries,
        "notes": [
            "Tasks are selected by stratified random sampling, 10 per task family.",
            "Representative models are provisional until final text-level leaderboard tiers are frozen.",
            "Each selected model-task official extracted response is rendered once.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "render_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "selected_tasks.json").write_text(json.dumps(task_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(
        output_dir / "selected_tasks.csv",
        task_rows,
        ["task_id", "task_type", "task_subtype", "brief"],
    )
    write_csv(
        output_dir / "render_manifest.csv",
        flat_rows,
        [
            "case_id",
            "task_id",
            "task_type",
            "task_subtype",
            "model_tier",
            "model_id",
            "model_display_name",
            "aspect_ratio",
            "image_size",
            "prompt_file",
            "out",
            "response_json",
            "brief",
            "core_idea",
            "visual_description",
        ],
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", default=str(DEFAULT_CLEAN_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--tasks-per-family", type=int, default=10)
    parser.add_argument("--image-model", default="openai/gpt-5.4-image-2")
    parser.add_argument("--image-size", default="1K")
    return parser.parse_args()


def main() -> int:
    manifest = build(parse_args())
    print(
        json.dumps(
            {
                "output": str(Path(manifest["entries"][0]["prompt_file"]).parents[3]),
                "task_count": manifest["task_count"],
                "render_count": manifest["render_count"],
                "seed": manifest["seed"],
                "image_model": manifest["image_model"],
                "image_size": manifest["image_size"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
