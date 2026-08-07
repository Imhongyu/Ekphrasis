#!/usr/bin/env python3
"""Generate repeated idea samples without overwriting raw_outputs."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import re
import sys
import threading
import time
from typing import Any

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompts.generation.abstraction import build_abstraction_prompt  # noqa: E402
from prompts.generation.adaption import build_adaption_prompt  # noqa: E402
from prompts.generation.combination import build_combination_prompt  # noqa: E402
from prompts.generation.transformation import build_transformation_prompt  # noqa: E402
from src.clients.llm_gateway import LLMGateway  # noqa: E402
from src.utils.english_only import assert_no_han  # noqa: E402
from src.utils.datetime_cn import now_iso_cn  # noqa: E402
from src.utils.io import list_task_files, read_json, write_json  # noqa: E402


_gateway_local = threading.local()


def _thread_gateway() -> LLMGateway:
    gw = getattr(_gateway_local, "gw", None)
    if gw is None:
        gw = LLMGateway()
        _gateway_local.gw = gw
    return gw


def _load_models(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return list((yaml.safe_load(f) or {}).get("models") or [])


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _prompt_for_task(task: dict[str, Any]) -> dict[str, str]:
    task_type = task.get("task_type", "")
    if task_type == "abstraction":
        return build_abstraction_prompt(task)
    if task_type == "combination":
        return build_combination_prompt(task)
    if task_type == "transformation":
        return build_transformation_prompt(task)
    if task_type == "adaption":
        return build_adaption_prompt(task)
    raise ValueError(f"Unsupported task_type: {task_type}")


def _parse_generation_text(text: str) -> dict[str, str]:
    raw = text.strip()
    if not raw:
        return {"core_idea": "", "visual_description": ""}
    split = re.split(
        r"(?:^|\s)(?:#+\s*)?(?:\*\*)?\s*2\.\s*Visual Description\s*:?\s*(?:\*\*)?\s*:?",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )
    if len(split) == 1:
        split = re.split(
            r"(?:^|\s)(?:#+\s*)?(?:\*\*)?\s*Visual Description\s*:?\s*(?:\*\*)?\s*:?",
            raw,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
    idea = re.sub(
        r"^\s*(?:#+\s*)?(?:\*\*)?\s*(?:1\.\s*)?Core Idea\s*:?\s*(?:\*\*)?\s*:?",
        "",
        split[0],
        flags=re.IGNORECASE,
    )
    visual = split[1] if len(split) > 1 else ""
    return {
        "core_idea": _clean_section(idea),
        "visual_description": _clean_section(visual),
    }


def _clean_section(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("**", "").strip()).strip()


def _load_tasks(tasks_root: Path, task_types: list[str], task_ids: set[str] | None) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for task_type in task_types:
        for path in list_task_files(tasks_root, task_type):
            if path.name == "summary.json":
                continue
            task = read_json(path)
            if task_ids and str(task.get("task_id")) not in task_ids:
                continue
            tasks.append(task)
    return tasks


def _run_one(
    *,
    run_id: str,
    task: dict[str, Any],
    model: dict[str, Any],
    sample_index: int,
    output_root: Path,
    overwrite: bool,
    workers: int,
) -> None:
    model_name = str(model.get("name") or model.get("model_id"))
    task_id = str(task.get("task_id") or "")
    out_path = output_root / model_name / task_id / f"sample_{sample_index:03d}.json"
    if out_path.exists() and not overwrite:
        existing = read_json(out_path)
        if (
            not existing.get("generation_error")
            and existing.get("raw_output")
            and existing.get("core_idea")
            and existing.get("visual_description")
        ):
            return
        if existing.get("raw_output") and not existing.get("generation_error"):
            parsed_existing = _parse_generation_text(str(existing.get("raw_output") or ""))
            if parsed_existing.get("core_idea") and parsed_existing.get("visual_description"):
                existing["core_idea"] = parsed_existing["core_idea"]
                existing["visual_description"] = parsed_existing["visual_description"]
                write_json(out_path, existing)
                return
    prompt = _prompt_for_task(task)
    assert_no_han(task, context=f"generation task input {task_id}")
    assert_no_han(prompt, context=f"generation prompt {task_id}")
    gateway = _thread_gateway() if workers > 1 else LLMGateway()
    messages = [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user"]},
    ]
    generation_error = None
    response: dict[str, Any] = {}
    raw_output = ""
    parsed = {"core_idea": "", "visual_description": ""}
    max_attempts = max(1, int(os.getenv("GENERATION_MAX_ATTEMPTS", "4")))
    for attempt in range(1, max_attempts + 1):
        try:
            response = gateway.chat(model_config=model, messages=messages)
            raw_output = gateway.extract_text(model_config=model, response=response)
            parsed = _parse_generation_text(raw_output)
            generation_error = None
            break
        except Exception as exc:
            generation_error = f"{type(exc).__name__}: {str(exc)[:1000]}"
            if attempt < max_attempts:
                time.sleep(min(45.0, 2.0 * (2 ** (attempt - 1))))
    write_json(
        out_path,
        {
            "run_id": run_id,
            "task_id": task_id,
            "task_type": task.get("task_type"),
            "task_subtype": task.get("task_subtype", ""),
            "model_id": model_name,
            "sample_index": sample_index,
            "raw_output": raw_output,
            "core_idea": parsed["core_idea"],
            "visual_description": parsed["visual_description"],
            "prompt": prompt,
            "token_usage": response.get("usage") or {},
            "generation_error": generation_error,
            "timestamp": now_iso_cn(),
        },
    )


def main() -> None:
    parser = ArgumentParser(description="Generate repeated Core Idea samples for cliché profile construction")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--models", required=True, help="Comma-separated model names")
    parser.add_argument("--task-types", default="abstraction,combination,transformation,adaption")
    parser.add_argument("--task-ids", default="")
    parser.add_argument("--samples-per-model", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--models-config", default="config/models.yaml")
    parser.add_argument("--tasks-root", default="")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    run_dir = ROOT / "data" / "runs" / args.run_id
    tasks_root = Path(args.tasks_root) if args.tasks_root else run_dir / "tasks"
    output_root = Path(args.output_root) if args.output_root else run_dir / "idea_samples"
    selected_models = set(_split_csv(args.models))
    selected_task_ids = set(_split_csv(args.task_ids)) if args.task_ids else None

    gateway = LLMGateway()
    model_configs = []
    for model in _load_models(ROOT / args.models_config):
        name = model.get("name") or model.get("model_id")
        if name in selected_models:
            if not gateway.supports_model(model):
                raise ValueError(f"No runtime for model: {name}")
            model_configs.append(model)
    missing = selected_models - {str(m.get("name") or m.get("model_id")) for m in model_configs}
    if missing:
        raise ValueError(f"Models not found: {sorted(missing)}")

    tasks = _load_tasks(tasks_root, _split_csv(args.task_types), selected_task_ids)
    jobs = [
        (task, model, sample_index)
        for task in tasks
        for model in model_configs
        for sample_index in range(args.samples_per_model)
    ]
    workers = max(1, int(args.workers))
    print(f"[idea-samples] tasks={len(tasks)} models={len(model_configs)} jobs={len(jobs)} workers={workers}")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(
                _run_one,
                run_id=args.run_id,
                task=task,
                model=model,
                sample_index=sample_index,
                output_root=output_root,
                overwrite=args.overwrite,
                workers=workers,
            )
            for task, model, sample_index in jobs
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="idea samples", unit="sample"):
            fut.result()


if __name__ == "__main__":
    main()
