#!/usr/bin/env python3
"""Promote completed idea samples to raw_outputs/ and extracted/.

This is a local filesystem stage: it does not call any LLM. The official
leaderboard response is sample_000 unless it is invalid, in which case the
first valid sample is used and recorded as a fallback.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import read_json, write_json  # noqa: E402


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _valid_sample(data: dict[str, Any]) -> bool:
    return bool(
        not data.get("generation_error")
        and data.get("raw_output")
        and data.get("core_idea")
        and data.get("visual_description")
    )


def _load_models_from_progress(paths: list[Path]) -> list[str]:
    models: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        data = read_json(path)
        for model in data.get("models", []):
            if model not in seen:
                seen.add(model)
                models.append(model)
    return models


def _split_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _find_valid_sample(run_dir: Path, model: str, task_id: str, samples_per_model: int) -> tuple[dict[str, Any] | None, int, str | None]:
    first_error: str | None = None
    for idx in range(samples_per_model):
        path = run_dir / "idea_samples" / model / task_id / f"sample_{idx:03d}.json"
        if not path.exists():
            if first_error is None:
                first_error = f"missing:{path}"
            continue
        try:
            sample = read_json(path)
        except Exception as exc:  # noqa: BLE001 - diagnostics only
            if first_error is None:
                first_error = f"json_read_error:{type(exc).__name__}:{path}"
            continue
        if _valid_sample(sample):
            return sample, idx, None
        if first_error is None:
            first_error = f"invalid_or_empty:{path}"
    return None, -1, first_error


def _promote_one(job: tuple[str, str, str, int, bool]) -> dict[str, Any]:
    run_id, model, task_id, samples_per_model, dry_run = job
    run_dir = ROOT / "data" / "runs" / run_id
    sample, sample_index, error = _find_valid_sample(run_dir, model, task_id, samples_per_model)
    if sample is None:
        return {
            "ok": False,
            "run_id": run_id,
            "model": model,
            "task_id": task_id,
            "sample_index": sample_index,
            "error": error or "no_valid_sample",
        }

    raw_record = {
        "run_id": run_id,
        "task_id": task_id,
        "task_type": sample.get("task_type"),
        "task_subtype": sample.get("task_subtype", ""),
        "model_id": model,
        "raw_output": sample.get("raw_output", ""),
        "sample_index": sample_index,
        "primary_fallback": sample_index != 0,
        "generation_missing": False,
        "prompt": sample.get("prompt"),
        "token_usage": sample.get("token_usage") or {},
        "timestamp": sample.get("timestamp"),
        "promoted_at_epoch": time.time(),
    }
    extracted_record = {
        "run_id": run_id,
        "task_id": task_id,
        "task_type": sample.get("task_type"),
        "task_subtype": sample.get("task_subtype", ""),
        "model_id": model,
        "task_input": (sample.get("prompt") or {}).get("user"),
        "raw_output": sample.get("raw_output", ""),
        "idea": sample.get("core_idea", ""),
        "core_idea": sample.get("core_idea", ""),
        "visual_description": sample.get("visual_description", ""),
        "sample_index": sample_index,
        "primary_fallback": sample_index != 0,
        "generation_missing": False,
        "token_usage": sample.get("token_usage") or {},
        "extracted_at_epoch": time.time(),
        "extraction_source": "idea_samples_primary_promotion",
    }
    if not dry_run:
        raw_path = run_dir / "raw_outputs" / model / f"{task_id}.json"
        extracted_path = run_dir / "extracted" / model / f"{task_id}.json"
        write_json(raw_path, raw_record)
        write_json(extracted_path, extracted_record)
    return {
        "ok": True,
        "run_id": run_id,
        "model": model,
        "task_id": task_id,
        "sample_index": sample_index,
        "fallback": sample_index != 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote completed generation outputs to raw_outputs/ and extracted/.")
    parser.add_argument("--manifest", default="config/full400_shards_v2_singlepass/manifest.yaml")
    parser.add_argument(
        "--progress-files",
        default=(
            "final_full_experiment_english/generation_openrouter_deepseek_progress.json,"
            "final_full_experiment_english/generation_deepseek_r1_openrouter_progress.json"
        ),
    )
    parser.add_argument("--models", default="", help="Optional comma-separated model list. Overrides progress-files.")
    parser.add_argument("--samples-per-model", type=int, default=3)
    parser.add_argument("--workers", type=int, default=500)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--progress-file", default="final_full_experiment_english/promote_completed_extracted_progress.json")
    args = parser.parse_args()

    manifest = _read_yaml(ROOT / args.manifest)
    shards = manifest.get("shards", [])
    run_task_pairs: list[tuple[str, list[str]]] = [
        (str(shard["run_id"]), [str(x) for x in shard.get("task_ids", [])])
        for shard in shards
    ]
    if args.models:
        models = _split_csv(args.models)
    else:
        progress_paths = [ROOT / p for p in _split_csv(args.progress_files)]
        models = _load_models_from_progress(progress_paths)
    if not models:
        raise SystemExit("No models selected.")

    jobs: list[tuple[str, str, str, int, bool]] = []
    for run_id, task_ids in run_task_pairs:
        for task_id in task_ids:
            for model in models:
                jobs.append((run_id, model, task_id, args.samples_per_model, args.dry_run))

    progress_file = ROOT / args.progress_file
    started = time.time()
    lock = threading.Lock()
    by_model_done: Counter[str] = Counter()
    by_model_fallback: Counter[str] = Counter()
    by_model_error: Counter[str] = Counter()
    recent_errors: list[dict[str, Any]] = []
    done = 0

    print(f"[promote] models={len(models)} tasks={sum(len(x[1]) for x in run_task_pairs)} jobs={len(jobs)} workers={args.workers}", flush=True)
    print("[promote] selected models:", ",".join(models), flush=True)

    def write_progress() -> None:
        elapsed = max(0.001, time.time() - started)
        state = {
            "started_at_epoch": started,
            "elapsed_s": round(elapsed, 2),
            "models": models,
            "total_jobs": len(jobs),
            "done_jobs": done,
            "percent": round(100.0 * done / len(jobs), 2) if jobs else 100.0,
            "rate_per_s": round(done / elapsed, 3),
            "by_model": {
                model: {
                    "done": by_model_done.get(model, 0),
                    "fallback": by_model_fallback.get(model, 0),
                    "errors": by_model_error.get(model, 0),
                }
                for model in models
            },
            "recent_errors": recent_errors[-30:],
        }
        write_json(progress_file, state)

    write_progress()
    workers = max(1, int(args.workers))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_promote_one, job) for job in jobs]
        with tqdm(total=len(jobs), desc="promote extracted", unit="item") as pbar:
            for fut in as_completed(futures):
                row = fut.result()
                with lock:
                    done += 1
                    model = str(row.get("model"))
                    by_model_done[model] += 1
                    if row.get("fallback"):
                        by_model_fallback[model] += 1
                    if not row.get("ok"):
                        by_model_error[model] += 1
                        recent_errors.append(row)
                    write_progress()
                    errors = sum(by_model_error.values())
                    fallback = sum(by_model_fallback.values())
                pbar.update(1)
                pbar.set_postfix(errors=errors, fallback=fallback, refresh=False)

    write_progress()
    errors = sum(by_model_error.values())
    fallback = sum(by_model_fallback.values())
    print(f"[promote] done={done}/{len(jobs)} fallback={fallback} errors={errors}")
    for model in models:
        print(
            f"  {model:<38} done={by_model_done.get(model, 0):>4} "
            f"fallback={by_model_fallback.get(model, 0):>3} errors={by_model_error.get(model, 0):>3}"
        )
    print(f"[promote] progress file: {progress_file}")
    if errors:
        print("[promote] recent errors:")
        for row in recent_errors[-20:]:
            print(json.dumps(row, ensure_ascii=False))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
