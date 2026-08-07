#!/usr/bin/env python3
"""Run generation only across full-run shards with model-level progress.

This runner never starts promotion, L2MO, pairwise, or reporting. It is meant
for filling `idea_samples/` safely before downstream evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_generate_idea_samples import _run_one  # noqa: E402
from src.clients.llm_gateway import LLMGateway  # noqa: E402
from src.utils.io import read_json, write_json  # noqa: E402


def _split_csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_models(path: Path) -> dict[str, dict[str, Any]]:
    data = _read_yaml(path)
    return {str(m.get("name") or m.get("model_id")): m for m in data.get("models", [])}


def _task_path(source_root: Path, task_id: str) -> Path:
    for family in ("abstraction", "combination", "transformation", "adaption"):
        p = source_root / family / f"{task_id}.json"
        if p.exists():
            return p
    matches = sorted(source_root.glob(f"*/{task_id}.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Task not found in {source_root}: {task_id}")


def _ensure_shard_tasks(run_dir: Path, source_root: Path, task_ids: list[str]) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for task_id in task_ids:
        src = _task_path(source_root, task_id)
        task = read_json(src)
        task_type = str(task.get("task_type") or src.parent.name)
        for subdir in ("tasks", "tasks_with_checklists"):
            dst = run_dir / subdir / task_type / f"{task_id}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
        tasks.append(task)
    return tasks


def _sample_path(run_dir: Path, model_name: str, task_id: str, sample_index: int) -> Path:
    return run_dir / "idea_samples" / model_name / task_id / f"sample_{sample_index:03d}.json"


def _valid_sample(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = read_json(path)
    except Exception:
        return False
    return bool(
        not data.get("generation_error")
        and data.get("raw_output")
        and data.get("core_idea")
        and data.get("visual_description")
    )


def _sample_error(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        data = read_json(path)
    except Exception as exc:  # noqa: BLE001 - diagnostic only
        return f"json_read_error:{type(exc).__name__}"
    err = data.get("generation_error")
    if err:
        text = str(err).replace("\n", " ")
        return text[:180]
    if not (data.get("core_idea") and data.get("visual_description")):
        return "invalid_parse_or_empty_field"
    return None


def _status_snapshot(
    *,
    started_at: float,
    run_ids: list[str],
    models: list[str],
    samples_per_model: int,
    total_jobs: int,
    done_jobs: int,
    skipped_valid: int,
    failed_jobs: int,
    by_model_done: dict[str, int],
    by_model_valid: dict[str, int],
    by_model_failed: dict[str, int],
    recent_errors: list[dict[str, str]],
) -> dict[str, Any]:
    elapsed = max(0.001, time.time() - started_at)
    return {
        "started_at_epoch": started_at,
        "elapsed_s": round(elapsed, 2),
        "run_ids": run_ids,
        "models": models,
        "samples_per_model": samples_per_model,
        "total_jobs": total_jobs,
        "done_jobs": done_jobs,
        "skipped_valid": skipped_valid,
        "failed_jobs": failed_jobs,
        "percent": round(100.0 * done_jobs / total_jobs, 2) if total_jobs else 100.0,
        "rate_per_s": round(done_jobs / elapsed, 3),
        "by_model": {
            model: {
                "done": by_model_done.get(model, 0),
                "valid_total": by_model_valid.get(model, 0),
                "failed_total": by_model_failed.get(model, 0),
            }
            for model in models
        },
        "recent_errors": recent_errors[-30:],
    }


def _print_model_table(
    *,
    models: list[str],
    per_model_total: int,
    by_model_done: dict[str, int],
    by_model_valid: dict[str, int],
    by_model_failed: dict[str, int],
) -> None:
    lines = ["\nPer-model progress:"]
    for model in models:
        done = by_model_done.get(model, 0)
        valid = by_model_valid.get(model, 0)
        failed = by_model_failed.get(model, 0)
        pct = 100.0 * done / per_model_total if per_model_total else 100.0
        lines.append(f"  {model:<38} done={done:>4}/{per_model_total:<4} {pct:>5.1f}% valid={valid:>4} errors={failed:>4}")
    tqdm.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generation-only shard runner.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--models-config", default="config/models.yaml")
    parser.add_argument("--providers", default="openrouter,deepseek", help="Allowed providers for this pass.")
    parser.add_argument("--exclude-providers", default="poe")
    parser.add_argument("--exclude-models", default="", help="Comma-separated model names to skip in this pass.")
    parser.add_argument("--samples-per-model", type=int, default=0, help="0 means use shard config.")
    parser.add_argument("--workers", type=int, default=100)
    parser.add_argument("--shards", default="", help="Optional shard indexes, e.g. 1-20 or 1,2,5.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--progress-file", default="")
    args = parser.parse_args()

    os.environ.setdefault("OPENROUTER_MAX_ATTEMPTS", "8")
    os.environ.setdefault("OPENROUTER_HTTP_TIMEOUT", "90")
    os.environ.setdefault("DEEPSEEK_MAX_ATTEMPTS", "8")
    os.environ.setdefault("DEEPSEEK_HTTP_TIMEOUT", "90")
    os.environ.setdefault("GENERATION_MAX_ATTEMPTS", "4")

    manifest_path = ROOT / args.manifest
    manifest = _read_yaml(manifest_path)
    source_root = ROOT / str(manifest.get("source_tasks_root"))
    model_cfgs = _load_models(ROOT / args.models_config)
    allowed = set(_split_csv(args.providers))
    excluded = set(_split_csv(args.exclude_providers))
    excluded_models = set(_split_csv(args.exclude_models))

    shard_filter: set[int] | None = None
    if args.shards:
        shard_filter = set()
        for item in _split_csv(args.shards):
            if "-" in item:
                a, b = item.split("-", 1)
                shard_filter.update(range(int(a), int(b) + 1))
            else:
                shard_filter.add(int(item))

    selected_shards = [
        shard for shard in manifest.get("shards", [])
        if shard_filter is None or int(shard.get("index")) in shard_filter
    ]
    if not selected_shards:
        raise SystemExit("No shards selected.")

    manifest_subjects = list(manifest.get("subject_models") or [])
    models: list[str] = []
    skipped_models: dict[str, str] = {}
    gateway = LLMGateway()
    for name in manifest_subjects:
        if name in excluded_models:
            skipped_models[name] = "excluded_model"
            continue
        cfg = model_cfgs.get(name)
        if not cfg:
            skipped_models[name] = "missing_config"
            continue
        provider = str(cfg.get("provider") or "")
        if provider in excluded:
            skipped_models[name] = f"excluded_provider:{provider}"
            continue
        if provider not in allowed:
            skipped_models[name] = f"provider_not_allowed:{provider}"
            continue
        if not gateway.supports_model(cfg):
            skipped_models[name] = "missing_runtime"
            continue
        models.append(name)
    if not models:
        raise SystemExit("No models selected after provider filtering.")

    jobs: list[tuple[dict[str, Any], dict[str, Any], int, Path, str, bool]] = []
    run_ids: list[str] = []
    samples_per_model = args.samples_per_model
    for shard in selected_shards:
        config_path = ROOT / str(shard.get("config"))
        shard_cfg = _read_yaml(config_path)
        run_id = str(shard_cfg.get("run_id") or shard.get("run_id"))
        run_ids.append(run_id)
        run_dir = ROOT / "data" / "runs" / run_id
        task_ids = [str(x) for x in shard_cfg.get("task_ids") or shard.get("task_ids") or []]
        tasks = _ensure_shard_tasks(run_dir, source_root, task_ids)
        shard_samples = samples_per_model or int(shard_cfg.get("samples_per_model") or 3)
        for task in tasks:
            task_id = str(task.get("task_id") or "")
            for model_name in models:
                model_cfg = model_cfgs[model_name]
                for sample_index in range(shard_samples):
                    path = _sample_path(run_dir, model_name, task_id, sample_index)
                    if not args.overwrite and _valid_sample(path):
                        continue
                    jobs.append((task, model_cfg, sample_index, run_dir, run_id, bool(_sample_error(path))))
    total_jobs = len(jobs)

    # Count totals from disk before starting.
    by_model_valid: Counter[str] = Counter()
    by_model_failed: Counter[str] = Counter()
    for shard in selected_shards:
        shard_cfg = _read_yaml(ROOT / str(shard.get("config")))
        run_dir = ROOT / "data" / "runs" / str(shard_cfg.get("run_id") or shard.get("run_id"))
        task_ids = [str(x) for x in shard_cfg.get("task_ids") or shard.get("task_ids") or []]
        shard_samples = samples_per_model or int(shard_cfg.get("samples_per_model") or 3)
        for task_id in task_ids:
            for model_name in models:
                for sample_index in range(shard_samples):
                    path = _sample_path(run_dir, model_name, task_id, sample_index)
                    if _valid_sample(path):
                        by_model_valid[model_name] += 1
                    elif _sample_error(path):
                        by_model_failed[model_name] += 1

    task_count = sum(len(shard.get("task_ids") or []) for shard in selected_shards)
    per_model_total = task_count * (samples_per_model or 3)
    expected_total = per_model_total * len(models)
    skipped_valid = expected_total - total_jobs
    by_model_done: Counter[str] = Counter(by_model_valid)
    failed_jobs = sum(by_model_failed.values())
    recent_errors: list[dict[str, str]] = []
    progress_file = Path(args.progress_file) if args.progress_file else ROOT / "generation_progress_state.json"
    started_at = time.time()
    lock = threading.Lock()

    print("[generation-only] selected models:", ",".join(models), flush=True)
    if skipped_models:
        print("[generation-only] skipped models:", json.dumps(skipped_models, ensure_ascii=False), flush=True)
    print(
        f"[generation-only] shards={len(selected_shards)} tasks={task_count} "
        f"expected_samples={expected_total} already_valid={skipped_valid} remaining_jobs={total_jobs} workers={args.workers}",
        flush=True,
    )
    _print_model_table(
        models=models,
        per_model_total=per_model_total,
        by_model_done=by_model_done,
        by_model_valid=by_model_valid,
        by_model_failed=by_model_failed,
    )

    def write_progress(done_jobs: int) -> None:
        state = _status_snapshot(
            started_at=started_at,
            run_ids=run_ids,
            models=models,
            samples_per_model=samples_per_model or 3,
            total_jobs=expected_total,
            done_jobs=done_jobs,
            skipped_valid=skipped_valid,
            failed_jobs=failed_jobs,
            by_model_done=by_model_done,
            by_model_valid=by_model_valid,
            by_model_failed=by_model_failed,
            recent_errors=recent_errors,
        )
        write_json(progress_file, state)

    done_counter = skipped_valid
    write_progress(done_counter)

    def run_job(job: tuple[dict[str, Any], dict[str, Any], int, Path, str, bool]) -> tuple[str, str, int, Path, str | None, bool]:
        task, model_cfg, sample_index, run_dir, run_id, had_previous_error = job
        model_name = str(model_cfg.get("name") or model_cfg.get("model_id"))
        task_id = str(task.get("task_id") or "")
        _run_one(
            run_id=run_id,
            task=task,
            model=model_cfg,
            sample_index=sample_index,
            output_root=run_dir / "idea_samples",
            overwrite=args.overwrite,
            workers=args.workers,
        )
        path = _sample_path(run_dir, model_name, task_id, sample_index)
        return model_name, task_id, sample_index, path, _sample_error(path), had_previous_error

    workers = max(1, int(args.workers))
    last_table = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(run_job, job) for job in jobs]
        pbar = tqdm(total=expected_total, initial=skipped_valid, desc="generation total", unit="sample")
        for fut in as_completed(futures):
            try:
                model_name, task_id, sample_index, path, error, had_previous_error = fut.result()
            except Exception as exc:  # noqa: BLE001 - keep whole run alive
                model_name, task_id, sample_index, path = "<runner>", "<unknown>", -1, Path("")
                error = f"runner_exception:{type(exc).__name__}: {str(exc)[:180]}"
                had_previous_error = False
            with lock:
                done_counter += 1
                by_model_done[model_name] += 1
                if error:
                    if not had_previous_error:
                        by_model_failed[model_name] += 1
                    else:
                        by_model_failed[model_name] = max(0, by_model_failed[model_name])
                    recent_errors.append(
                        {
                            "model": model_name,
                            "task_id": task_id,
                            "sample_index": str(sample_index),
                            "error": error,
                        }
                    )
                else:
                    if had_previous_error:
                        by_model_failed[model_name] = max(0, by_model_failed[model_name] - 1)
                    by_model_valid[model_name] += 1
                failed_jobs = sum(by_model_failed.values())
                write_progress(done_counter)
            pbar.update(1)
            pbar.set_postfix(errors=failed_jobs, refresh=False)
            now = time.time()
            if now - last_table > 30:
                _print_model_table(
                    models=models,
                    per_model_total=per_model_total,
                    by_model_done=by_model_done,
                    by_model_valid=by_model_valid,
                    by_model_failed=by_model_failed,
                )
                last_table = now
        pbar.close()

    _print_model_table(
        models=models,
        per_model_total=per_model_total,
        by_model_done=by_model_done,
        by_model_valid=by_model_valid,
        by_model_failed=by_model_failed,
    )
    if recent_errors:
        print("\nRecent errors:")
        for row in recent_errors[-20:]:
            print(f"  {row['model']} {row['task_id']} sample={row['sample_index']}: {row['error']}")
    write_progress(done_counter)
    print(f"[generation-only] progress file: {progress_file}")


if __name__ == "__main__":
    main()
