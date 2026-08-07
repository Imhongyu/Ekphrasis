"""
Run the final primary-only active-BT evaluation for Ekphrasis.

This script intentionally excludes swap diagnostics, auxiliary judges, and
double-judge checks. It uses the official primary responses only.
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.runner.pairwise_bt import PairwiseBTConfig, run_pairwise_bt


DEFAULT_CLEAN_ROOT = ROOT / "final_complete_experiment_clean_data"
DEFAULT_TASK_SOURCE_ROOT = ROOT / "data" / "runs" / "20260503_0320_full" / "tasks_with_checklists_en"
DEFAULT_RUN_ID = "final_primary_activebt_400"
DEFAULT_OUTPUT_SUBDIR = "pairwise_primary_activebt50"
DEFAULT_DIMENSIONS = ("usefulness", "expressiveness", "novelty")
DEFAULT_TASK_TYPES = ("abstraction", "combination", "transformation", "adaption")


class OverallProgress:
    def __init__(self, run_dir: Path, total: int, initial_done: int = 0) -> None:
        self.run_dir = run_dir
        self.path = run_dir / "primary_activebt_progress_state.json"
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.total = max(1, int(total))
        self.done = max(0, int(initial_done))
        self.current_dimension = "preflight"
        self.last_write = 0.0
        self.bar = tqdm(
            total=self.total,
            initial=min(self.done, self.total),
            desc="primary active-BT total",
            unit="call",
            dynamic_ncols=True,
            leave=True,
        )
        self.write(force=True)

    def set_dimension(self, dimension: str) -> None:
        self.current_dimension = dimension
        self.write(force=True)

    def advance(self, delta: int, dimension: str) -> None:
        self.current_dimension = dimension
        self.done += int(delta)
        self.bar.update(int(delta))
        self.write()

    def write(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self.last_write < 1.0:
            return
        self.last_write = now
        state = {
            "run_id": self.run_dir.name,
            "started_at": self.started_at,
            "last_update_at": datetime.now(timezone.utc).isoformat(),
            "current_stage": "primary_active_bt",
            "current_dimension": self.current_dimension,
            "overall_done": self.done,
            "overall_total": self.total,
            "overall_percent": round(100.0 * self.done / max(1, self.total), 3),
            "active_workers_target": 500,
            "output_subdir": DEFAULT_OUTPUT_SUBDIR,
        }
        self.path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def close(self) -> None:
        self.write(force=True)
        self.bar.close()


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_json_tree(src_root: Path, dst_root: Path) -> int:
    count = 0
    for src in sorted(src_root.glob("*/*.json")):
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        count += 1
    return count


def _prepare_extracted(clean_root: Path, run_dir: Path) -> int:
    index_path = clean_root / "official_extracted_index.csv"
    if not index_path.exists():
        raise FileNotFoundError(index_path)
    extracted_root = run_dir / "extracted"
    count = 0
    with index_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rel_path = row.get("path") or ""
            model = row.get("model_id") or ""
            task_id = row.get("task_id") or ""
            if not rel_path or not model or not task_id:
                continue
            src = clean_root / rel_path
            if not src.exists():
                raise FileNotFoundError(src)
            dst = extracted_root / model / f"{task_id}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
            count += 1
    return count


def _task_count(tasks_root: Path, task_types: Iterable[str]) -> int:
    return sum(1 for task_type in task_types for _ in (tasks_root / task_type).glob("*.json"))


def _count_existing_calls(run_dir: Path, output_subdir: str, dimensions: Iterable[str]) -> int:
    done = 0
    for dimension in dimensions:
        path = run_dir / output_subdir / dimension / "comparisons.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not item.get("auto_decision"):
                    done += 1
    return done


def _models_from_manifest(clean_root: Path) -> List[str]:
    manifest = _read_json(clean_root / "clean_data_manifest.json")
    models = manifest.get("models") or []
    if not isinstance(models, list) or not models:
        raise ValueError("No models found in clean_data_manifest.json")
    return [str(model) for model in models]


def _validate_prepared(run_dir: Path, task_types: Iterable[str], models: List[str]) -> Dict[str, int]:
    tasks_root = run_dir / "tasks_with_checklists"
    extracted_root = run_dir / "extracted"
    task_total = _task_count(tasks_root, task_types)
    extracted_total = sum(1 for model in models for _ in (extracted_root / model).glob("*.json"))
    missing = 0
    for task_path in tasks_root.glob("*/*.json"):
        task_id = task_path.stem
        for model in models:
            if not (extracted_root / model / f"{task_id}.json").exists():
                missing += 1
    return {"tasks": task_total, "extracted": extracted_total, "missing_extracted": missing}


def _write_score_tables(run_dir: Path, output_subdir: str, dimensions: Iterable[str]) -> None:
    rows: Dict[str, Dict[str, Any]] = {}
    summaries: Dict[str, Any] = {}
    for dimension in dimensions:
        path = run_dir / output_subdir / dimension / "leaderboard.json"
        if not path.exists():
            continue
        data = _read_json(path)
        summaries[dimension] = {
            "comparison_count": data.get("comparison_count"),
            "raw_comparison_count": data.get("raw_comparison_count"),
            "judge_call_count": data.get("judge_call_count"),
        }
        for rank, item in enumerate(data.get("leaderboard") or [], start=1):
            model = str(item.get("model"))
            row = rows.setdefault(model, {"model": model})
            row[f"{dimension}_rank"] = rank
            row[f"{dimension}_score"] = float(item.get("raw_score_0_100") or 0.0)
            row[f"{dimension}_bt_skill"] = float(item.get("bt_skill") or 0.0)
            row[f"{dimension}_ties"] = item.get("ties")
    for row in rows.values():
        scores = [float(row.get(f"{dimension}_score", 0.0)) for dimension in dimensions]
        row["overall_vci"] = sum(scores) / len(scores) if scores else 0.0
    ordered = sorted(rows.values(), key=lambda x: x.get("overall_vci", 0.0), reverse=True)
    for rank, row in enumerate(ordered, start=1):
        row["overall_rank"] = rank
    out_csv = run_dir / "primary_activebt_model_scores.csv"
    fieldnames = [
        "overall_rank",
        "model",
        "overall_vci",
        "usefulness_rank",
        "usefulness_score",
        "expressiveness_rank",
        "expressiveness_score",
        "novelty_rank",
        "novelty_score",
        "usefulness_bt_skill",
        "expressiveness_bt_skill",
        "novelty_bt_skill",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)
    out_json = run_dir / "primary_activebt_summary.json"
    out_json.write_text(
        json.dumps({"scores": ordered, "dimension_summaries": summaries}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = ArgumentParser(description="Run final primary-only active-BT evaluation.")
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--clean-root", type=Path, default=DEFAULT_CLEAN_ROOT)
    parser.add_argument("--task-source-root", type=Path, default=DEFAULT_TASK_SOURCE_ROOT)
    parser.add_argument("--models-config-path", type=Path, default=None)
    parser.add_argument("--cliche-profiles-root", type=Path, default=None)
    parser.add_argument("--budget-per-question", type=int, default=50)
    parser.add_argument("--workers", type=int, default=250)
    parser.add_argument("--active-batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--judge-model", default="deepseek-v4-flash-official")
    parser.add_argument("--json-repair-model", default="deepseek-v4-flash-official")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    args = parser.parse_args()

    clean_root = args.clean_root.resolve()
    run_dir = clean_root / "data" / "runs" / args.run_id
    tasks_root = run_dir / "tasks_with_checklists"
    extracted_root = run_dir / "extracted"
    output_subdir = DEFAULT_OUTPUT_SUBDIR
    models = _models_from_manifest(clean_root)
    models_config = args.models_config_path or (clean_root / "config" / "models.yaml")
    cliche_root = args.cliche_profiles_root or (
        clean_root / "tig_task_cache_full_v1" / "cliche_profiles_l2mo"
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_prepare:
        task_count = _copy_json_tree(args.task_source_root.resolve(), tasks_root)
        extracted_count = _prepare_extracted(clean_root, run_dir)
    else:
        task_count = _task_count(tasks_root, DEFAULT_TASK_TYPES)
        extracted_count = sum(1 for model in models for _ in (extracted_root / model).glob("*.json"))

    validation = _validate_prepared(run_dir, DEFAULT_TASK_TYPES, models)
    prep_summary = {
        "run_id": args.run_id,
        "run_dir": str(run_dir),
        "task_source_root": str(args.task_source_root.resolve()),
        "clean_root": str(clean_root),
        "models": models,
        "copied_or_existing_tasks": task_count,
        "copied_or_existing_extracted": extracted_count,
        "validation": validation,
        "budget_per_question": args.budget_per_question,
        "dimensions": list(DEFAULT_DIMENSIONS),
        "expected_primary_judge_calls": validation["tasks"] * len(DEFAULT_DIMENSIONS) * args.budget_per_question,
        "workers": args.workers,
        "active_batch_size": args.active_batch_size,
        "effective_deepseek_concurrency_target": args.workers * args.active_batch_size,
        "judge_model": args.judge_model,
        "json_repair_model": args.json_repair_model,
        "output_subdir": output_subdir,
        "cliche_profiles_root": str(cliche_root),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "primary_activebt_run_config.json").write_text(
        json.dumps(prep_summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(prep_summary, indent=2))

    if validation["tasks"] != 400:
        raise RuntimeError(f"Expected 400 tasks, found {validation['tasks']}")
    if validation["extracted"] != 5600 or validation["missing_extracted"] != 0:
        raise RuntimeError(f"Extracted validation failed: {validation}")
    if not cliche_root.exists():
        raise FileNotFoundError(cliche_root)
    if args.dry_run:
        print("[dry-run] Prepared and validated inputs only. No judge calls made.")
        return

    expected_total = validation["tasks"] * len(DEFAULT_DIMENSIONS) * args.budget_per_question
    initial_done = _count_existing_calls(run_dir, output_subdir, DEFAULT_DIMENSIONS)
    progress = OverallProgress(run_dir=run_dir, total=expected_total, initial_done=initial_done)
    try:
        for dimension in DEFAULT_DIMENSIONS:
            progress.set_dimension(dimension)
            config = PairwiseBTConfig(
                run_id=args.run_id,
                dimension=dimension,
                task_types=DEFAULT_TASK_TYPES,
                tasks_root=tasks_root,
                extracted_root=extracted_root,
                output_root=run_dir,
                models_config_path=models_config,
                target_models=tuple(models),
                output_subdir=output_subdir,
                judge_model_name=args.judge_model,
                json_repair_model_name=args.json_repair_model,
                budget_per_question=args.budget_per_question,
                workers=args.workers,
                seed=args.seed,
                double_judge=False,
                active_batch_size=args.active_batch_size,
                pair_mode="active",
                direction_mode="hash",
                cliche_profiles_root=cliche_root,
                resume=True,
                dry_run=False,
                bootstrap_samples=200,
                rank_probability_samples=4000,
                progress_callback=progress.advance,
            )
            run_pairwise_bt(config)
            _write_score_tables(run_dir, output_subdir, DEFAULT_DIMENSIONS)
        progress.set_dimension("analysis")
        _write_score_tables(run_dir, output_subdir, DEFAULT_DIMENSIONS)
    finally:
        progress.close()

    print(f"[done] Results: {run_dir}")
    print(f"[done] Score table: {run_dir / 'primary_activebt_model_scores.csv'}")
    print(f"[done] Progress state: {run_dir / 'primary_activebt_progress_state.json'}")


if __name__ == "__main__":
    main()
