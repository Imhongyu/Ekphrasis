"""
Run final automated-evaluator reliability diagnostics on the merged 400-task run.

This runner intentionally targets final_complete_experiment_clean_data instead of
data/runs shards so fixed-count diagnostics are sampled once globally.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_llm_only_pilot import (  # noqa: E402
    _diagnose_aux,
    _diagnose_aux_agreement,
    _diagnose_order_effects,
    _diagnose_pairwise,
    _duplicate_consistency,
    _read_jsonl,
)
from src.runner.pairwise_bt import PairwiseBTConfig, run_pairwise_bt  # noqa: E402


RUN_ID = "final_primary_activebt_400"
PRIMARY_SUBDIR = "pairwise_primary_activebt50"
SWAP_SUBDIR = "pairwise_swap"
DOUBLECHECK_SUBDIR = "pairwise_doublecheck"
DIMENSIONS = ("usefulness", "expressiveness", "novelty")
DOUBLECHECK_DIMENSIONS = ("expressiveness", "novelty")
TASK_TYPES = ("abstraction", "combination", "transformation", "adaption")
AUX_JUDGES = ("gpt-5.4-mini-openrouter", "claude-sonnet-4.6-openrouter")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _models(clean_root: Path) -> list[str]:
    manifest = _load_json(clean_root / "clean_data_manifest.json")
    models = manifest.get("models") or []
    if not models:
        run_config = _load_json(clean_root / "data" / "runs" / RUN_ID / "primary_activebt_run_config.json")
        models = run_config.get("models") or []
    if not models:
        raise RuntimeError("No target models found in manifest or run config.")
    return [str(model) for model in models]


def _count_records(run_dir: Path, subdir: str, dimensions: tuple[str, ...]) -> int:
    total = 0
    for dimension in dimensions:
        path = run_dir / subdir / dimension / "comparisons.jsonl"
        if path.exists():
            total += sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return total


def _progress_writer(run_dir: Path, expected_total: int) -> Callable[[str, str, int], None]:
    state_path = run_dir / "reliability_diagnostics_progress_state.json"

    def write(stage: str, dimension: str, done: int) -> None:
        payload = {
            "run_id": RUN_ID,
            "stage": stage,
            "dimension": dimension,
            "done": done,
            "expected_total": expected_total,
            "percent": round(100.0 * done / max(1, expected_total), 3),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return write


def _run_dimension(
    *,
    run_dir: Path,
    clean_root: Path,
    models: list[str],
    dimension: str,
    output_subdir: str,
    judge_model: str,
    json_repair_model: str,
    workers: int,
    pair_sample_count: int,
    direction_mode: str,
    double_judge: bool,
    dry_run: bool,
    progress_callback: Callable[[int, str], None] | None = None,
) -> None:
    config = PairwiseBTConfig(
        run_id=RUN_ID,
        dimension=dimension,
        task_types=TASK_TYPES,
        tasks_root=run_dir / "tasks_with_checklists",
        extracted_root=run_dir / "extracted",
        output_root=run_dir,
        models_config_path=clean_root / "config" / "models.yaml",
        target_models=tuple(models),
        output_subdir=output_subdir,
        judge_model_name=judge_model,
        json_repair_model_name=json_repair_model,
        budget_per_question=0,
        workers=workers,
        seed=42,
        double_judge=double_judge,
        active_batch_size=None,
        pair_mode="all_pairs_global",
        pair_sample_rate=1.0,
        pair_sample_count=pair_sample_count,
        direction_mode=direction_mode,
        cliche_profiles_root=clean_root / "tig_task_cache_full_v1" / "cliche_profiles_l2mo",
        resume=True,
        dry_run=dry_run,
        bootstrap_samples=200,
        rank_probability_samples=4000,
        cycle_min_samples=3,
        progress_callback=progress_callback,
    )
    print(
        f"[diagnostics] subdir={output_subdir} dim={dimension} judge={judge_model} "
        f"pairs={pair_sample_count} double={double_judge} workers={workers} dry_run={dry_run}",
        flush=True,
    )
    run_pairwise_bt(config)


def _write_report(run_dir: Path, models: list[str]) -> Path:
    aux_subdirs = [f"pairwise_aux_{judge.replace('/', '-')}" for judge in AUX_JUDGES]
    report = {
        "run_id": RUN_ID,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "primary_pairwise": _diagnose_pairwise(run_dir, PRIMARY_SUBDIR, models),
        "swap_pairwise": _diagnose_pairwise(run_dir, SWAP_SUBDIR, models),
        "doublecheck_pairwise": _diagnose_pairwise(run_dir, DOUBLECHECK_SUBDIR, models),
        "order_effects": _diagnose_order_effects(run_dir, PRIMARY_SUBDIR, SWAP_SUBDIR),
        "auxiliary_rank_correlations": _diagnose_aux(run_dir, PRIMARY_SUBDIR, aux_subdirs),
        "auxiliary_pair_agreement": _diagnose_aux_agreement(run_dir, PRIMARY_SUBDIR, aux_subdirs),
        "doublecheck_duplicate_consistency": {
            dimension: _duplicate_consistency(
                _read_jsonl(run_dir / DOUBLECHECK_SUBDIR / dimension / "comparisons.jsonl")
            )
            for dimension in DOUBLECHECK_DIMENSIONS
        },
        "record_counts": {
            "swap": _count_records(run_dir, SWAP_SUBDIR, DIMENSIONS),
            "doublecheck": _count_records(run_dir, DOUBLECHECK_SUBDIR, DOUBLECHECK_DIMENSIONS),
            **{
                aux_subdir: _count_records(run_dir, aux_subdir, DIMENSIONS)
                for aux_subdir in aux_subdirs
            },
        },
    }
    out = run_dir / "reliability_diagnostics_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final reliability diagnostics.")
    parser.add_argument("--clean-root", type=Path, default=ROOT / "final_complete_experiment_clean_data")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stages", default="swap,doublecheck,aux", help="Comma-separated: swap,doublecheck,aux,report")
    parser.add_argument("--swap-workers", type=int, default=100)
    parser.add_argument("--doublecheck-workers", type=int, default=50)
    parser.add_argument("--aux-workers", type=int, default=24)
    parser.add_argument("--swap-pair-sample-count", type=int, default=4000)
    parser.add_argument("--doublecheck-pair-sample-count", type=int, default=200)
    parser.add_argument("--aux-pair-sample-count", type=int, default=100)
    args = parser.parse_args()

    clean_root = args.clean_root.resolve()
    run_dir = clean_root / "data" / "runs" / RUN_ID
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    if not (clean_root / "tig_task_cache_full_v1" / "cliche_profiles_l2mo").exists():
        raise FileNotFoundError(clean_root / "tig_task_cache_full_v1" / "cliche_profiles_l2mo")

    target_models = _models(clean_root)
    stages = {stage.strip() for stage in args.stages.split(",") if stage.strip()}
    expected_total = 0
    if "swap" in stages:
        expected_total += len(DIMENSIONS) * args.swap_pair_sample_count
    if "doublecheck" in stages:
        expected_total += len(DOUBLECHECK_DIMENSIONS) * args.doublecheck_pair_sample_count * 2
    if "aux" in stages:
        expected_total += len(AUX_JUDGES) * len(DIMENSIONS) * args.aux_pair_sample_count
    done = 0
    write_progress = _progress_writer(run_dir, expected_total)

    def advance(delta: int, dimension: str) -> None:
        nonlocal done
        done += delta
        write_progress("running", dimension, done)

    write_progress("starting", "", done)

    if "swap" in stages:
        for dimension in DIMENSIONS:
            _run_dimension(
                run_dir=run_dir,
                clean_root=clean_root,
                models=target_models,
                dimension=dimension,
                output_subdir=SWAP_SUBDIR,
                judge_model="deepseek-v4-flash-official",
                json_repair_model="deepseek-v4-flash-official",
                workers=args.swap_workers,
                pair_sample_count=args.swap_pair_sample_count,
                direction_mode="hash_swapped",
                double_judge=False,
                dry_run=args.dry_run,
                progress_callback=advance,
            )

    if "doublecheck" in stages:
        for dimension in DOUBLECHECK_DIMENSIONS:
            _run_dimension(
                run_dir=run_dir,
                clean_root=clean_root,
                models=target_models,
                dimension=dimension,
                output_subdir=DOUBLECHECK_SUBDIR,
                judge_model="deepseek-v4-flash-official",
                json_repair_model="deepseek-v4-flash-official",
                workers=args.doublecheck_workers,
                pair_sample_count=args.doublecheck_pair_sample_count,
                direction_mode="hash",
                double_judge=True,
                dry_run=args.dry_run,
                progress_callback=advance,
            )

    if "aux" in stages:
        for judge in AUX_JUDGES:
            output_subdir = f"pairwise_aux_{judge.replace('/', '-')}"
            for dimension in DIMENSIONS:
                _run_dimension(
                    run_dir=run_dir,
                    clean_root=clean_root,
                    models=target_models,
                    dimension=dimension,
                    output_subdir=output_subdir,
                    judge_model=judge,
                    json_repair_model="deepseek-v4-flash-official",
                    workers=args.aux_workers,
                    pair_sample_count=args.aux_pair_sample_count,
                    direction_mode="hash",
                    double_judge=False,
                    dry_run=args.dry_run,
                    progress_callback=advance,
                )

    if not args.dry_run:
        report_path = _write_report(run_dir, target_models)
        print(f"[diagnostics] report={report_path}", flush=True)
    write_progress("complete", "", expected_total if not args.dry_run else done)


if __name__ == "__main__":
    main()
