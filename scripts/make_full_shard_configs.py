#!/usr/bin/env python3
"""Create balanced full-run shard configs for the Ekphrasis LLM pipeline."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


TASK_TYPES = ("abstraction", "combination", "transformation", "adaption")
SUBJECT_MODELS = [
    "gpt-5.4-openrouter",
    "claude-opus-4.7-openrouter",
    "gemini-3.1-pro-preview-openrouter",
    "grok-4.3-openrouter",
    "deepseek-v4-pro-openrouter",
    "qwen3.6-max-preview-openrouter",
    "glm-5.1-openrouter",
    "kimi-k2.6-openrouter",
    "llama-4-maverick-openrouter",
    "minimax-m2.7-openrouter",
    "deepseek-r1-openrouter",
    "qwen3-8b-openrouter",
    "phi-4-openrouter",
    "llama-3.1-8b-instruct-openrouter",
]


def _task_ids(source_root: Path, task_type: str) -> list[str]:
    paths = sorted((source_root / task_type).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No tasks found for {task_type}: {source_root / task_type}")
    return [path.stem for path in paths]


def _take(pool: list[str], count: int) -> list[str]:
    if len(pool) < count:
        raise ValueError(f"Need {count} tasks, only {len(pool)} left")
    out = pool[:count]
    del pool[:count]
    return out


def main() -> None:
    parser = ArgumentParser(description="Create balanced full-run shard configs")
    parser.add_argument("--source-root", default="data/runs/20260503_0320_full/tasks_with_checklists_en")
    parser.add_argument("--out-dir", default="config/full400_shards_v1")
    parser.add_argument("--prefix", default="full400_activebt_v1")
    parser.add_argument("--shards", type=int, default=20)
    parser.add_argument("--tasks-per-shard", type=int, default=20)
    parser.add_argument("--primary-double-judge", default="auto")
    parser.add_argument("--doublecheck-pair-sample-count", type=int, default=0)
    parser.add_argument("--l2mo-prewarm-pairs-per-task", type=int, default=35)
    parser.add_argument("--generation-workers", type=int, default=100)
    parser.add_argument("--tig-workers", type=int, default=100)
    parser.add_argument("--l2mo-prewarm-workers", type=int, default=100)
    parser.add_argument("--primary-workers", type=int, default=90)
    parser.add_argument("--swap-workers", type=int, default=90)
    parser.add_argument("--doublecheck-workers", type=int, default=60)
    parser.add_argument("--auxiliary-workers-per-judge", type=int, default=40)
    args = parser.parse_args()

    if args.shards != 20 or args.tasks_per_shard != 20:
        raise ValueError("This generator currently assumes 20 shards x 20 tasks.")

    source_root = ROOT / args.source_root
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pools = {task_type: _task_ids(source_root, task_type) for task_type in TASK_TYPES}
    shards: list[list[str]] = []
    for idx in range(args.shards):
        combo_count = 5 if idx < 10 else 4
        transform_count = 4 if idx < 10 else 5
        task_ids = []
        task_ids.extend(_take(pools["abstraction"], 6))
        task_ids.extend(_take(pools["combination"], combo_count))
        task_ids.extend(_take(pools["transformation"], transform_count))
        task_ids.extend(_take(pools["adaption"], 5))
        if len(task_ids) != args.tasks_per_shard:
            raise AssertionError((idx, len(task_ids), task_ids))
        shards.append(task_ids)

    leftover = {key: len(value) for key, value in pools.items()}
    if any(leftover.values()):
        raise AssertionError(f"Unassigned tasks remain: {leftover}")

    manifest = {
        "prefix": args.prefix,
        "source_tasks_root": args.source_root,
        "shard_count": len(shards),
        "tasks_per_shard": args.tasks_per_shard,
        "subject_models": SUBJECT_MODELS,
        "notes": [
            "Each shard is a complete task-level run.",
            "Shard boundaries do not change scoring because TIG and BT are task-local.",
        ],
        "shards": [],
    }

    for idx, task_ids in enumerate(shards, start=1):
        run_id = f"{args.prefix}_shard_{idx:03d}"
        cfg = {
            "run_id": run_id,
            "source_tasks_root": args.source_root,
            "task_types": list(TASK_TYPES),
            "task_ids": task_ids,
            "subject_models": SUBJECT_MODELS,
            "samples_per_model": 3,
            "primary_judge": "deepseek-v4-flash-official",
            "double_judge": args.primary_double_judge,
            "primary_direction_mode": "hash",
            "swap_direction_mode": "hash_swapped",
            "auxiliary_judges": [
                "gpt-5.4-mini-openrouter",
                "claude-sonnet-4.6-openrouter",
            ],
            "auxiliary_pair_mode": "all_pairs_global",
            "auxiliary_pair_sample_rate": 1.0,
            "auxiliary_pair_sample_count": 30,
            "auxiliary_budget_per_question": 0,
            "auxiliary_double_judge": "false",
            "auxiliary_task_ids": task_ids[:10],
            "json_repair_model": "deepseek-v4-flash-official",
            "swap_rate": 0.10,
            "swap_pair_mode": "all_pairs_global",
            "swap_budget_per_question": 0,
            "swap_double_judge": "false",
            "pair_mode": "active",
            "budget_per_question": 50,
            "active_batch_size": 2,
            "lazy_l2mo": True,
            "english_only": True,
            "l2mo_pair_prewarm": True,
            "l2mo_prewarm_pairs_per_task": args.l2mo_prewarm_pairs_per_task,
            "doublecheck_dimensions": ["expressiveness", "novelty"] if args.doublecheck_pair_sample_count > 0 else [],
            "doublecheck_pair_mode": "all_pairs_global",
            "doublecheck_pair_sample_count": args.doublecheck_pair_sample_count,
            "doublecheck_double_judge": "true",
            "workers": {
                "task_preparation": 20,
                "generation": args.generation_workers,
                "extraction": 20,
                "tig": args.tig_workers,
                "l2mo_pair_prewarm": args.l2mo_prewarm_workers,
                "pairwise_primary": args.primary_workers,
                "swap": args.swap_workers,
                "doublecheck": args.doublecheck_workers,
                "auxiliary_per_judge": args.auxiliary_workers_per_judge,
                "report": 12,
            },
        }
        path = out_dir / f"shard_{idx:03d}.yaml"
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False, width=1000)
        manifest["shards"].append({"index": idx, "run_id": run_id, "config": str(path.relative_to(ROOT)), "task_ids": task_ids})

    with (out_dir / "manifest.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=False, width=1000)

    print(f"Wrote {len(shards)} shard configs to {out_dir}")


if __name__ == "__main__":
    main()
