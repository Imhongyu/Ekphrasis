#!/usr/bin/env python3
"""Run full Ekphrasis shard configs sequentially with resumable run directories."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _is_completed(run_id: str) -> bool:
    state_path = ROOT / "data" / "runs" / run_id / "progress_state.json"
    if not state_path.exists():
        return False
    try:
        with state_path.open("r", encoding="utf-8") as f:
            state = json.load(f)
        return state.get("current_stage") == "completed"
    except Exception:
        return False


def main() -> None:
    parser = ArgumentParser(description="Run full task shards sequentially")
    parser.add_argument("--config-dir", default="config/full400_shards_v1")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=20)
    parser.add_argument("--max-global-workers", type=int, default=100)
    parser.add_argument("--overwrite-incomplete", action="store_true")
    parser.add_argument("--stop-after", default="all")
    args = parser.parse_args()

    config_dir = ROOT / args.config_dir
    env = os.environ.copy()
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    env.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    Path(env["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    for idx in range(args.start, args.end + 1):
        config_path = config_dir / f"shard_{idx:03d}.yaml"
        cfg = _load_yaml(config_path)
        run_id = str(cfg["run_id"])
        if _is_completed(run_id):
            print(f"[shards] skip completed {run_id}", flush=True)
            continue
        cmd = [
            sys.executable,
            "scripts/run_llm_only_pilot.py",
            "--config",
            str(config_path.relative_to(ROOT)),
            "--run-id",
            run_id,
            "--max-global-workers",
            str(args.max_global_workers),
            "--stop-after",
            args.stop_after,
        ]
        if args.overwrite_incomplete:
            cmd.append("--overwrite")
        print(f"[shards] starting {run_id} at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        print("[shards] $ " + " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        print(f"[shards] finished {run_id} at {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
