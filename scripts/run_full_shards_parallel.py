#!/usr/bin/env python3
"""Run Ekphrasis shard configs concurrently with resumable shard directories."""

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


def _load_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _completed(run_id: str) -> bool:
    state = _load_json(ROOT / "data" / "runs" / run_id / "progress_state.json")
    return state.get("current_stage") == "completed"


def _state(run_id: str) -> dict:
    return _load_json(ROOT / "data" / "runs" / run_id / "progress_state.json")


def _fmt_age(ts: str) -> str:
    if not ts:
        return "-"
    try:
        parsed = time.strptime(ts, "%Y-%m-%d %H:%M:%S")
        age = max(0, int(time.time() - time.mktime(parsed)))
    except Exception:
        return "?"
    if age < 60:
        return f"{age}s"
    if age < 3600:
        return f"{age // 60}m"
    return f"{age // 3600}h{(age % 3600) // 60:02d}m"


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    env.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    env.setdefault("OPENROUTER_MAX_ATTEMPTS", "8")
    env.setdefault("OPENROUTER_HTTP_TIMEOUT", "90")
    Path(env["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    return env


def _print_status(shards: list[dict], running: dict[int, subprocess.Popen], failed: dict[int, int]) -> None:
    rows = []
    total_done = 0
    total_units = 0
    for shard in shards:
        idx = int(shard["index"])
        run_id = str(shard["run_id"])
        state = _state(run_id)
        done = int(state.get("overall_done") or 0)
        total = int(state.get("overall_total") or 0)
        total_done += done
        total_units += total
        pct = 100.0 * done / total if total else 0.0
        if _completed(run_id):
            status = "done"
        elif idx in failed:
            status = f"failed:{failed[idx]}"
        elif idx in running and running[idx].poll() is None:
            status = "running"
        else:
            status = "pending"
        rows.append((idx, status, pct, str(state.get("current_stage") or "not_started"), _fmt_age(str(state.get("last_update_at") or "")), run_id))

    completed = sum(1 for _, status, *_ in rows if status == "done")
    active = sum(1 for _, status, *_ in rows if status == "running")
    aggregate = 100.0 * total_done / total_units if total_units else 0.0
    print(
        f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] shards {completed}/{len(rows)} done, "
        f"{active} running, {len(failed)} failed | aggregate {total_done}/{total_units} ({aggregate:.1f}%)",
        flush=True,
    )
    print(f"{'#':>3}  {'status':<10}  {'pct':>6}  {'stage':<24}  {'age':>6}  run_id", flush=True)
    for idx, status, pct, stage, age, run_id in rows:
        if status == "pending" and idx not in {r for r in running}:
            continue
        print(f"{idx:>3}  {status:<10}  {pct:>5.1f}%  {stage:<24}  {age:>6}  {run_id}", flush=True)


def main() -> None:
    parser = ArgumentParser(description="Run full task shards concurrently")
    parser.add_argument("--manifest", default="config/full400_shards_v1/manifest.yaml")
    parser.add_argument("--config-dir", default="")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=20)
    parser.add_argument("--parallel-shards", type=int, default=4)
    parser.add_argument("--max-global-workers", type=int, default=120)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--log-dir", default="logs/full400_parallel")
    parser.add_argument("--overwrite-incomplete", action="store_true")
    parser.add_argument("--stop-after", default="all")
    parser.add_argument("--max-shard-retries", type=int, default=2)
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    manifest = _load_yaml(manifest_path)
    shards = [s for s in manifest.get("shards", []) if args.start <= int(s["index"]) <= args.end]
    if not shards:
        raise SystemExit("No shards selected.")
    config_dir = args.config_dir or str(Path(args.manifest).parent)
    log_dir = ROOT / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    pending = [s for s in shards if not _completed(str(s["run_id"]))]
    shard_by_idx = {int(s["index"]): s for s in shards}
    retry_counts: dict[int, int] = {}
    running: dict[int, subprocess.Popen] = {}
    logs = {}
    failed: dict[int, int] = {}
    env = _env()

    print(
        f"[parallel] selected={len(shards)} pending={len(pending)} parallel_shards={args.parallel_shards} "
        f"per_shard_workers={args.max_global_workers}",
        flush=True,
    )

    while pending or running:
        while pending and len(running) < max(1, args.parallel_shards):
            shard = pending.pop(0)
            idx = int(shard["index"])
            run_id = str(shard["run_id"])
            config_path = str(shard.get("config") or Path(config_dir) / f"shard_{idx:03d}.yaml")
            cmd = [
                sys.executable,
                "scripts/run_llm_only_pilot.py",
                "--config",
                config_path,
                "--run-id",
                run_id,
                "--max-global-workers",
                str(args.max_global_workers),
                "--stop-after",
                args.stop_after,
            ]
            if args.overwrite_incomplete:
                cmd.append("--overwrite")
            log_path = log_dir / f"{run_id}.log"
            f = log_path.open("ab", buffering=0)
            f.write(f"\n=== shard {idx} start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n".encode())
            print(f"[parallel] start shard={idx} run_id={run_id} log={log_path}", flush=True)
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
            running[idx] = proc
            logs[idx] = f

        for idx, proc in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            logs[idx].write(f"\n=== shard {idx} exit {rc} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n".encode())
            logs[idx].close()
            del running[idx]
            if rc != 0:
                retry_counts[idx] = retry_counts.get(idx, 0) + 1
                if retry_counts[idx] <= max(0, args.max_shard_retries):
                    pending.append(shard_by_idx[idx])
                    print(
                        f"[parallel] shard={idx} failed rc={rc}; retry "
                        f"{retry_counts[idx]}/{args.max_shard_retries} queued without overwrite",
                        flush=True,
                    )
                else:
                    failed[idx] = rc
                    print(f"[parallel] shard={idx} failed rc={rc}; see {log_dir}", flush=True)
            else:
                print(f"[parallel] shard={idx} completed", flush=True)

        _print_status(shards, running, failed)
        if running or pending:
            time.sleep(max(5, args.poll_seconds))

    if failed:
        raise SystemExit(f"{len(failed)} shard(s) failed: {failed}")
    print("[parallel] all selected shards completed", flush=True)


if __name__ == "__main__":
    main()
