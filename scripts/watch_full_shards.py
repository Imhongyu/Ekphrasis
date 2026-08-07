#!/usr/bin/env python3
"""Watch and resume full-run shard experiments.

This is intentionally conservative: it never overwrites completed work, and it
only restarts the shard sequence when no runner process is alive.
"""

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


def _append(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")


def _runner_alive(marker: str) -> bool:
    try:
        out = subprocess.check_output(["ps", "-axo", "pid,ppid,command"], text=True)
    except Exception:
        return False
    return any("run_full_shard_sequence.py" in line and marker in line for line in out.splitlines())


def _completed(run_id: str) -> bool:
    state = _load_json(ROOT / "data" / "runs" / run_id / "progress_state.json")
    return state.get("current_stage") == "completed"


def _first_incomplete(shards: list[dict]) -> int | None:
    for shard in shards:
        if not _completed(str(shard["run_id"])):
            return int(shard["index"])
    return None


def _active_state(shards: list[dict]) -> tuple[int | None, dict]:
    for shard in shards:
        state = _load_json(ROOT / "data" / "runs" / str(shard["run_id"]) / "progress_state.json")
        stage = str(state.get("current_stage") or "")
        if stage and stage != "completed":
            return int(shard["index"]), state
    return None, {}


def _start_runner(
    *,
    config_dir: str,
    start: int,
    end: int,
    max_global_workers: int,
    log_path: Path,
    event_log: Path,
) -> int:
    env = os.environ.copy()
    env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    env.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    env.setdefault("OPENROUTER_MAX_ATTEMPTS", "8")
    env.setdefault("OPENROUTER_HTTP_TIMEOUT", "90")
    Path(env["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = log_path.open("ab", buffering=0)
    f.write(f"\n=== watchdog resume {time.strftime('%Y-%m-%d %H:%M:%S')} start={start} end={end} ===\n".encode())
    cmd = [
        sys.executable,
        "scripts/run_full_shard_sequence.py",
        "--config-dir",
        config_dir,
        "--start",
        str(start),
        "--end",
        str(end),
        "--max-global-workers",
        str(max_global_workers),
    ]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    _append(event_log, f"started runner pid={proc.pid} start={start} end={end}")
    return proc.pid


def main() -> None:
    parser = ArgumentParser(description="Watch full-run shards and restart the runner if needed")
    parser.add_argument("--manifest", default="config/full400_shards_v1/manifest.yaml")
    parser.add_argument("--config-dir", default="config/full400_shards_v1")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=3)
    parser.add_argument("--max-global-workers", type=int, default=100)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--stale-minutes", type=int, default=25)
    parser.add_argument("--log", default="logs/full400_shards_v1_001_003_resume.log")
    parser.add_argument("--event-log", default="logs/full400_shards_v1_watchdog.log")
    args = parser.parse_args()

    manifest = _load_yaml(ROOT / args.manifest)
    shards = [s for s in manifest.get("shards", []) if args.start <= int(s["index"]) <= args.end]
    event_log = ROOT / args.event_log
    run_log = ROOT / args.log
    marker = f"--start {args.start} --end {args.end}"
    _append(event_log, f"watchdog online start={args.start} end={args.end} poll={args.poll_seconds}s")

    while True:
        first = _first_incomplete(shards)
        if first is None:
            _append(event_log, "all watched shards completed; watchdog exiting")
            return

        active_idx, state = _active_state(shards)
        age = float(state.get("seconds_since_last_progress") or 0.0)
        stage = str(state.get("current_stage") or "not_started")
        pct = float(state.get("overall_percent") or 0.0)
        if age > args.stale_minutes * 60:
            _append(event_log, f"warning stale shard={active_idx} stage={stage} pct={pct:.1f} age={age:.0f}s")

        if not _runner_alive(marker):
            _append(event_log, f"runner not alive; resuming from shard={first}")
            _start_runner(
                config_dir=args.config_dir,
                start=first,
                end=args.end,
                max_global_workers=args.max_global_workers,
                log_path=run_log,
                event_log=event_log,
            )
        else:
            _append(event_log, f"ok active_shard={active_idx} stage={stage} pct={pct:.1f} age={age:.0f}s")

        time.sleep(max(10, args.poll_seconds))


if __name__ == "__main__":
    main()
