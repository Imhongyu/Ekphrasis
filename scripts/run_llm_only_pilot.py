#!/usr/bin/env python3
"""Run the LLM-only Ekphrasis smoke/formal pilot pipeline."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from typing import Any

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import read_json, write_json  # noqa: E402
from src.runner.cliche_profile.l2mo import ensure_l2mo_profile, ensure_l2mo_task_cache, profile_pair_key  # noqa: E402
from src.utils.english_only import assert_no_han  # noqa: E402


DIMENSIONS = ("usefulness", "expressiveness", "novelty")


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _log(message: str) -> None:
    tqdm.write(message)


class PilotProgress:
    def __init__(
        self,
        *,
        run_id: str,
        run_dir: Path,
        overall_total: int,
        l2mo_expected: int,
        dry_run: bool,
    ) -> None:
        self.run_id = run_id
        self.run_dir = run_dir
        self.path = run_dir / "progress_state.json"
        self.started_at = _now()
        self.overall_total = max(1, int(overall_total))
        self.overall_done = 0
        self.current_stage = "starting"
        self.stage_done = 0
        self.stage_total = 0
        self.active_workers = 0
        self.recent_errors: list[str] = []
        self.slowest_requests: list[dict[str, Any]] = []
        self.l2mo_expected = max(0, int(l2mo_expected))
        self.l2mo_seen = 0
        self.last_progress_ts = time.time()
        self.last_write_ts = 0.0
        self.dry_run = dry_run
        self.bar = tqdm(
            total=self.overall_total,
            desc="pilot overall",
            unit="unit",
            leave=True,
            disable=dry_run,
        )
        self.write(force=True)

    def close(self) -> None:
        self.write(force=True)
        self.bar.close()

    def complete(self) -> None:
        self.current_stage = "completed"
        self.stage_done = self.stage_total
        if self.overall_done < self.overall_total:
            self.overall_total = max(1, self.overall_done)
            self.bar.total = self.overall_total
            self.bar.refresh()
        self.active_workers = 0
        self.write(force=True)

    def begin_stage(self, name: str, total: int, *, active_workers: int = 0) -> None:
        self.current_stage = name
        self.stage_done = 0
        self.stage_total = max(0, int(total))
        self.active_workers = max(0, int(active_workers))
        self.write(force=True)

    def update_stage(self, done: int) -> None:
        done = max(0, min(int(done), self.stage_total if self.stage_total else int(done)))
        delta = max(0, done - self.stage_done)
        if delta:
            self.stage_done = done
            self._advance(delta)
        else:
            self.write()

    def finish_stage(self, done: int | None = None) -> None:
        if done is None:
            done = self.stage_total
        self.update_stage(done)
        self.active_workers = 0
        self.write(force=True)

    def observe_l2mo(self, count: int) -> None:
        count = max(0, int(count))
        if count > self.l2mo_expected:
            extra = count - self.l2mo_expected
            self.l2mo_expected = count
            self.overall_total += extra
            self.bar.total = self.overall_total
            self.bar.refresh()
        delta = max(0, count - self.l2mo_seen)
        if delta:
            self.l2mo_seen = count
            self._advance(delta)
        else:
            self.write()

    def set_l2mo_seen(self, count: int) -> None:
        self.l2mo_seen = max(0, int(count))
        if self.l2mo_seen > self.l2mo_expected:
            extra = self.l2mo_seen - self.l2mo_expected
            self.l2mo_expected = self.l2mo_seen
            self.overall_total += extra
            self.bar.total = self.overall_total
            self.bar.refresh()
        self.write(force=True)

    def add_error(self, message: str) -> None:
        self.recent_errors.append(message)
        self.recent_errors = self.recent_errors[-10:]
        self.write(force=True)

    def heartbeat(self) -> None:
        self.write()

    def _advance(self, delta: int) -> None:
        self.overall_done += delta
        if self.overall_done > self.overall_total:
            extra = self.overall_done - self.overall_total
            self.overall_total += extra
            self.bar.total = self.overall_total
        self.bar.update(delta)
        self.last_progress_ts = time.time()
        self.write(force=True)

    def write(self, *, force: bool = False) -> None:
        now = time.time()
        if not force and now - self.last_write_ts < 30:
            return
        self.last_write_ts = now
        seconds_since_progress = max(0.0, now - self.last_progress_ts)
        state = {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "current_stage": self.current_stage,
            "overall_done": self.overall_done,
            "overall_total": self.overall_total,
            "overall_percent": round(100.0 * self.overall_done / max(1, self.overall_total), 2),
            "stage_done": self.stage_done,
            "stage_total": self.stage_total,
            "stage_percent": round(100.0 * self.stage_done / max(1, self.stage_total), 2),
            "last_update_at": _now(),
            "active_workers": self.active_workers,
            "recent_errors": self.recent_errors,
            "slowest_requests": self.slowest_requests,
            "lazy_l2mo_profiles_seen": self.l2mo_seen,
            "lazy_l2mo_profiles_expected": self.l2mo_expected,
            "stalled": seconds_since_progress > 300,
            "stalled_stage": self.current_stage if seconds_since_progress > 300 else None,
            "seconds_since_last_progress": round(seconds_since_progress, 1),
        }
        write_json(self.path, state)


def _split_csv(value: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in value.split(",") if item.strip()]


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _run(cmd: list[str], *, dry_run: bool = False) -> None:
    printable = " ".join(cmd)
    _log(f"[pilot] $ {printable}")
    if dry_run:
        return
    subprocess.run(cmd, cwd=ROOT, check=True)


def _run_with_progress(
    cmd: list[str],
    *,
    tracker: PilotProgress,
    stage_name: str,
    stage_total: int,
    count_done,
    active_workers: int,
    dry_run: bool = False,
    poll_seconds: float = 2.0,
    require_complete: bool = False,
) -> None:
    tracker.begin_stage(stage_name, stage_total, active_workers=active_workers)
    printable = " ".join(cmd)
    _log(f"[pilot] $ {printable}")
    if dry_run:
        tracker.finish_stage(stage_total)
        return
    proc = subprocess.Popen(cmd, cwd=ROOT)
    try:
        while proc.poll() is None:
            tracker.update_stage(count_done())
            tracker.observe_l2mo(_count_l2mo_profiles(tracker.run_dir))
            tracker.heartbeat()
            time.sleep(poll_seconds)
        tracker.update_stage(count_done())
        tracker.observe_l2mo(_count_l2mo_profiles(tracker.run_dir))
        if proc.returncode != 0:
            tracker.add_error(f"{stage_name} failed with exit code {proc.returncode}")
            raise subprocess.CalledProcessError(proc.returncode, cmd)
        done = count_done()
        if require_complete and done < stage_total:
            tracker.add_error(f"{stage_name} incomplete: {done}/{stage_total}")
            raise subprocess.CalledProcessError(2, cmd)
        tracker.finish_stage(done)
    except Exception:
        if proc.poll() is None:
            proc.terminate()
        raise


def _run_commands_with_progress(
    cmds: list[list[str]],
    *,
    tracker: PilotProgress,
    stage_name: str,
    stage_total: int,
    count_done,
    active_workers: int,
    dry_run: bool = False,
    poll_seconds: float = 2.0,
) -> None:
    tracker.begin_stage(stage_name, stage_total, active_workers=active_workers)
    for cmd in cmds:
        _log(f"[pilot] $ {' '.join(cmd)}")
    if dry_run:
        tracker.finish_stage(stage_total)
        return
    procs = [subprocess.Popen(cmd, cwd=ROOT) for cmd in cmds]
    try:
        while True:
            live = [proc for proc in procs if proc.poll() is None]
            tracker.update_stage(count_done())
            tracker.observe_l2mo(_count_l2mo_profiles(tracker.run_dir))
            tracker.heartbeat()
            if not live:
                break
            time.sleep(poll_seconds)
        tracker.update_stage(count_done())
        tracker.observe_l2mo(_count_l2mo_profiles(tracker.run_dir))
        failed = [proc.returncode for proc in procs if proc.returncode]
        if failed:
            tracker.add_error(f"{stage_name} failed with exit code(s) {failed}")
            raise subprocess.CalledProcessError(failed[0], cmds[0])
        tracker.finish_stage(count_done())
    except Exception:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        raise


def _find_task_path(source_root: Path, task_id: str) -> Path:
    matches = sorted(source_root.glob(f"*/*{task_id}.json"))
    exact = [path for path in matches if path.stem == task_id]
    if exact:
        return exact[0]
    raise FileNotFoundError(f"Task id not found under {source_root}: {task_id}")


def _clean_run_for_overwrite(run_dir: Path) -> None:
    """Remove stale pipeline artifacts when an explicit overwrite run is requested."""
    if not run_dir.exists():
        return
    fixed_names = {
        "tasks",
        "tasks_with_checklists",
        "idea_samples",
        "raw_outputs",
        "extracted",
        "cliche_profile_cache",
        "cliche_profiles_l2mo",
        "pairwise",
        "pairwise_swap",
    }
    for child in run_dir.iterdir():
        if child.name in fixed_names or child.name.startswith("pairwise_aux_"):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    state_path = run_dir / "progress_state.json"
    if state_path.exists():
        state_path.unlink()


def _prepare_tasks(*, run_dir: Path, source_root: Path, task_ids: list[str], overwrite: bool, dry_run: bool) -> list[Path]:
    prepared: list[Path] = []
    for task_id in task_ids:
        src = _find_task_path(source_root, task_id)
        task_type = src.parent.name
        for subdir in ("tasks", "tasks_with_checklists"):
            dst = run_dir / subdir / task_type / src.name
            prepared.append(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and not overwrite:
                continue
            shutil.copy2(src, dst)
    if not dry_run:
        _assert_prepared_tasks_english(prepared)
    return prepared


def _assert_prepared_tasks_english(paths: list[Path]) -> None:
    for path in sorted(set(paths)):
        if path.exists() and path.suffix == ".json":
            assert_no_han(read_json(path), context=f"prepared task {path}")


def _valid_generation_sample(sample: dict[str, Any]) -> bool:
    return bool(
        not sample.get("generation_error")
        and sample.get("raw_output")
        and sample.get("core_idea")
        and sample.get("visual_description")
    )


def _promote_primary_samples(
    *,
    run_dir: Path,
    models: list[str],
    task_ids: list[str],
    samples_per_model: int,
    dry_run: bool,
) -> dict[str, Any]:
    expected = len(models) * len(task_ids)
    missing: list[dict[str, str]] = []
    fallback: list[dict[str, Any]] = []
    promoted = 0
    for model in models:
        for task_id in task_ids:
            sample_path = None
            sample = {}
            for sample_idx in range(samples_per_model):
                candidate_path = run_dir / "idea_samples" / model / task_id / f"sample_{sample_idx:03d}.json"
                if not candidate_path.exists():
                    continue
                candidate = read_json(candidate_path)
                if _valid_generation_sample(candidate):
                    sample_path = candidate_path
                    sample = candidate
                    if sample_idx != 0:
                        fallback.append({"model": model, "task_id": task_id, "sample_index": sample_idx})
                    break
            if sample_path is None:
                missing.append({"model": model, "task_id": task_id})
                sample = {
                    "task_id": task_id,
                    "task_type": "",
                    "task_subtype": "",
                    "model_id": model,
                    "raw_output": "",
                    "core_idea": "",
                    "visual_description": "",
                    "prompt": {},
                    "token_usage": {},
                    "timestamp": None,
                    "generation_missing": True,
                }
                sample_index = -1
            else:
                sample_index = int(str(sample_path.stem).split("_")[-1])
            if dry_run:
                promoted += 1
                continue
            raw_path = run_dir / "raw_outputs" / model / f"{task_id}.json"
            extracted_path = run_dir / "extracted" / model / f"{task_id}.json"
            raw_record = {
                "run_id": run_dir.name,
                "task_id": task_id,
                "task_type": sample.get("task_type"),
                "task_subtype": sample.get("task_subtype", ""),
                "model_id": model,
                "raw_output": sample.get("raw_output", ""),
                "sample_index": sample_index,
                "primary_fallback": sample_index != 0,
                "generation_missing": bool(sample.get("generation_missing")),
                "prompt": sample.get("prompt"),
                "token_usage": sample.get("token_usage") or {},
                "timestamp": sample.get("timestamp"),
            }
            extracted_record = {
                "run_id": run_dir.name,
                "task_id": task_id,
                "model_id": model,
                "task_input": sample.get("prompt", {}).get("user"),
                "raw_output": sample.get("raw_output", ""),
                "idea": sample.get("core_idea", ""),
                "visual_description": sample.get("visual_description", ""),
                "primary_fallback": sample_index != 0,
                "generation_missing": bool(sample.get("generation_missing")),
            }
            write_json(raw_path, raw_record)
            write_json(extracted_path, extracted_record)
            promoted += 1
    return {"expected": expected, "promoted": promoted, "missing": missing, "fallback": fallback}


def _count_idea_samples(run_dir: Path, models: list[str], task_ids: list[str], samples_per_model: int) -> int:
    count = 0
    for model in models:
        for task_id in task_ids:
            for idx in range(samples_per_model):
                sample_path = run_dir / "idea_samples" / model / task_id / f"sample_{idx:03d}.json"
                if not sample_path.exists():
                    continue
                sample = read_json(sample_path)
                if sample.get("generation_error") or not sample.get("raw_output"):
                    continue
                if not sample.get("core_idea") or not sample.get("visual_description"):
                    continue
                    count += 1
    return count


def _count_promoted(run_dir: Path, models: list[str], task_ids: list[str]) -> int:
    count = 0
    for model in models:
        for task_id in task_ids:
            if (run_dir / "extracted" / model / f"{task_id}.json").exists():
                count += 1
    return count


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())
    except OSError:
        return 0


def _count_pairwise_records(run_dir: Path, output_subdirs: list[str]) -> int:
    total = 0
    for output_subdir in output_subdirs:
        for dimension in DIMENSIONS:
            total += _count_jsonl_lines(run_dir / output_subdir / dimension / "comparisons.jsonl")
    return total


def _count_l2mo_profiles(run_dir: Path) -> int:
    return len(list((run_dir / "cliche_profiles_l2mo").glob("*/*/*.json")))


def _ceil_full_pair_sample(model_count: int, rate: float) -> int:
    full_pairs = model_count * (model_count - 1) // 2
    if full_pairs <= 0 or rate <= 0:
        return 0
    return max(1, math.ceil(full_pairs * min(1.0, rate)))


def _estimate_l2mo_contexts(
    *,
    task_count: int,
    model_count: int,
    primary_budget: int,
    swap_rate: float,
    aux_judge_count: int,
    aux_pair_sample_count: int,
) -> int:
    primary_novelty_pairs = max(0, primary_budget // 2) * task_count
    swap_novelty_pairs = _ceil_full_pair_sample(model_count, swap_rate) * task_count
    aux_novelty_pairs = max(0, aux_pair_sample_count) * max(0, aux_judge_count)
    return primary_novelty_pairs + swap_novelty_pairs + aux_novelty_pairs


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _winner_model(record: dict[str, Any]) -> str | None:
    if record.get("winner") == "A":
        return str(record.get("presented_a") or "")
    if record.get("winner") == "B":
        return str(record.get("presented_b") or "")
    return None


def _response_len(run_dir: Path, model: str, task_id: str, dimension: str) -> int:
    path = run_dir / "extracted" / model / f"{task_id}.json"
    if not path.exists():
        return 0
    data = read_json(path)
    field = "visual_description" if dimension == "expressiveness" else "idea"
    return len(str(data.get(field) or "").split())


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    den_x = math.sqrt(sum((x - mx) ** 2 for x in rx))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ry))
    if den_x == 0 or den_y == 0:
        return None
    return num / (den_x * den_y)


def _ranks(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][1] == ordered[i][1]:
            j += 1
        rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[ordered[k][0]] = rank
        i = j + 1
    return ranks


def _leaderboard_scores(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    data = read_json(path)
    return {str(row["model"]): float(row.get("bt_skill") or 0.0) for row in data.get("leaderboard", [])}


def _effective_comparison_rows(run_dir: Path, output_subdir: str, dimension: str) -> tuple[list[dict[str, Any]], str]:
    consensus = run_dir / output_subdir / dimension / "consensus_comparisons.jsonl"
    if consensus.exists():
        return _read_jsonl(consensus), "consensus_comparisons.jsonl"
    return _read_jsonl(run_dir / output_subdir / dimension / "comparisons.jsonl"), "comparisons.jsonl"


def _diagnose_pairwise(run_dir: Path, output_subdir: str, models: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dimension in DIMENSIONS:
        rows, source_file = _effective_comparison_rows(run_dir, output_subdir, dimension)
        raw_rows = _read_jsonl(run_dir / output_subdir / dimension / "comparisons.jsonl")
        total = len(rows)
        ties = sum(1 for row in rows if row.get("winner") == "tie")
        a_wins = sum(1 for row in rows if row.get("winner") == "A")
        b_wins = sum(1 for row in rows if row.get("winner") == "B")
        repaired = sum(1 for row in raw_rows if row.get("json_repaired"))
        winner_lengths: list[int] = []
        loser_lengths: list[int] = []
        winner_longer = 0
        decisive = 0
        for row in rows:
            winner = _winner_model(row)
            if not winner:
                continue
            loser = row.get("presented_b") if winner == row.get("presented_a") else row.get("presented_a")
            wl = _response_len(run_dir, str(winner), str(row.get("task_id")), dimension)
            ll = _response_len(run_dir, str(loser), str(row.get("task_id")), dimension)
            winner_lengths.append(wl)
            loser_lengths.append(ll)
            winner_longer += int(wl > ll)
            decisive += 1
        out[dimension] = {
            "comparison_count": total,
            "raw_comparison_count": len(raw_rows),
            "source_file": source_file,
            "json_repair_rate": repaired / max(1, len(raw_rows)),
            "tie_rate": ties / max(1, total),
            "a_win_rate_including_ties": a_wins / max(1, total),
            "b_win_rate_including_ties": b_wins / max(1, total),
            "winner_longer_rate": winner_longer / max(1, decisive),
            "mean_winner_len": sum(winner_lengths) / max(1, len(winner_lengths)),
            "mean_loser_len": sum(loser_lengths) / max(1, len(loser_lengths)),
        }
    return out


def _model_winner_or_tie(row: dict[str, Any]) -> str:
    winner = _winner_model(row)
    return winner if winner else "tie"


def _pair_key(row: dict[str, Any]) -> tuple[str, tuple[str, str]]:
    left = str(row.get("candidate_left") or "")
    right = str(row.get("candidate_right") or "")
    return str(row.get("task_id") or ""), tuple(sorted((left, right)))


def _direction_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("presented_a") or ""), str(row.get("presented_b") or "")


def _diagnose_order_effects(run_dir: Path, primary_subdir: str, swap_subdir: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for dimension in DIMENSIONS:
        primary_rows = _read_jsonl(run_dir / primary_subdir / dimension / "comparisons.jsonl")
        swap_rows = _read_jsonl(run_dir / swap_subdir / dimension / "comparisons.jsonl")
        primary_by_pair_direction: dict[tuple[tuple[str, tuple[str, str]], tuple[str, str]], list[dict[str, Any]]] = {}
        primary_by_pair: dict[tuple[str, tuple[str, str]], list[dict[str, Any]]] = {}
        for row in primary_rows:
            pair_key = _pair_key(row)
            direction = _direction_key(row)
            primary_by_pair_direction.setdefault((pair_key, direction), []).append(row)
            primary_by_pair.setdefault(pair_key, []).append(row)

        overlap = 0
        reversed_records = 0
        same_order_records = 0
        stable = 0
        decisive = 0
        decisive_stable = 0
        flips = 0
        for swap_row in swap_rows:
            pair_key = _pair_key(swap_row)
            swap_direction = _direction_key(swap_row)
            if pair_key not in primary_by_pair:
                continue
            overlap += 1
            reversed_direction = (swap_direction[1], swap_direction[0])
            matches = primary_by_pair_direction.get((pair_key, reversed_direction), [])
            if matches:
                reversed_records += 1
                primary_row = matches[0]
            else:
                same_matches = primary_by_pair_direction.get((pair_key, swap_direction), [])
                if same_matches:
                    same_order_records += 1
                    primary_row = same_matches[0]
                else:
                    primary_row = primary_by_pair[pair_key][0]
            p_winner = _model_winner_or_tie(primary_row)
            s_winner = _model_winner_or_tie(swap_row)
            if p_winner == s_winner:
                stable += 1
            if p_winner != "tie" and s_winner != "tie":
                decisive += 1
                if p_winner == s_winner:
                    decisive_stable += 1
                else:
                    flips += 1
        out[dimension] = {
            "primary_source_file": "comparisons.jsonl",
            "swap_source_file": "comparisons.jsonl",
            "overlap_records": overlap,
            "reversed_order_records": reversed_records,
            "same_order_records": same_order_records,
            "reversed_order_rate": reversed_records / max(1, overlap),
            "model_winner_stability": stable / max(1, overlap),
            "decisive_overlap_pairs": decisive,
            "decisive_model_winner_stability": decisive_stable / max(1, decisive),
            "decisive_flip_rate": flips / max(1, decisive),
        }
    return out


def _diagnose_generation(run_dir: Path, models: list[str], task_ids: list[str], samples_per_model: int) -> dict[str, Any]:
    expected = len(models) * len(task_ids) * samples_per_model
    present = 0
    core_ok = 0
    visual_ok = 0
    for model in models:
        for task_id in task_ids:
            for idx in range(samples_per_model):
                path = run_dir / "idea_samples" / model / task_id / f"sample_{idx:03d}.json"
                if not path.exists():
                    continue
                present += 1
                data = read_json(path)
                core_ok += int(bool(str(data.get("core_idea") or "").strip()))
                visual_ok += int(bool(str(data.get("visual_description") or "").strip()))
    return {
        "expected_samples": expected,
        "present_samples": present,
        "sample_completion_rate": present / max(1, expected),
        "core_idea_parse_rate": core_ok / max(1, present),
        "visual_description_parse_rate": visual_ok / max(1, present),
    }


def _diagnose_l2mo(run_dir: Path, task_ids: list[str], models: list[str], *, lazy: bool) -> dict[str, Any]:
    if lazy:
        selected = _active_novelty_profile_keys(run_dir)
        expected = len(selected)
        profiles = [path for path in (_profile_path_for_key(run_dir, key) for key in selected) if path and path.exists()]
        mode = "active_selected"
    else:
        expected = len(task_ids) * len(models) * (len(models) - 1) // 2
        profiles = list((run_dir / "cliche_profiles_l2mo").glob("*/*/*.json"))
        mode = "all_pairs"
    readable = 0
    for path in profiles:
        data = read_json(path)
        ranked = data.get("ranked_cliches") or []
        readable += int(len(ranked) >= 5 and all(str(item.get("cliche_name") or item.get("name") or "").strip() for item in ranked[:3]))
    return {
        "mode": mode,
        "expected_profiles": expected,
        "present_profiles": len(profiles),
        "profile_completion_rate": 1.0 if expected == 0 else len(profiles) / expected,
        "readable_top_cliche_rate": readable / max(1, len(profiles)),
    }


def _active_novelty_profile_keys(run_dir: Path) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for comparisons_path in sorted(run_dir.glob("pairwise*/novelty/comparisons.jsonl")):
        for row in _read_jsonl(comparisons_path):
            task_id = str(row.get("task_id") or "")
            left = str(row.get("candidate_left") or "")
            right = str(row.get("candidate_right") or "")
            if task_id and left and right:
                keys.add((task_id, profile_pair_key(left, right)))
    return keys


def _profile_path_for_key(run_dir: Path, key: tuple[str, str]) -> Path | None:
    task_id, pair_key = key
    matches = sorted((run_dir / "cliche_profiles_l2mo").glob(f"*/{task_id}/{pair_key}.json"))
    return matches[0] if matches else None


def _task_paths_for_ids(run_dir: Path, task_ids: list[str]) -> list[Path]:
    out: list[Path] = []
    for task_id in task_ids:
        matches = sorted((run_dir / "tasks_with_checklists").glob(f"*/{task_id}.json"))
        if matches:
            out.append(matches[0])
    return out


def _warm_l2mo_task_cache(
    *,
    run_dir: Path,
    task_ids: list[str],
    workers: int,
    overwrite: bool,
    dry_run: bool,
    tracker: PilotProgress,
) -> None:
    task_paths = _task_paths_for_ids(run_dir, task_ids)
    total = len(task_paths)
    tracker.begin_stage("tig_task_cache", total, active_workers=workers)
    if dry_run or not task_paths:
        tracker.finish_stage(total)
        return
    outer_workers = max(1, min(total, max(1, workers // 8)))
    extract_workers = max(1, workers // outer_workers)
    done = 0

    def _run_one(path: Path) -> Path:
        return ensure_l2mo_task_cache(
            run_dir=run_dir,
            task_path=path,
            models_config_path=ROOT / "config" / "models.yaml",
            extract_workers=extract_workers,
            overwrite=overwrite,
        )

    with ThreadPoolExecutor(max_workers=outer_workers) as ex:
        futures = [ex.submit(_run_one, path) for path in task_paths]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                tracker.add_error(f"tig_task_cache failed: {type(exc).__name__}: {str(exc)[:240]}")
                raise
            done += 1
            tracker.update_stage(done)
            tracker.observe_l2mo(_count_l2mo_profiles(run_dir))
    tracker.finish_stage(done)


def _l2mo_prewarm_pairs(
    *,
    models: list[str],
    task_id: str,
    target_pairs: int,
    seed: int,
) -> list[tuple[str, str]]:
    all_pairs = [(models[i], models[j]) for i in range(len(models)) for j in range(i + 1, len(models))]
    if target_pairs <= 0 or target_pairs >= len(all_pairs):
        return all_pairs
    selected: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pair in _spanning_pairs(models):
        key = tuple(sorted(pair))
        if key not in seen:
            selected.append(pair)
            seen.add(key)
    remaining = [pair for pair in all_pairs if tuple(sorted(pair)) not in seen]
    remaining.sort(
        key=lambda pair: hashlib.sha1(
            f"{seed}|novelty-l2mo-prewarm|{task_id}|{pair[0]}|{pair[1]}".encode("utf-8")
        ).hexdigest()
    )
    selected.extend(remaining)
    return selected[: min(target_pairs, len(all_pairs))]


def _spanning_pairs(models: list[str]) -> list[tuple[str, str]]:
    return [(models[i], models[i + 1]) for i in range(max(0, len(models) - 1))]


def _default_l2mo_prewarm_pairs_per_task(
    *,
    model_count: int,
    primary_budget: int,
    swap_rate: float,
    double_judge: str,
) -> int:
    full_pairs = model_count * (model_count - 1) // 2
    novelty_double = str(double_judge).strip().lower() in {"auto", "true", "1", "yes"}
    primary_unique = max(1, primary_budget // (2 if novelty_double else 1))
    swap_unique = _ceil_full_pair_sample(model_count, swap_rate)
    return min(full_pairs, primary_unique + swap_unique)


def _prewarm_l2mo_pair_profiles(
    *,
    run_dir: Path,
    task_ids: list[str],
    models: list[str],
    models_config_path: Path,
    workers: int,
    pairs_per_task: int,
    seed: int,
    overwrite: bool,
    dry_run: bool,
    tracker: PilotProgress,
) -> int:
    task_paths = {path.stem: path for path in _task_paths_for_ids(run_dir, task_ids)}
    jobs: list[tuple[Path, str, str]] = []
    for task_id in task_ids:
        task_path = task_paths.get(task_id)
        if task_path is None:
            continue
        for left, right in _l2mo_prewarm_pairs(
            models=models,
            task_id=task_id,
            target_pairs=pairs_per_task,
            seed=seed,
        ):
            jobs.append((task_path, left, right))
    stage_total = len(jobs)
    tracker.begin_stage("l2mo_pair_prewarm", stage_total, active_workers=workers)
    if dry_run or not jobs:
        tracker.finish_stage(stage_total)
        tracker.set_l2mo_seen(_count_l2mo_profiles(run_dir))
        return stage_total

    done = 0

    def _run_one(job: tuple[Path, str, str]) -> Path:
        task_path, left, right = job
        return ensure_l2mo_profile(
            run_dir=run_dir,
            task_path=task_path,
            models_config_path=models_config_path,
            left=left,
            right=right,
            extract_workers=1,
            # The task-level cache has just been warmed. Pair prewarm must reuse it
            # even when the outer run uses --overwrite, otherwise every pair rebuilds
            # atom extraction/canonicalization and destroys throughput.
            overwrite=False,
        )

    max_workers = max(1, min(workers, len(jobs)))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_run_one, job) for job in jobs]
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                tracker.add_error(f"l2mo_pair_prewarm failed: {type(exc).__name__}: {str(exc)[:240]}")
                raise
            done += 1
            tracker.update_stage(done)
            if done % 20 == 0:
                tracker.set_l2mo_seen(_count_l2mo_profiles(run_dir))
    tracker.finish_stage(done)
    tracker.set_l2mo_seen(_count_l2mo_profiles(run_dir))
    return stage_total


def _diagnose_aux(run_dir: Path, primary_subdir: str, aux_subdirs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for aux in aux_subdirs:
        dim_rows: dict[str, Any] = {}
        for dimension in DIMENSIONS:
            primary = _leaderboard_scores(run_dir / primary_subdir / dimension / "leaderboard.json")
            other = _leaderboard_scores(run_dir / aux / dimension / "leaderboard.json")
            common = sorted(set(primary) & set(other))
            dim_rows[dimension] = {
                "common_models": len(common),
                "spearman_bt_skill": _spearman([primary[m] for m in common], [other[m] for m in common]),
            }
        out[aux] = dim_rows
    return out


def _pair_majority(rows: list[dict[str, Any]]) -> dict[tuple[str, tuple[str, str]], str]:
    grouped: dict[tuple[str, tuple[str, str]], list[str]] = {}
    for row in rows:
        left = str(row.get("candidate_left") or "")
        right = str(row.get("candidate_right") or "")
        key = (str(row.get("task_id") or ""), tuple(sorted((left, right))))
        if row.get("winner") == "A":
            winner = str(row.get("presented_a") or "")
        elif row.get("winner") == "B":
            winner = str(row.get("presented_b") or "")
        else:
            winner = "tie"
        grouped.setdefault(key, []).append(winner)
    out: dict[tuple[str, tuple[str, str]], str] = {}
    for key, winners in grouped.items():
        counts: dict[str, int] = {}
        for winner in winners:
            counts[winner] = counts.get(winner, 0) + 1
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if len(ordered) > 1 and ordered[0][1] == ordered[1][1]:
            out[key] = "tie"
        else:
            out[key] = ordered[0][0]
    return out


def _duplicate_consistency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, tuple[str, str]], list[str]] = {}
    for row in rows:
        left = str(row.get("candidate_left") or "")
        right = str(row.get("candidate_right") or "")
        key = (str(row.get("task_id") or ""), tuple(sorted((left, right))))
        if row.get("winner") == "A":
            winner = str(row.get("presented_a") or "")
        elif row.get("winner") == "B":
            winner = str(row.get("presented_b") or "")
        else:
            winner = "tie"
        grouped.setdefault(key, []).append(winner)
    multi = [winners for winners in grouped.values() if len(winners) > 1]
    agree = sum(1 for winners in multi if len(set(winners)) == 1)
    return {
        "groups_with_duplicates": len(multi),
        "consistent_groups": agree,
        "duplicate_consistency": agree / max(1, len(multi)),
    }


def _diagnose_aux_agreement(run_dir: Path, primary_subdir: str, aux_subdirs: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for aux in aux_subdirs:
        dim_rows: dict[str, Any] = {}
        for dimension in DIMENSIONS:
            primary_rows = _read_jsonl(run_dir / primary_subdir / dimension / "comparisons.jsonl")
            aux_rows = _read_jsonl(run_dir / aux / dimension / "comparisons.jsonl")
            primary = _pair_majority(primary_rows)
            other = _pair_majority(aux_rows)
            common = sorted(set(primary) & set(other))
            agree = sum(1 for key in common if primary[key] == other[key])
            decisive = [key for key in common if primary[key] != "tie" and other[key] != "tie"]
            decisive_agree = sum(1 for key in decisive if primary[key] == other[key])
            dim_rows[dimension] = {
                "overlap_pairs": len(common),
                "pair_majority_agreement": agree / max(1, len(common)),
                "decisive_pairs": len(decisive),
                "decisive_agreement": decisive_agree / max(1, len(decisive)),
                "primary_duplicate_consistency": _duplicate_consistency(primary_rows),
                "aux_duplicate_consistency": _duplicate_consistency(aux_rows),
            }
        out[aux] = dim_rows
    return out


def _write_report(run_dir: Path, cfg: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    gates = _pilot_gates(diagnostics)
    diagnostics["gates"] = gates
    report_dir = ROOT / "analysis" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"{run_dir.name}_llm_only_pilot_report.md"
    lines = [
        "# LLM-only Pilot Report",
        "",
        f"Run id: `{run_dir.name}`",
        f"Created: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "## Scale",
        "",
        f"- Tasks: `{len(cfg.get('task_ids', []))}`",
        f"- Subject models: `{len(cfg.get('subject_models', []))}`",
        f"- Samples per model-task: `{cfg.get('samples_per_model')}`",
        "",
        "## Diagnostics",
        "",
        "## Pass Gates",
        "",
        *[f"- `{name}`: {'PASS' if ok else 'FAIL'}" for name, ok in gates.items()],
        "",
        "## Raw Diagnostics",
        "",
        "```json",
        json.dumps(diagnostics, indent=2, ensure_ascii=False),
        "```",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(report_dir / f"{run_dir.name}_llm_only_pilot_diagnostics.json", diagnostics)
    _log(f"[pilot] wrote report {report_path}")


def _pilot_gates(diagnostics: dict[str, Any]) -> dict[str, bool]:
    generation = diagnostics.get("generation", {})
    l2mo = diagnostics.get("l2mo", {})
    primary = diagnostics.get("primary_pairwise", {})
    order_effects = diagnostics.get("order_effects", {})
    gates = {
        "generation_sample_completion_ge_0.98": float(generation.get("sample_completion_rate") or 0.0) >= 0.98,
        "core_idea_parse_ge_0.98": float(generation.get("core_idea_parse_rate") or 0.0) >= 0.98,
        "visual_description_parse_ge_0.95": float(generation.get("visual_description_parse_rate") or 0.0) >= 0.95,
        "l2mo_profile_completion_ge_0.98": float(l2mo.get("profile_completion_rate") or 0.0) >= 0.98,
        "l2mo_readable_top_cliche_ge_0.95": float(l2mo.get("readable_top_cliche_rate") or 0.0) >= 0.95,
    }
    for dimension, rows in primary.items():
        gates[f"{dimension}_json_repair_le_0.02"] = float(rows.get("json_repair_rate") or 0.0) <= 0.02
        tie = float(rows.get("tie_rate") or 0.0)
        gates[f"{dimension}_tie_rate_target"] = 0.10 <= tie <= 0.35
        if dimension == "usefulness":
            gates["usefulness_tie_rate_not_over_0.40"] = tie <= 0.40
    for dimension, rows in order_effects.items():
        gates[f"{dimension}_swap_reversed_order_rate_ge_0.90"] = (
            float(rows.get("reversed_order_rate") or 0.0) >= 0.90
        )
        gates[f"{dimension}_decisive_flip_rate_le_0.20"] = (
            float(rows.get("decisive_flip_rate") or 0.0) <= 0.20
        )
    primary_dup = diagnostics.get("primary_duplicate_consistency", {})
    gates["expressiveness_duplicate_consistency_ge_0.70"] = (
        float(primary_dup.get("expressiveness", {}).get("duplicate_consistency") or 0.0) >= 0.70
    )
    gates["novelty_duplicate_consistency_ge_0.75"] = (
        float(primary_dup.get("novelty", {}).get("duplicate_consistency") or 0.0) >= 0.75
    )
    return gates


def _pairwise_cmd(
    *,
    run_id: str,
    cfg: dict[str, Any],
    dimensions: list[str],
    output_subdir: str,
    judge_model: str,
    workers: int,
    task_ids: list[str],
    pair_sample_rate: float,
    direction_mode: str,
    dry_run: bool,
    double_judge: str,
    pair_mode: str,
    budget_per_question: int,
    active_batch_size: int,
    pair_sample_count: int,
) -> list[str]:
    return [
        sys.executable,
        "scripts/run_pairwise_bt.py",
        "--run-id",
        run_id,
        "--dimensions",
        ",".join(dimensions),
        "--task-types",
        ",".join(cfg.get("task_types", ["abstraction", "combination", "transformation", "adaption"])),
        "--task-ids",
        ",".join(task_ids),
        "--target-models",
        ",".join(cfg["subject_models"]),
        "--judge-model-name",
        judge_model,
        "--json-repair-model-name",
        str(cfg.get("json_repair_model", "deepseek-v4-flash-official")),
        "--workers",
        str(workers),
        "--budget-per-question",
        str(budget_per_question),
        "--double-judge",
        double_judge,
        "--pair-mode",
        pair_mode,
        "--pair-sample-rate",
        str(pair_sample_rate),
        "--pair-sample-count",
        str(pair_sample_count),
        "--direction-mode",
        direction_mode,
        "--active-batch-size",
        str(active_batch_size),
        "--output-subdir",
        output_subdir,
        "--cliche-profiles-root",
        str((ROOT / "data" / "runs" / run_id / "cliche_profiles_l2mo").resolve()),
        *(("--dry-run",) if dry_run else ()),
    ]


def _run_pairwise_dimensions(
    *,
    run_id: str,
    cfg: dict[str, Any],
    dimensions: list[str] | None = None,
    output_subdir: str,
    judge_model: str,
    workers_per_dimension: int,
    task_ids: list[str],
    pair_sample_rate: float,
    direction_mode: str,
    dry_run: bool,
    double_judge: str,
    pair_mode: str,
    budget_per_question: int,
    active_batch_size: int,
    pair_sample_count: int,
    tracker: PilotProgress | None = None,
    stage_name: str = "pairwise",
    stage_total: int = 0,
    active_workers: int = 0,
) -> None:
    selected_dimensions = list(dimensions or DIMENSIONS)
    cmds = [
        _pairwise_cmd(
            run_id=run_id,
            cfg=cfg,
            dimensions=[dimension],
            output_subdir=output_subdir,
            judge_model=judge_model,
            workers=workers_per_dimension,
            task_ids=task_ids,
            pair_sample_rate=pair_sample_rate,
            direction_mode=direction_mode,
            dry_run=dry_run,
            double_judge=double_judge,
            pair_mode=pair_mode,
            budget_per_question=budget_per_question,
            active_batch_size=active_batch_size,
            pair_sample_count=pair_sample_count,
        )
        for dimension in selected_dimensions
    ]
    if tracker is not None:
        _run_commands_with_progress(
            cmds,
            tracker=tracker,
            stage_name=stage_name,
            stage_total=stage_total,
            count_done=lambda: _count_pairwise_records(ROOT / "data" / "runs" / run_id, [output_subdir]),
            active_workers=active_workers or workers_per_dimension * len(selected_dimensions),
            dry_run=dry_run,
        )
        return
    with ThreadPoolExecutor(max_workers=len(cmds)) as ex:
        futures = [ex.submit(_run, cmd, dry_run=False) for cmd in cmds]
        for fut in as_completed(futures):
            fut.result()


def main() -> None:
    parser = ArgumentParser(description="Run Ekphrasis LLM-only pilot")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--max-global-workers", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--stop-after",
        choices=["prepare", "generate", "promote", "l2mo", "primary", "swap", "aux", "report", "all"],
        default="all",
    )
    args = parser.parse_args()

    cfg_path = ROOT / args.config
    cfg = _load_config(cfg_path)
    run_id = args.run_id or str(cfg.get("run_id") or f"{cfg_path.stem}_{time.strftime('%Y%m%d_%H%M%S')}")
    run_dir = ROOT / "data" / "runs" / run_id
    source_root = ROOT / str(cfg["source_tasks_root"])
    task_ids = _split_csv(cfg["task_ids"])
    models = _split_csv(cfg["subject_models"])
    samples_per_model = int(cfg.get("samples_per_model", 3))
    max_workers = max(1, min(int(args.max_global_workers), 300))
    stage_workers = cfg.get("workers", {})
    lazy_l2mo = bool(cfg.get("lazy_l2mo", True))
    if args.overwrite and not args.dry_run:
        _clean_run_for_overwrite(run_dir)

    primary_direction = str(cfg.get("primary_direction_mode", "random"))
    swap_direction = str(cfg.get("swap_direction_mode", "hash_swapped"))
    double_judge = str(cfg.get("double_judge", "auto"))
    primary_pair_mode = str(cfg.get("pair_mode", "active"))
    primary_budget = int(cfg.get("budget_per_question", 50))
    primary_active_batch = int(cfg.get("active_batch_size", 0))
    swap_rate = float(cfg.get("swap_rate", 0.10))
    aux_judges = _split_csv(cfg.get("auxiliary_judges", []))
    aux_task_ids = _split_csv(cfg.get("auxiliary_task_ids", task_ids[:10]))
    aux_pair_sample_count = int(cfg.get("auxiliary_pair_sample_count", 100))
    generation_total = len(task_ids) * len(models) * samples_per_model
    promotion_total = len(task_ids) * len(models)
    tig_cache_total = len(task_ids)
    primary_stage_total = len(task_ids) * len(DIMENSIONS) * primary_budget
    swap_stage_total = len(task_ids) * len(DIMENSIONS) * _ceil_full_pair_sample(len(models), swap_rate)
    aux_stage_total = len(aux_judges) * len(DIMENSIONS) * aux_pair_sample_count
    doublecheck_dimensions = _split_csv(cfg.get("doublecheck_dimensions", []))
    doublecheck_pair_sample_count = int(cfg.get("doublecheck_pair_sample_count", 0))
    doublecheck_double_judge = str(cfg.get("doublecheck_double_judge", "true"))
    doublecheck_stage_total = (
        len(doublecheck_dimensions)
        * max(0, doublecheck_pair_sample_count)
        * (2 if doublecheck_double_judge.strip().lower() in {"auto", "true", "1", "yes"} else 1)
    )
    l2mo_expected = _estimate_l2mo_contexts(
        task_count=len(task_ids),
        model_count=len(models),
        primary_budget=primary_budget,
        swap_rate=swap_rate,
        aux_judge_count=len(aux_judges),
        aux_pair_sample_count=aux_pair_sample_count,
    )
    overall_total = (
        generation_total
        + promotion_total
        + tig_cache_total
        + primary_stage_total
        + swap_stage_total
        + doublecheck_stage_total
        + aux_stage_total
        + l2mo_expected
        + 1
    )
    tracker = PilotProgress(
        run_id=run_id,
        run_dir=run_dir,
        overall_total=overall_total,
        l2mo_expected=l2mo_expected,
        dry_run=args.dry_run,
    )
    try:
        _log(f"[pilot] run_id={run_id} tasks={len(task_ids)} models={len(models)} max_workers={max_workers}")
        _prepare_tasks(
            run_dir=run_dir,
            source_root=source_root,
            task_ids=task_ids,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
        )
        if args.stop_after == "prepare":
            return

        generate_workers = min(int(stage_workers.get("generation", 40)), max_workers)
        _run_with_progress(
            [
                sys.executable,
                "scripts/run_generate_idea_samples.py",
                "--run-id",
                run_id,
                "--models",
                ",".join(models),
                "--task-types",
                ",".join(cfg.get("task_types", ["abstraction", "combination", "transformation", "adaption"])),
                "--task-ids",
                ",".join(task_ids),
                "--samples-per-model",
                str(samples_per_model),
                "--workers",
                str(generate_workers),
                "--tasks-root",
                str(run_dir / "tasks"),
                *(("--overwrite",) if args.overwrite else ()),
            ],
            tracker=tracker,
            stage_name="generation",
            stage_total=generation_total,
            count_done=lambda: _count_idea_samples(run_dir, models, task_ids, samples_per_model),
            active_workers=generate_workers,
            dry_run=args.dry_run,
        )
        if args.stop_after == "generate":
            return

        tracker.begin_stage("promotion", promotion_total, active_workers=1)
        promotion = _promote_primary_samples(
            run_dir=run_dir,
            models=models,
            task_ids=task_ids,
            samples_per_model=samples_per_model,
            dry_run=args.dry_run,
        )
        promoted_count = promotion_total if args.dry_run else _count_promoted(run_dir, models, task_ids)
        tracker.finish_stage(promoted_count)
        _log(
            f"[pilot] promoted primary samples: {promotion['promoted']}/{promotion['expected']} "
            f"fallback={len(promotion.get('fallback') or [])} missing={len(promotion.get('missing') or [])}"
        )
        if args.stop_after == "promote":
            return
        if promotion.get("missing") and not bool(cfg.get("allow_missing_generation", False)):
            report_path = run_dir / "missing_generation_report.json"
            write_json(report_path, {"run_id": run_id, "missing": promotion.get("missing")})
            raise RuntimeError(
                "Generation coverage gate failed before L2MO/pairwise: "
                f"{len(promotion.get('missing') or [])} model-task outputs are missing. "
                f"Backfill them first; see {report_path}."
            )

        if lazy_l2mo:
            (run_dir / "cliche_profiles_l2mo").mkdir(parents=True, exist_ok=True)
            (run_dir / "cliche_profile_cache").mkdir(parents=True, exist_ok=True)
            _log("[pilot] lazy L2MO enabled: task cache will be warmed first; selected pair profiles may be prewarmed.")
            tig_workers = min(int(stage_workers.get("tig", 30)), max_workers)
            _warm_l2mo_task_cache(
                run_dir=run_dir,
                task_ids=task_ids,
                workers=tig_workers,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
                tracker=tracker,
            )
            if bool(cfg.get("l2mo_pair_prewarm", True)):
                prewarm_pairs_per_task = int(
                    cfg.get(
                        "l2mo_prewarm_pairs_per_task",
                        _default_l2mo_prewarm_pairs_per_task(
                            model_count=len(models),
                            primary_budget=primary_budget,
                            swap_rate=swap_rate,
                            double_judge=double_judge,
                        ),
                    )
                )
                prewarm_workers = min(int(stage_workers.get("l2mo_pair_prewarm", tig_workers)), max_workers)
                _log(
                    "[pilot] prewarming L2MO pair profiles: "
                    f"pairs_per_task={prewarm_pairs_per_task} workers={prewarm_workers}"
                )
                _prewarm_l2mo_pair_profiles(
                    run_dir=run_dir,
                    task_ids=task_ids,
                    models=models,
                    models_config_path=ROOT / "config" / "models.yaml",
                    workers=prewarm_workers,
                    pairs_per_task=prewarm_pairs_per_task,
                    seed=int(cfg.get("seed", 42)),
                    overwrite=args.overwrite,
                    dry_run=args.dry_run,
                    tracker=tracker,
                )
        else:
            tig_workers = min(int(stage_workers.get("tig", 30)), max_workers)
            all_pair_profile_total = len(task_ids) * len(models) * (len(models) - 1) // 2
            _run_with_progress(
                [
                    sys.executable,
                    "scripts/run_build_l2mo_cliche_profiles.py",
                    "--run-id",
                    run_id,
                    "--models",
                    ",".join(models),
                    "--task-types",
                    ",".join(cfg.get("task_types", ["abstraction", "combination", "transformation", "adaption"])),
                    "--task-ids",
                    ",".join(task_ids),
                    "--workers",
                    str(tig_workers),
                    "--extract-workers",
                    str(tig_workers),
                    *(("--overwrite",) if args.overwrite else ()),
                    *(("--dry-run",) if args.dry_run else ()),
                ],
                tracker=tracker,
                stage_name="l2mo_all_pairs",
                stage_total=all_pair_profile_total,
                count_done=lambda: _count_l2mo_profiles(run_dir),
                active_workers=tig_workers,
                dry_run=False,
            )
        if args.stop_after == "l2mo":
            return

        primary_total = min(int(stage_workers.get("pairwise_primary", 42)), max_workers)
        _run_pairwise_dimensions(
            run_id=run_id,
            cfg=cfg,
            dimensions=list(DIMENSIONS),
            output_subdir="pairwise",
            judge_model=str(cfg.get("primary_judge", "deepseek-v4-flash-official")),
            workers_per_dimension=max(1, primary_total // 3),
            task_ids=task_ids,
            pair_sample_rate=1.0,
            direction_mode=primary_direction,
            dry_run=args.dry_run,
            double_judge=double_judge,
            pair_mode=primary_pair_mode,
            budget_per_question=primary_budget,
            active_batch_size=primary_active_batch,
            pair_sample_count=0,
            tracker=tracker,
            stage_name="primary_active_bt",
            stage_total=primary_stage_total,
            active_workers=primary_total,
        )
        if args.stop_after == "primary":
            return

        swap_total = min(int(stage_workers.get("swap", 20)), max_workers)
        swap_pair_mode = str(cfg.get("swap_pair_mode", "all_pairs_global"))
        swap_budget = int(cfg.get("swap_budget_per_question", 0))
        swap_double_judge = str(cfg.get("swap_double_judge", "false"))
        _run_pairwise_dimensions(
            run_id=run_id,
            cfg=cfg,
            dimensions=list(DIMENSIONS),
            output_subdir="pairwise_swap",
            judge_model=str(cfg.get("primary_judge", "deepseek-v4-flash-official")),
            workers_per_dimension=max(1, swap_total // 3),
            task_ids=task_ids,
            pair_sample_rate=swap_rate,
            direction_mode=swap_direction,
            dry_run=args.dry_run,
            double_judge=swap_double_judge,
            pair_mode=swap_pair_mode,
            budget_per_question=swap_budget,
            active_batch_size=int(cfg.get("swap_active_batch_size", 0)),
            pair_sample_count=int(cfg.get("swap_pair_sample_count", 0)),
            tracker=tracker,
            stage_name="swap_diagnostics",
            stage_total=swap_stage_total,
            active_workers=swap_total,
        )
        if args.stop_after == "swap":
            return

        if doublecheck_dimensions and doublecheck_pair_sample_count > 0:
            doublecheck_total = min(int(stage_workers.get("doublecheck", 40)), max_workers)
            _run_pairwise_dimensions(
                run_id=run_id,
                cfg=cfg,
                dimensions=doublecheck_dimensions,
                output_subdir="pairwise_doublecheck",
                judge_model=str(cfg.get("primary_judge", "deepseek-v4-flash-official")),
                workers_per_dimension=max(1, doublecheck_total // max(1, len(doublecheck_dimensions))),
                task_ids=task_ids,
                pair_sample_rate=1.0,
                direction_mode=primary_direction,
                dry_run=args.dry_run,
                double_judge=doublecheck_double_judge,
                pair_mode=str(cfg.get("doublecheck_pair_mode", "all_pairs_global")),
                budget_per_question=int(cfg.get("doublecheck_budget_per_question", 0)),
                active_batch_size=int(cfg.get("doublecheck_active_batch_size", 0)),
                pair_sample_count=doublecheck_pair_sample_count,
                tracker=tracker,
                stage_name="doublecheck_diagnostics",
                stage_total=doublecheck_stage_total,
                active_workers=doublecheck_total,
            )
        aux_workers = min(int(stage_workers.get("auxiliary_per_judge", 20)), max_workers // max(1, len(aux_judges)))
        aux_pair_sample_rate = float(cfg.get("auxiliary_pair_sample_rate", 1.0))
        aux_double_judge = str(cfg.get("auxiliary_double_judge", "false"))
        aux_pair_mode = str(cfg.get("auxiliary_pair_mode", "all_pairs_global"))
        aux_budget = int(cfg.get("auxiliary_budget_per_question", 0))
        aux_active_batch = int(cfg.get("auxiliary_active_batch_size", 0))
        aux_cmds = []
        aux_subdirs = []
        for judge in aux_judges:
            output_subdir = "pairwise_aux_" + judge.replace("/", "-")
            aux_subdirs.append(output_subdir)
            aux_cmds.append(
                _pairwise_cmd(
                    run_id=run_id,
                    cfg=cfg,
                    dimensions=list(DIMENSIONS),
                    output_subdir=output_subdir,
                    judge_model=judge,
                    workers=aux_workers,
                    task_ids=aux_task_ids,
                    pair_sample_rate=aux_pair_sample_rate,
                    direction_mode=primary_direction,
                    dry_run=args.dry_run,
                    double_judge=aux_double_judge,
                    pair_mode=aux_pair_mode,
                    budget_per_question=aux_budget,
                    active_batch_size=aux_active_batch,
                    pair_sample_count=aux_pair_sample_count,
                )
            )
        _run_commands_with_progress(
            aux_cmds,
            tracker=tracker,
            stage_name="auxiliary_consistency",
            stage_total=aux_stage_total,
            count_done=lambda: _count_pairwise_records(run_dir, aux_subdirs),
            active_workers=aux_workers * max(1, len(aux_judges)),
            dry_run=args.dry_run,
        )
        if args.stop_after == "aux":
            return

        tracker.begin_stage("report", 1, active_workers=1)
        diagnostics = {
            "generation": _diagnose_generation(run_dir, models, task_ids, samples_per_model),
            "promotion": promotion,
            "l2mo": _diagnose_l2mo(run_dir, task_ids, models, lazy=lazy_l2mo),
            "primary_pairwise": _diagnose_pairwise(run_dir, "pairwise", models),
            "swap_pairwise": _diagnose_pairwise(run_dir, "pairwise_swap", models),
            "doublecheck_pairwise": _diagnose_pairwise(run_dir, "pairwise_doublecheck", models),
            "order_effects": _diagnose_order_effects(run_dir, "pairwise", "pairwise_swap"),
            "auxiliary_rank_correlations": _diagnose_aux(run_dir, "pairwise", aux_subdirs),
            "auxiliary_pair_agreement": _diagnose_aux_agreement(run_dir, "pairwise", aux_subdirs),
            "primary_duplicate_consistency": {
                dimension: _duplicate_consistency(_read_jsonl(run_dir / "pairwise" / dimension / "comparisons.jsonl"))
                for dimension in DIMENSIONS
            },
        }
        _write_report(run_dir, cfg, diagnostics)
        tracker.finish_stage(1)
        tracker.complete()
    finally:
        tracker.close()


if __name__ == "__main__":
    main()
