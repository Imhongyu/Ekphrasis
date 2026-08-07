from __future__ import annotations

import hashlib
import json
import math
import random
import re
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml
from tqdm import tqdm

from prompts.evaluation.pairwise import build_pairwise_evaluation_prompt, default_checklist_items
from src.runner.cliche_profile.l2mo import ensure_l2mo_profile, profile_pair_key
from src.clients.llm_gateway import LLMGateway
from src.utils.english_only import assert_no_han, sanitize_han_text


DEFAULT_PAIRWISE_JUDGE_MODEL_NAME = "deepseek-v4-flash-official"
DEFAULT_JSON_REPAIR_MODEL_NAME = "deepseek-v4-flash-official"
DOUBLE_JUDGE_DIMENSIONS = {"expressiveness", "novelty"}


@dataclass(frozen=True)
class PairwiseBTConfig:
    run_id: str
    dimension: str
    task_types: Tuple[str, ...]
    tasks_root: Path
    extracted_root: Path
    output_root: Path
    models_config_path: Path
    target_models: Tuple[str, ...]
    output_subdir: str = "pairwise"
    anchor_low: Optional[str] = None
    anchor_high: Optional[str] = None
    anchor_low_score: float = 0.0
    anchor_high_score: float = 100.0
    judge_model_name: str = DEFAULT_PAIRWISE_JUDGE_MODEL_NAME
    json_repair_model_name: str = DEFAULT_JSON_REPAIR_MODEL_NAME
    budget_per_question: int = 250
    workers: int = 8
    seed: int = 42
    task_limit: Optional[int] = None
    selected_task_ids: Tuple[str, ...] = ()
    double_judge: Optional[bool] = None
    active_batch_size: Optional[int] = None
    pair_mode: str = "active"
    pair_sample_rate: float = 1.0
    pair_sample_count: Optional[int] = None
    direction_mode: str = "random"
    cliche_profiles_root: Optional[Path] = None
    resume: bool = True
    dry_run: bool = False
    bootstrap_samples: int = 200
    rank_probability_samples: int = 4000
    cycle_min_samples: int = 3
    progress_callback: Optional[Callable[[int, str], None]] = None


def run_pairwise_bt(config: PairwiseBTConfig) -> Dict[str, Any]:
    dimension = config.dimension.strip().lower()
    if dimension not in {"usefulness", "expressiveness", "novelty"}:
        raise ValueError(f"Unsupported dimension: {config.dimension}")
    _validate_anchor_config(config)

    output_dir = config.output_root / config.output_subdir / dimension
    output_dir.mkdir(parents=True, exist_ok=True)
    comparisons_path = output_dir / "comparisons.jsonl"

    tasks = _load_tasks(config.tasks_root, config.task_types, config.task_limit, set(config.selected_task_ids))
    assert_no_han(tasks, context=f"pairwise task inputs {config.tasks_root}")
    model_names = _model_pool(config)
    model_configs = _load_model_configs(config.models_config_path)
    _require_model_config(model_configs, config.judge_model_name)
    _require_model_config(model_configs, config.json_repair_model_name)

    preflight = _preflight(tasks, config.extracted_root, model_names, dimension)
    _write_json(output_dir / "preflight.json", preflight)

    metadata = _metadata(config, model_names, len(tasks), preflight)
    _write_json(output_dir / "metadata.json", metadata)

    existing = _load_comparisons(comparisons_path) if config.resume else []
    seen_keys = {item.get("comparison_key") for item in existing}
    records = list(existing)

    estimated_calls = _estimate_api_calls(
        question_count=len(tasks),
        model_count=len(model_names),
        budget_per_question=config.budget_per_question,
        double_judge=_use_double_judge(config, dimension),
        pair_mode=config.pair_mode,
        pair_sample_rate=config.pair_sample_rate,
        pair_sample_count=config.pair_sample_count,
    )
    if config.dry_run:
        summary = {
            "dry_run": True,
            "output_dir": str(output_dir),
            "question_count": len(tasks),
            "models": model_names,
            "estimated_api_calls": estimated_calls,
            "preflight": preflight,
            "note": "No judge calls were made.",
        }
        _write_json(output_dir / "dry_run_summary.json", summary)
        return summary

    gateway = LLMGateway()
    by_question = _records_by_question(records)
    write_lock = threading.Lock()
    progress_lock = threading.Lock()
    judge_progress = tqdm(
        total=estimated_calls["upper_bound_api_calls"],
        desc=f"pairwise judge calls {dimension}",
        unit="call",
        leave=True,
    )

    def _advance_judge_progress(count: int = 1) -> None:
        with progress_lock:
            judge_progress.update(count)
        if config.progress_callback:
            config.progress_callback(count, dimension)

    def _rng_for_task(question_id: str) -> random.Random:
        h = zlib.adler32(question_id.encode("utf-8"))
        return random.Random((config.seed * 1_000_003 + h) % (2**31))

    def _process_task(task_index: int, task: Dict[str, Any]) -> Tuple[int, str, List[Dict[str, Any]]]:
        question_id = task["task_id"]
        question_records = list(by_question.get(question_id, []))
        new_records = _run_question(
            task=task,
            config=config,
            dimension=dimension,
            model_names=model_names,
            model_configs=model_configs,
            gateway=gateway,
            rng=_rng_for_task(question_id),
            existing_keys=seen_keys,
            existing_records=question_records,
            progress_callback=_advance_judge_progress,
        )
        return task_index, question_id, new_records

    try:
        if config.pair_mode == "all_pairs_global":
            records = _run_all_pairs_global(
                tasks=tasks,
                config=config,
                dimension=dimension,
                model_names=model_names,
                model_configs=model_configs,
                gateway=gateway,
                records=records,
                by_question=by_question,
                seen_keys=seen_keys,
                comparisons_path=comparisons_path,
                write_lock=write_lock,
                progress_callback=_advance_judge_progress,
            )
        elif not tasks:
            pass
        elif config.workers <= 1:
            progress = tqdm(
                enumerate(tasks, start=1),
                total=len(tasks),
                desc=f"pairwise tasks {dimension}",
                unit="task",
                leave=True,
            )
            for task_index, task in progress:
                _, question_id, new_records = _process_task(task_index, task)
                if new_records:
                    _append_jsonl(comparisons_path, new_records)
                    records.extend(new_records)
                    by_question.setdefault(question_id, []).extend(new_records)
                progress.set_postfix(
                    task=question_id,
                    new=len(new_records),
                    total_records=len(records),
                    refresh=True,
                )
        else:
            max_q = min(config.workers, len(tasks))
            with ThreadPoolExecutor(max_workers=max_q) as pool:
                futs = {pool.submit(_process_task, i, t): (i, t) for i, t in enumerate(tasks, start=1)}
                progress = tqdm(
                    as_completed(futs),
                    total=len(futs),
                    desc=f"pairwise tasks {dimension}",
                    unit="task",
                    leave=True,
                )
                for fut in progress:
                    task_index, question_id, new_records = fut.result()
                    if new_records:
                        with write_lock:
                            _append_jsonl(comparisons_path, new_records)
                            records.extend(new_records)
                            by_question.setdefault(question_id, []).extend(new_records)
                    with write_lock:
                        total = len(records)
                    progress.set_postfix(
                        task=question_id,
                        new=len(new_records),
                        total_records=total,
                        refresh=True,
                    )
    finally:
        judge_progress.close()

    outputs = aggregate_pairwise_results(
        records=records,
        model_names=model_names,
        output_dir=output_dir,
        dimension=dimension,
        anchor_low=config.anchor_low,
        anchor_high=config.anchor_high,
        anchor_low_score=config.anchor_low_score,
        anchor_high_score=config.anchor_high_score,
        seed=config.seed,
        bootstrap_samples=config.bootstrap_samples,
        rank_probability_samples=config.rank_probability_samples,
        cycle_min_samples=config.cycle_min_samples,
    )
    _write_json(output_dir / "metadata.json", {**metadata, "completed_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    return outputs


def _run_all_pairs_global(
    *,
    tasks: List[Dict[str, Any]],
    config: PairwiseBTConfig,
    dimension: str,
    model_names: List[str],
    model_configs: Dict[str, Dict[str, Any]],
    gateway: LLMGateway,
    records: List[Dict[str, Any]],
    by_question: Dict[str, List[Dict[str, Any]]],
    seen_keys: set,
    comparisons_path: Path,
    write_lock: threading.Lock,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> List[Dict[str, Any]]:
    """Run all planned comparisons through one global queue to avoid task-level tails."""
    double_judge = _use_double_judge(config, dimension)
    api_work: List[Tuple[Dict[str, Any], Tuple[str, str, str, str, bool, int, str], Dict[str, str]]] = []
    auto_records: List[Dict[str, Any]] = []
    fixed_pair_selection = _fixed_global_pair_selection(
        tasks=tasks,
        model_names=model_names,
        dimension=dimension,
        seed=config.seed,
        pair_sample_count=config.pair_sample_count,
    )

    for task in tasks:
        question_id = task["task_id"]
        responses = {
            model: _load_response(config.extracted_root, model, question_id, dimension)
            for model in model_names
        }
        all_pairs = [(model_names[i], model_names[j]) for i in range(len(model_names)) for j in range(i + 1, len(model_names))]
        if fixed_pair_selection is not None:
            planned_pairs = [
                (left, right)
                for left, right in all_pairs
                if (question_id, tuple(sorted((left, right)))) in fixed_pair_selection
            ]
        else:
            planned_pairs = _sample_pairs_for_question(
                all_pairs=all_pairs,
                question_id=question_id,
                dimension=dimension,
                rate=config.pair_sample_rate,
                seed=config.seed,
            )
        if fixed_pair_selection is None and config.budget_per_question > 0:
            max_pairs = max(0, config.budget_per_question // (2 if double_judge else 1))
            planned_pairs = planned_pairs[:max_pairs]
        for left, right in planned_pairs:
            repeat_index = 0
            rng = _rng_for_task_pair(config.seed, question_id, dimension, left, right)
            directions = (
                [(left, right, False), (right, left, True)]
                if double_judge
                else [
                    _single_direction(
                        left,
                        right,
                        rng,
                        config.direction_mode,
                        seed=config.seed,
                        dimension=dimension,
                        question_id=question_id,
                    )
                ]
            )
            for presented_a, presented_b, swap_flag in directions:
                key = _comparison_key(
                    dimension=dimension,
                    question_id=question_id,
                    left=left,
                    right=right,
                    presented_a=presented_a,
                    presented_b=presented_b,
                    repeat_index=repeat_index,
                    judge_model_name=config.judge_model_name,
                )
                if key in seen_keys:
                    continue
                auto = _auto_empty_decision(
                    task=task,
                    dimension=dimension,
                    left=left,
                    right=right,
                    presented_a=presented_a,
                    presented_b=presented_b,
                    swap_flag=swap_flag,
                    repeat_index=repeat_index,
                    key=key,
                    responses=responses,
                    judge_model_name=config.judge_model_name,
                )
                if auto is not None:
                    seen_keys.add(key)
                    auto_records.append(auto)
                else:
                    api_work.append((task, (left, right, presented_a, presented_b, swap_flag, repeat_index, key), responses))

    if auto_records:
        with write_lock:
            _append_jsonl(comparisons_path, auto_records)
            records.extend(auto_records)
            for record in auto_records:
                by_question.setdefault(str(record.get("task_id")), []).append(record)

    if not api_work:
        return records

    def _safe_judge_one(
        task: Dict[str, Any],
        item: Tuple[str, str, str, str, bool, int, str],
        responses: Dict[str, str],
    ) -> Optional[Dict[str, Any]]:
        try:
            return _judge_one(task, dimension, item, responses, config, model_configs, gateway)
        except Exception as exc:
            tqdm.write(
                "[pairwise] transient judge failure; comparison left unrecorded for resume: "
                f"{type(exc).__name__}: {str(exc)[:240]}"
            )
            return None

    max_workers = max(1, min(len(api_work), config.workers))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_safe_judge_one, task, item, responses)
            for task, item, responses in api_work
        ]
        progress = tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"global pairwise queue {dimension}",
            unit="cmp",
            leave=True,
        )
        for future in progress:
            record = future.result()
            if record is None:
                continue
            with write_lock:
                if record["comparison_key"] in seen_keys:
                    continue
                _append_jsonl(comparisons_path, [record])
                records.append(record)
                by_question.setdefault(str(record.get("task_id")), []).append(record)
                seen_keys.add(record["comparison_key"])
                total = len(records)
            if progress_callback:
                progress_callback(1)
            progress.set_postfix(total_records=total, refresh=True)
    return records


def aggregate_pairwise_results(
    *,
    records: List[Dict[str, Any]],
    model_names: List[str],
    output_dir: Path,
    dimension: str,
    anchor_low: Optional[str],
    anchor_high: Optional[str],
    anchor_low_score: float,
    anchor_high_score: float,
    seed: int,
    bootstrap_samples: int,
    rank_probability_samples: int,
    cycle_min_samples: int,
) -> Dict[str, Any]:
    raw_records = _dedupe_comparison_records(records)
    records = _consensus_comparison_records(raw_records)
    _write_jsonl(output_dir / "consensus_comparisons.jsonl", records)
    bt_records = _bt_records(records, model_names)
    fit = _fit_bt(model_names, bt_records)
    theta = fit["theta"]
    sigma = fit["sigma"]
    raw_winrates = _raw_winrates(records, model_names)
    borda = _borda_scores(records, model_names)
    expected_winrate = _expected_winrates_for_models(model_names, theta)
    rank_probs = _rank_probabilities(model_names, theta, sigma, seed, rank_probability_samples)
    pairwise_uncertainty = _pairwise_uncertainty(model_names, theta, sigma)
    tiers = _diff_se_tiers(model_names, theta, sigma)
    bootstrap = _bootstrap_ci(records, model_names, seed, bootstrap_samples)

    raw_score = {m: expected_winrate[m] * 100.0 for m in model_names}
    calibration = _anchor_calibration(
        raw_score=raw_score,
        anchor_low=anchor_low,
        anchor_high=anchor_high,
        anchor_low_score=anchor_low_score,
        anchor_high_score=anchor_high_score,
    )

    leaderboard = []
    for idx, model in enumerate(model_names):
        ci = bootstrap.get(model, {})
        marginal_se = math.sqrt(max(float(sigma[idx, idx]), 0.0))
        item = {
            "model": model,
            "bt_skill": theta[idx],
            "bt_se": marginal_se,
            "marginal_se_unidentifiable": marginal_se,
            "bt_se_note": "Marginal SE includes the non-identifiable BT location drift; use pairwise_uncertainty.diff_se for model differences.",
            "expected_winrate": expected_winrate[model],
            "raw_score_0_100": raw_score[model],
            "raw_winrate": raw_winrates[model]["winrate"],
            "wins": raw_winrates[model]["wins"],
            "losses": raw_winrates[model]["losses"],
            "ties": raw_winrates[model]["ties"],
            "borda_score": borda[model],
            "rank_probabilities": rank_probs[model],
            "bootstrap_ci": ci,
        }
        if calibration.get("available"):
            item["anchor_calibrated_score"] = calibration["scores"].get(model)
        leaderboard.append(item)
    leaderboard.sort(key=lambda x: (x["bt_skill"], x["expected_winrate"]), reverse=True)

    outputs = {
        "dimension": dimension,
        "leaderboard": leaderboard,
        "tiers": tiers,
        "tier_method": "pairwise theta-difference indistinguishability using |diff| <= 1.96 * diff_se",
        "pairwise_uncertainty": pairwise_uncertainty,
        "anchor_calibration": calibration,
        "comparison_count": len(records),
        "raw_comparison_count": len(raw_records),
        "aggregation_mode": "candidate-pair consensus before BT",
        "judge_call_count": sum(1 for r in raw_records if not r.get("auto_decision")),
    }
    _write_json(output_dir / "leaderboard.json", outputs)
    _write_json(
        output_dir / "bt_state.json",
        {
            "models": model_names,
            "theta": theta.tolist(),
            "sigma": sigma.tolist(),
            "pairwise_uncertainty": pairwise_uncertainty,
            "expected_winrate": expected_winrate,
        },
    )
    return outputs


def _run_question(
    *,
    task: Dict[str, Any],
    config: PairwiseBTConfig,
    dimension: str,
    model_names: List[str],
    model_configs: Dict[str, Dict[str, Any]],
    gateway: LLMGateway,
    rng: random.Random,
    existing_keys: set,
    existing_records: List[Dict[str, Any]],
    progress_callback: Optional[Callable[[int], None]] = None,
) -> List[Dict[str, Any]]:
    question_id = task["task_id"]
    responses = {
        model: _load_response(config.extracted_root, model, question_id, dimension)
        for model in model_names
    }
    all_pairs = [(model_names[i], model_names[j]) for i in range(len(model_names)) for j in range(i + 1, len(model_names))]
    double_judge = _use_double_judge(config, dimension)
    batch_size = max(1, config.active_batch_size or config.workers)
    if config.pair_mode == "all_pairs":
        planned_pairs = _sample_pairs_for_question(
            all_pairs=all_pairs,
            question_id=question_id,
            dimension=dimension,
            rate=config.pair_sample_rate,
            seed=config.seed,
        )
        already_seen = {
            tuple(sorted((r.get("candidate_left"), r.get("candidate_right"))))
            for r in existing_records
            if r.get("candidate_left") and r.get("candidate_right")
        }
        pending = [pair for pair in planned_pairs if tuple(sorted(pair)) not in already_seen]
        if config.budget_per_question > 0:
            max_pairs = max(0, config.budget_per_question // (2 if double_judge else 1))
            pending = pending[:max_pairs]
        batch_records: List[Dict[str, Any]] = []
        for start in range(0, len(pending), batch_size):
            jobs = pending[start : start + batch_size]
            batch_records.extend(
                _judge_batch(
                    task=task,
                    dimension=dimension,
                    pairs=jobs,
                    responses=responses,
                    double_judge=double_judge,
                    config=config,
                    model_configs=model_configs,
                    gateway=gateway,
                    rng=rng,
                    existing_keys=existing_keys,
                    existing_question_records=existing_records + batch_records,
                    progress_callback=progress_callback,
                )
            )
        return batch_records

    remaining_budget = max(0, config.budget_per_question - sum(1 for r in existing_records if not r.get("auto_decision")))
    new_records: List[Dict[str, Any]] = []
    question_records = list(existing_records)

    warm_pairs = _spanning_tree_pairs(model_names)
    pair_counts = _pair_counts(question_records, model_names)
    pending = [pair for pair in warm_pairs if pair_counts.get(tuple(sorted(pair)), 0) == 0]

    while remaining_budget > 0:
        if pending:
            selected_pairs = pending[:batch_size]
            pending = pending[batch_size:]
        else:
            bt_records = _bt_records(question_records, model_names)
            fit = _fit_bt(model_names, bt_records)
            selected_pairs = _select_active_pairs(
                pairs=all_pairs,
                model_names=model_names,
                sigma=fit["sigma"],
                pair_counts=_pair_counts(question_records, model_names),
                batch_size=batch_size,
                rng=rng,
            )
        if not selected_pairs:
            break

        jobs = []
        budget_for_batch = remaining_budget
        for pair in selected_pairs:
            calls_needed = 2 if double_judge else 1
            if budget_for_batch < calls_needed:
                continue
            jobs.append(pair)
            budget_for_batch -= calls_needed
        if not jobs:
            break

        batch_records = _judge_batch(
            task=task,
            dimension=dimension,
            pairs=jobs,
            responses=responses,
            double_judge=double_judge,
            config=config,
            model_configs=model_configs,
            gateway=gateway,
            rng=rng,
            existing_keys=existing_keys,
            existing_question_records=question_records,
            progress_callback=progress_callback,
        )
        if not batch_records:
            break
        api_calls = sum(1 for r in batch_records if not r.get("auto_decision"))
        remaining_budget -= api_calls
        new_records.extend(batch_records)
        question_records.extend(batch_records)
    return new_records


def _judge_batch(
    *,
    task: Dict[str, Any],
    dimension: str,
    pairs: List[Tuple[str, str]],
    responses: Dict[str, str],
    double_judge: bool,
    config: PairwiseBTConfig,
    model_configs: Dict[str, Dict[str, Any]],
    gateway: LLMGateway,
    rng: random.Random,
    existing_keys: set,
    existing_question_records: List[Dict[str, Any]],
    progress_callback: Optional[Callable[[int], None]] = None,
) -> List[Dict[str, Any]]:
    work = []
    for left, right in pairs:
        repeat_index = _next_repeat_index(existing_question_records, left, right)
        directions = (
            [(left, right, False), (right, left, True)]
            if double_judge
            else [
                _single_direction(
                    left,
                    right,
                    rng,
                    config.direction_mode,
                    seed=config.seed,
                    dimension=dimension,
                    question_id=str(task.get("task_id") or ""),
                )
            ]
        )
        for presented_a, presented_b, swap_flag in directions:
            key = _comparison_key(
                dimension=dimension,
                question_id=task["task_id"],
                left=left,
                right=right,
                presented_a=presented_a,
                presented_b=presented_b,
                repeat_index=repeat_index,
                judge_model_name=config.judge_model_name,
            )
            if key in existing_keys:
                continue
            work.append((left, right, presented_a, presented_b, swap_flag, repeat_index, key))

    auto_records = []
    api_work = []
    for item in work:
        left, right, presented_a, presented_b, swap_flag, repeat_index, key = item
        auto = _auto_empty_decision(
            task=task,
            dimension=dimension,
            left=left,
            right=right,
            presented_a=presented_a,
            presented_b=presented_b,
            swap_flag=swap_flag,
            repeat_index=repeat_index,
            key=key,
            responses=responses,
            judge_model_name=config.judge_model_name,
        )
        if auto is not None:
            auto_records.append(auto)
            existing_keys.add(key)
        else:
            api_work.append(item)

    api_records = []
    if api_work:
        with ThreadPoolExecutor(max_workers=max(1, min(len(api_work), config.workers))) as executor:
            futures = [
                executor.submit(
                    _judge_one,
                    task,
                    dimension,
                    item,
                    responses,
                    config,
                    model_configs,
                    gateway,
                )
                for item in api_work
            ]
            for future in as_completed(futures):
                record = future.result()
                if record is None:
                    continue
                api_records.append(record)
                existing_keys.add(record["comparison_key"])
                if progress_callback:
                    progress_callback(1)
    return auto_records + api_records


def _judge_one(
    task: Dict[str, Any],
    dimension: str,
    work_item: Tuple[str, str, str, str, bool, int, str],
    responses: Dict[str, str],
    config: PairwiseBTConfig,
    model_configs: Dict[str, Dict[str, Any]],
    gateway: LLMGateway,
) -> Optional[Dict[str, Any]]:
    left, right, presented_a, presented_b, swap_flag, repeat_index, key = work_item
    prompt = build_pairwise_evaluation_prompt(
        question=_task_brief(task),
        dimension=dimension,
        checklist_items=_checklist_items(task, dimension, config=config, left=left, right=right),
        response_a=sanitize_han_text(responses[presented_a]),
        response_b=sanitize_han_text(responses[presented_b]),
    )
    assert_no_han(prompt, context=f"pairwise prompt {dimension}:{task.get('task_id')}")
    messages = [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": prompt["user"]}]
    judge_cfg = model_configs[config.judge_model_name]
    try:
        response = gateway.chat(judge_cfg, messages)
        text = gateway.extract_text(judge_cfg, response)
    except Exception as exc:
        if _is_fatal_provider_error(exc):
            raise RuntimeError(
                "Fatal provider error during pairwise evaluation; stopping run so it can be resumed "
                f"without spamming failed calls: {type(exc).__name__}: {str(exc)[:240]}"
            ) from exc
        tqdm.write(
            "[pairwise] API call failed after retries; comparison left unrecorded for resume: "
            f"{type(exc).__name__}: {str(exc)[:240]}"
        )
        return None
    parsed = _parse_json_object(text)
    repaired = False
    if parsed is None:
        parsed = _repair_json_with_llm(
            malformed_text=text,
            config=config,
            model_configs=model_configs,
            gateway=gateway,
        )
        repaired = True
    if parsed is None:
        parsed = {
            "dimension": dimension,
            "winner": "tie",
            "confidence": 0.0,
            "overall_rationale": "Judge returned malformed JSON and repair failed.",
            "per_item_outcomes": [],
        }
    return _comparison_record(
        task=task,
        dimension=dimension,
        left=left,
        right=right,
        presented_a=presented_a,
        presented_b=presented_b,
        swap_flag=swap_flag,
        repeat_index=repeat_index,
        key=key,
        judge_model_name=config.judge_model_name,
        result=_normalize_pairwise_result(parsed),
        raw_judge_text=text,
        json_repaired=repaired,
        auto_decision=False,
    )


def _is_fatal_provider_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    fatal_markers = (
        "insufficient balance",
        "payment required",
        "http 402",
        "402 client error",
        "invalid api key",
        "unauthorized",
    )
    return any(marker in text for marker in fatal_markers)


def _repair_json_with_llm(
    *,
    malformed_text: str,
    config: PairwiseBTConfig,
    model_configs: Dict[str, Dict[str, Any]],
    gateway: LLMGateway,
) -> Optional[Dict[str, Any]]:
    repair_cfg = model_configs[config.json_repair_model_name]
    messages = [
        {
            "role": "system",
            "content": "You repair malformed JSON. Return valid JSON only. Do not change the semantic labels.",
        },
        {
            "role": "user",
            "content": (
                "Repair this pairwise evaluation output into valid JSON. "
                "Escape quotes inside strings and preserve winner/confidence fields.\n\n"
                f"{malformed_text}"
            ),
        },
    ]
    try:
        response = gateway.chat(repair_cfg, messages)
        text = gateway.extract_text(repair_cfg, response)
        return _parse_json_object(text)
    except Exception:
        return None


def _comparison_record(
    *,
    task: Dict[str, Any],
    dimension: str,
    left: str,
    right: str,
    presented_a: str,
    presented_b: str,
    swap_flag: bool,
    repeat_index: int,
    key: str,
    judge_model_name: str,
    result: Dict[str, Any],
    raw_judge_text: Optional[str],
    json_repaired: bool,
    auto_decision: bool,
) -> Dict[str, Any]:
    return {
        "comparison_key": key,
        "run_dimension": dimension,
        "task_id": task["task_id"],
        "task_type": task.get("task_type"),
        "task_subtype": task.get("task_subtype"),
        "candidate_left": left,
        "candidate_right": right,
        "presented_a": presented_a,
        "presented_b": presented_b,
        "swap_flag": swap_flag,
        "repeat_index": repeat_index,
        "judge_model": judge_model_name,
        "winner": result["winner"],
        "confidence": result["confidence"],
        "overall_rationale": result.get("overall_rationale", ""),
        "per_item_outcomes": result.get("per_item_outcomes", []),
        "auto_decision": auto_decision,
        "json_repaired": json_repaired,
        "raw_judge_text": raw_judge_text,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _auto_empty_decision(
    *,
    task: Dict[str, Any],
    dimension: str,
    left: str,
    right: str,
    presented_a: str,
    presented_b: str,
    swap_flag: bool,
    repeat_index: int,
    key: str,
    responses: Dict[str, str],
    judge_model_name: str,
) -> Optional[Dict[str, Any]]:
    a_empty = not responses[presented_a].strip()
    b_empty = not responses[presented_b].strip()
    if not a_empty and not b_empty:
        return None
    if a_empty and b_empty:
        winner = "tie"
        confidence = 0.0
        rationale = "Both responses are empty, so no evidence supports either side."
    elif a_empty:
        winner = "B"
        confidence = 1.0
        rationale = "Response A is empty and Response B is non-empty."
    else:
        winner = "A"
        confidence = 1.0
        rationale = "Response B is empty and Response A is non-empty."
    result = {
        "winner": winner,
        "confidence": confidence,
        "overall_rationale": rationale,
        "per_item_outcomes": [
            {
                "item_index": idx,
                "item": item,
                "winner": winner,
                "confidence": confidence,
                "evidence_a": None,
                "evidence_b": None,
                "rationale": rationale,
            }
            for idx, item in enumerate(_checklist_items(task, dimension), start=1)
        ],
    }
    return _comparison_record(
        task=task,
        dimension=dimension,
        left=left,
        right=right,
        presented_a=presented_a,
        presented_b=presented_b,
        swap_flag=swap_flag,
        repeat_index=repeat_index,
        key=key,
        judge_model_name=judge_model_name,
        result=result,
        raw_judge_text=None,
        json_repaired=False,
        auto_decision=True,
    )


def _fit_bt(model_names: List[str], bt_records: List[Tuple[int, int, float]]) -> Dict[str, np.ndarray]:
    n = len(model_names)
    if n == 0:
        return {"theta": np.array([]), "sigma": np.array([[]])}
    theta = np.zeros(n, dtype=float)
    prior_precision = 1.0 / 10.0
    for _ in range(40):
        grad = prior_precision * theta
        hess = prior_precision * np.eye(n)
        for winner, loser, weight in bt_records:
            diff = theta[winner] - theta[loser]
            p = _sigmoid(diff)
            c = max(weight * p * (1.0 - p), 1e-8)
            grad[winner] += weight * (p - 1.0)
            grad[loser] += weight * (1.0 - p)
            hess[winner, winner] += c
            hess[loser, loser] += c
            hess[winner, loser] -= c
            hess[loser, winner] -= c
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(hess) @ grad
        theta -= step
        theta -= float(theta.mean())
        if float(np.max(np.abs(step))) < 1e-6:
            break
    sigma = np.linalg.pinv(hess)
    return {"theta": theta, "sigma": sigma}


def _bt_records(records: List[Dict[str, Any]], model_names: List[str]) -> List[Tuple[int, int, float]]:
    index = {m: i for i, m in enumerate(model_names)}
    out = []
    for record in records:
        winner_model = _winner_model(record)
        loser_model = _loser_model(record)
        if winner_model is None or loser_model is None:
            continue
        if winner_model not in index or loser_model not in index:
            continue
        weight = max(0.0, min(1.0, float(record.get("confidence", 0.5))))
        if weight == 0:
            continue
        out.append((index[winner_model], index[loser_model], weight))
    return out


def _select_active_pairs(
    *,
    pairs: List[Tuple[str, str]],
    model_names: List[str],
    sigma: np.ndarray,
    pair_counts: Dict[Tuple[str, str], int],
    batch_size: int,
    rng: random.Random,
) -> List[Tuple[str, str]]:
    index = {m: i for i, m in enumerate(model_names)}
    scored = []
    for left, right in pairs:
        i, j = index[left], index[right]
        variance = float(sigma[i, i] + sigma[j, j] - 2.0 * sigma[i, j])
        count_penalty = 1.0 / math.sqrt(1.0 + pair_counts.get(tuple(sorted((left, right))), 0))
        scored.append((variance * count_penalty + rng.random() * 1e-9, left, right))
    scored.sort(reverse=True)
    return [(left, right) for _, left, right in scored[:batch_size]]


def _dedupe_comparison_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    deduped = []
    for record in records:
        key = record.get("comparison_key")
        if key:
            if key in seen:
                continue
            seen.add(key)
        deduped.append(record)
    return deduped


def _consensus_comparison_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, Tuple[str, str], str, int], List[Dict[str, Any]]] = {}
    passthrough: List[Dict[str, Any]] = []
    for record in records:
        left = str(record.get("candidate_left") or "")
        right = str(record.get("candidate_right") or "")
        task_id = str(record.get("task_id") or "")
        dimension = str(record.get("run_dimension") or "")
        judge_model = str(record.get("judge_model") or "")
        repeat_index = int(record.get("repeat_index") or 0)
        if not left or not right or not task_id or not dimension:
            passthrough.append(record)
            continue
        key = (task_id, dimension, tuple(sorted((left, right))), judge_model, repeat_index)
        grouped.setdefault(key, []).append(record)

    out: List[Dict[str, Any]] = list(passthrough)
    for key, group in grouped.items():
        if len(group) == 1:
            record = dict(group[0])
            record["aggregation_record"] = False
            out.append(record)
            continue

        task_id, dimension, pair, judge_model, repeat_index = key
        left, right = pair
        support: Dict[str, float] = {left: 0.0, right: 0.0}
        decisive: List[Dict[str, Any]] = []
        ties = 0
        for record in group:
            winner = _winner_model(record)
            if winner in support:
                confidence = max(0.0, min(1.0, float(record.get("confidence") or 0.0)))
                support[winner] += confidence
                decisive.append(record)
            else:
                ties += 1

        ordered = sorted(support.items(), key=lambda item: item[1], reverse=True)
        conflict = bool(decisive and support[left] > 0 and support[right] > 0)
        if not decisive or math.isclose(ordered[0][1], ordered[1][1]):
            consensus_winner_model: Optional[str] = None
            winner_label = "tie"
            confidence = 0.5 if conflict else 0.0
            rationale = "Double-judge consensus produced a tie."
        else:
            consensus_winner_model = ordered[0][0]
            winner_label = "A" if consensus_winner_model == left else "B"
            confidence = min(1.0, ordered[0][1] / max(1, len(group)))
            if ties:
                confidence *= 0.75
            rationale = f"Consensus winner from {len(group)} judgments."

        template = group[0]
        if consensus_winner_model:
            supporting = [record for record in decisive if _winner_model(record) == consensus_winner_model]
            if supporting:
                template = max(supporting, key=lambda record: float(record.get("confidence") or 0.0))

        digest_payload = "|".join([task_id, dimension, left, right, judge_model, str(repeat_index)])
        consensus = dict(template)
        consensus.update(
            {
                "comparison_key": f"{task_id}:{dimension}:consensus:{hashlib.sha1(digest_payload.encode('utf-8')).hexdigest()[:16]}",
                "candidate_left": left,
                "candidate_right": right,
                "presented_a": left,
                "presented_b": right,
                "swap_flag": False,
                "winner": winner_label,
                "confidence": confidence,
                "overall_rationale": rationale,
                "aggregation_record": True,
                "consensus_size": len(group),
                "consensus_ties": ties,
                "consensus_conflict": conflict,
                "consensus_support": support,
                "consensus_from_keys": [str(item.get("comparison_key") or "") for item in group],
            }
        )
        out.append(consensus)
    return out


def _pairwise_uncertainty(model_names: List[str], theta: np.ndarray, sigma: np.ndarray) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i, model_i in enumerate(model_names):
        for j in range(i + 1, len(model_names)):
            model_j = model_names[j]
            diff = float(theta[i] - theta[j])
            var = float(sigma[i, i] + sigma[j, j] - 2.0 * sigma[i, j])
            diff_se = math.sqrt(max(var, 0.0))
            z = diff / diff_se if diff_se > 0 else (math.inf if diff > 0 else -math.inf if diff < 0 else 0.0)
            corr = float(sigma[i, j] / math.sqrt(max(float(sigma[i, i] * sigma[j, j]), 1e-12)))
            p_two_sided = math.erfc(abs(z) / math.sqrt(2.0)) if math.isfinite(z) else 0.0
            rows.append(
                {
                    "model_i": model_i,
                    "model_j": model_j,
                    "theta_i": float(theta[i]),
                    "theta_j": float(theta[j]),
                    "theta_diff_i_minus_j": diff,
                    "diff_var": var,
                    "diff_se": diff_se,
                    "z": z,
                    "p_two_sided_normal_approx": p_two_sided,
                    "win_prob_i_beats_j": _sigmoid(diff),
                    "corr": corr,
                    "distinguishable_95": abs(diff) > 1.96 * diff_se if diff_se > 0 else bool(diff),
                }
            )
    return rows


def _diff_se_tiers(
    model_names: List[str],
    theta: np.ndarray,
    sigma: np.ndarray,
    z_threshold: float = 1.96,
) -> List[Dict[str, Any]]:
    graph = {m: [] for m in model_names}
    for i, model_i in enumerate(model_names):
        for j in range(i + 1, len(model_names)):
            model_j = model_names[j]
            diff = abs(float(theta[i] - theta[j]))
            var = float(sigma[i, i] + sigma[j, j] - 2.0 * sigma[i, j])
            diff_se = math.sqrt(max(var, 0.0))
            indistinguishable = diff <= z_threshold * diff_se if diff_se > 0 else diff == 0.0
            if indistinguishable:
                graph[model_i].append(model_j)
                graph[model_j].append(model_i)

    components = _undirected_components(graph)
    index = {m: i for i, m in enumerate(model_names)}
    components.sort(key=lambda comp: sum(float(theta[index[m]]) for m in comp) / max(1, len(comp)), reverse=True)
    return [
        {
            "tier": tier_idx + 1,
            "models": sorted(comp, key=lambda m: float(theta[index[m]]), reverse=True),
            "mean_bt_skill": sum(float(theta[index[m]]) for m in comp) / max(1, len(comp)),
            "method": f"connected components of pairwise indistinguishability at z_threshold={z_threshold}",
        }
        for tier_idx, comp in enumerate(components)
    ]


def _undirected_components(graph: Dict[str, List[str]]) -> List[List[str]]:
    seen = set()
    components: List[List[str]] = []
    for node in graph:
        if node in seen:
            continue
        stack = [node]
        seen.add(node)
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in graph.get(cur, []):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        components.append(comp)
    return components


def _scc_tiers(records: List[Dict[str, Any]], model_names: List[str], min_samples: int) -> List[Dict[str, Any]]:
    wins: Dict[Tuple[str, str], int] = {}
    for record in records:
        winner = _winner_model(record)
        loser = _loser_model(record)
        if winner and loser:
            wins[(winner, loser)] = wins.get((winner, loser), 0) + 1
    graph = {m: [] for m in model_names}
    for (winner, loser), count in wins.items():
        if count >= min_samples or wins.get((loser, winner), 0) > 0:
            graph[winner].append(loser)
    components = _tarjan_scc(graph)
    score = {m: 0 for m in model_names}
    for (winner, loser), count in wins.items():
        score[winner] += count
        score[loser] -= count
    components.sort(key=lambda comp: sum(score[m] for m in comp) / max(1, len(comp)), reverse=True)
    return [{"tier": idx + 1, "models": comp} for idx, comp in enumerate(components)]


def _bootstrap_ci(records: List[Dict[str, Any]], model_names: List[str], seed: int, samples: int) -> Dict[str, Dict[str, float]]:
    if samples <= 0:
        return {}
    rng = random.Random(seed)
    by_question = _records_by_question(records)
    question_ids = list(by_question)
    if not question_ids:
        return {m: {"p05": 0.0, "p50": 0.0, "p95": 0.0} for m in model_names}
    values = {m: [] for m in model_names}
    for _ in range(samples):
        sampled_records = []
        for _ in question_ids:
            sampled_records.extend(by_question[rng.choice(question_ids)])
        fit = _fit_bt(model_names, _bt_records(sampled_records, model_names))
        for idx, model in enumerate(model_names):
            values[model].append(float(fit["theta"][idx]))
    return {
        model: {
            "p05": float(np.percentile(vals, 5)),
            "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95)),
        }
        for model, vals in values.items()
    }


def _rank_probabilities(
    model_names: List[str],
    theta: np.ndarray,
    sigma: np.ndarray,
    seed: int,
    samples: int,
) -> Dict[str, Dict[str, float]]:
    if samples <= 0:
        return {m: {} for m in model_names}
    rng = np.random.default_rng(seed)
    draw_sigma = sigma + np.eye(len(model_names)) * 1e-8
    draws = rng.multivariate_normal(theta, draw_sigma, size=samples)
    counts = {m: {str(rank): 0 for rank in range(1, len(model_names) + 1)} for m in model_names}
    for row in draws:
        order = list(np.argsort(-row))
        for rank, idx in enumerate(order, start=1):
            counts[model_names[idx]][str(rank)] += 1
    return {
        model: {rank: count / samples for rank, count in rank_counts.items()}
        for model, rank_counts in counts.items()
    }


def _expected_winrates_for_models(model_names: List[str], theta: np.ndarray) -> Dict[str, float]:
    out = {}
    for i, model in enumerate(model_names):
        probs = [_sigmoid(float(theta[i] - theta[j])) for j in range(len(model_names)) if j != i]
        out[model] = float(np.mean(probs)) if probs else 0.5
    return out


def _raw_winrates(records: List[Dict[str, Any]], model_names: List[str]) -> Dict[str, Dict[str, float]]:
    stats = {m: {"wins": 0.0, "losses": 0.0, "ties": 0.0} for m in model_names}
    for record in records:
        winner = _winner_model(record)
        loser = _loser_model(record)
        if winner and loser:
            stats[winner]["wins"] += 1.0
            stats[loser]["losses"] += 1.0
        elif record.get("winner") == "tie":
            a, b = record.get("presented_a"), record.get("presented_b")
            if a in stats:
                stats[a]["ties"] += 1.0
            if b in stats:
                stats[b]["ties"] += 1.0
    for model, item in stats.items():
        denom = item["wins"] + item["losses"] + item["ties"]
        item["winrate"] = (item["wins"] + 0.5 * item["ties"]) / denom if denom else 0.0
    return stats


def _borda_scores(records: List[Dict[str, Any]], model_names: List[str]) -> Dict[str, float]:
    scores = {m: 0.0 for m in model_names}
    counts = {m: 0.0 for m in model_names}
    for record in records:
        a, b = record.get("presented_a"), record.get("presented_b")
        if a not in scores or b not in scores:
            continue
        counts[a] += 1.0
        counts[b] += 1.0
        winner = record.get("winner")
        if winner == "A":
            scores[a] += 1.0
        elif winner == "B":
            scores[b] += 1.0
        else:
            scores[a] += 0.5
            scores[b] += 0.5
    return {m: scores[m] / counts[m] if counts[m] else 0.0 for m in model_names}


def _anchor_calibration(
    *,
    raw_score: Dict[str, float],
    anchor_low: Optional[str],
    anchor_high: Optional[str],
    anchor_low_score: float,
    anchor_high_score: float,
) -> Dict[str, Any]:
    if not anchor_low or not anchor_high:
        return {
            "available": False,
            "reason": "No complete anchor pair was provided; relative BT scores only.",
        }
    low = raw_score.get(anchor_low)
    high = raw_score.get(anchor_high)
    if low is None or high is None:
        return {"available": False, "reason": "Anchor model missing from pool."}
    spread = high - low
    if high <= low or spread <= 20.0:
        return {
            "available": False,
            "reason": "Anchor sanity check failed: anchor_high must exceed anchor_low by more than 20 raw points.",
            "anchor_low_raw": low,
            "anchor_high_raw": high,
            "spread": spread,
        }
    scale = (anchor_high_score - anchor_low_score) / spread
    scores = {m: anchor_low_score + (score - low) * scale for m, score in raw_score.items()}
    return {
        "available": True,
        "anchor_low": anchor_low,
        "anchor_high": anchor_high,
        "anchor_low_raw": low,
        "anchor_high_raw": high,
        "spread": spread,
        "scores": scores,
    }

def _load_tasks(
    tasks_root: Path,
    task_types: Tuple[str, ...],
    task_limit: Optional[int],
    selected_task_ids: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    for task_type in task_types:
        for path in sorted((tasks_root / task_type).glob("*.json")):
            data = _read_json(path)
            if "task_id" not in data:
                data["task_id"] = path.stem
            if selected_task_ids and str(data["task_id"]) not in selected_task_ids:
                continue
            tasks.append(data)
    return tasks[:task_limit] if task_limit else tasks


def _load_response(extracted_root: Path, model: str, question_id: str, dimension: str) -> str:
    path = extracted_root / model / f"{question_id}.json"
    if not path.exists():
        return ""
    data = _read_json(path)
    if data.get("generation_missing"):
        return ""
    field = "visual_description" if dimension == "expressiveness" else "idea"
    text = str(data.get(field) or "").strip()
    if text == "No valid model output was available.":
        return ""
    return text


def _preflight(tasks: List[Dict[str, Any]], extracted_root: Path, model_names: List[str], dimension: str) -> Dict[str, Any]:
    missing = []
    empty = []
    for task in tasks:
        qid = task["task_id"]
        for model in model_names:
            path = extracted_root / model / f"{qid}.json"
            if not path.exists():
                missing.append({"task_id": qid, "model": model})
                continue
            text = _load_response(extracted_root, model, qid, dimension)
            if not text:
                empty.append({"task_id": qid, "model": model})
    return {
        "question_count": len(tasks),
        "model_count": len(model_names),
        "missing_outputs": missing,
        "empty_evaluated_text": empty,
        "missing_count": len(missing),
        "empty_count": len(empty),
    }


def _checklist_items(
    task: Dict[str, Any],
    dimension: str,
    *,
    config: Optional[PairwiseBTConfig] = None,
    left: Optional[str] = None,
    right: Optional[str] = None,
) -> List[str]:
    if dimension == "novelty" and config and config.cliche_profiles_root and left and right:
        dynamic = _dynamic_novelty_items(task=task, config=config, left=left, right=right)
        if dynamic:
            return dynamic
    checklists = task.get("checklists") or {}
    node = checklists.get(dimension) or {}
    key = f"{dimension}_checklist"
    items = node.get(key) or node.get("items") or []
    if dimension == "novelty" and not items:
        return default_checklist_items("novelty")
    return [str(item) for item in items]


def _dynamic_novelty_items(
    *,
    task: Dict[str, Any],
    config: PairwiseBTConfig,
    left: str,
    right: str,
) -> List[str]:
    task_type = str(task.get("task_type") or "")
    task_id = str(task.get("task_id") or "")
    pair_key = profile_pair_key(left, right)
    profile_path = config.cliche_profiles_root / task_type / task_id / f"{pair_key}.json"
    if not profile_path.exists():
        matches = sorted(config.cliche_profiles_root.glob(f"*/{task_id}/{pair_key}.json"))
        if not matches:
            profile_path = _ensure_dynamic_l2mo_profile(task=task, config=config, left=left, right=right)
            if profile_path is None:
                return []
        else:
            profile_path = matches[0]
    profile = _read_json(profile_path)
    ranked = profile.get("ranked_cliches") or []
    items: List[str] = []
    for item in ranked[:5]:
        name = str(item.get("cliche_name") or item.get("name") or item.get("label") or "").strip()
        desc = str(item.get("description") or item.get("why_cliched") or "").strip()
        criteria = item.get("detection_criteria") or []
        criteria_text = "; ".join(str(x).strip() for x in criteria[:2] if str(x).strip())
        detail = ". ".join(part for part in [desc, criteria_text] if part)
        if name:
            items.append(
                "Which response more substantially avoids or transforms the task-specific population cliché "
                f"'{name}'? {detail}".strip()
            )
    items.extend(default_checklist_items("novelty"))
    return items


def _ensure_dynamic_l2mo_profile(
    *,
    task: Dict[str, Any],
    config: PairwiseBTConfig,
    left: str,
    right: str,
) -> Optional[Path]:
    task_path = _task_path_for_l2mo(task=task, config=config)
    if task_path is None:
        return None
    try:
        return ensure_l2mo_profile(
            run_dir=config.output_root,
            task_path=task_path,
            models_config_path=config.models_config_path,
            left=left,
            right=right,
            extract_workers=max(1, min(config.workers, 8)),
        )
    except Exception as exc:
        task_id = str(task.get("task_id") or "")
        print(
            f"[pairwise:l2mo] lazy profile failed task={task_id} left={left} right={right}: "
            f"{type(exc).__name__}: {str(exc)[:240]}",
            flush=True,
        )
        return None


def _task_path_for_l2mo(*, task: Dict[str, Any], config: PairwiseBTConfig) -> Optional[Path]:
    task_type = str(task.get("task_type") or "")
    task_id = str(task.get("task_id") or "")
    if not task_id:
        return None
    candidates = []
    if task_type:
        candidates.append(config.tasks_root / task_type / f"{task_id}.json")
    candidates.extend(sorted(config.tasks_root.glob(f"*/{task_id}.json")))
    for path in candidates:
        if path.exists():
            return path
    return None


def _task_brief(task: Dict[str, Any]) -> str:
    parts = []
    if task.get("task_type"):
        family = str(task.get("task_type") or "")
        subtype = str(task.get("task_subtype") or "").strip()
        parts.append(f"Task family: {family}" + (f" / subtype: {subtype}" if subtype else ""))
    if task.get("task_brief"):
        parts.append(str(task["task_brief"]))
    props = task.get("task_properties") or {}
    if props:
        parts.append("Task properties: " + json.dumps(props, ensure_ascii=False))
    if task.get("constraints"):
        parts.append("Constraints: " + str(task["constraints"]))
    return "\n".join(parts).strip()


def _validate_anchor_config(config: PairwiseBTConfig) -> None:
    if bool(config.anchor_low) != bool(config.anchor_high):
        raise ValueError("Provide both --anchor-low and --anchor-high, or neither.")
    if config.anchor_low and config.anchor_high:
        if config.anchor_low == config.anchor_high:
            raise ValueError("anchor_low and anchor_high must be distinct.")
        targets = set(config.target_models)
        if config.anchor_low in targets or config.anchor_high in targets:
            raise ValueError("Anchor models must not be present in target_models.")


def _model_pool(config: PairwiseBTConfig) -> List[str]:
    pool = list(config.target_models)
    if config.anchor_low and config.anchor_high:
        pool.extend([config.anchor_low, config.anchor_high])
    if len(set(pool)) != len(pool):
        raise ValueError("Model pool contains duplicates.")
    return pool


def _load_model_configs(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return {item["name"]: item for item in data.get("models", []) if item.get("name")}


def _require_model_config(model_configs: Dict[str, Dict[str, Any]], name: str) -> None:
    if name not in model_configs:
        raise ValueError(f"Model '{name}' is not in config/models.yaml")


def _metadata(config: PairwiseBTConfig, model_names: List[str], question_count: int, preflight: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "run_id": config.run_id,
        "dimension": config.dimension,
        "task_types": list(config.task_types),
        "question_count": question_count,
        "target_models": list(config.target_models),
        "model_pool": model_names,
        "anchor_low": config.anchor_low,
        "anchor_high": config.anchor_high,
        "judge_model_name": config.judge_model_name,
        "json_repair_model_name": config.json_repair_model_name,
        "output_subdir": config.output_subdir,
        "budget_per_question": config.budget_per_question,
        "workers": config.workers,
        "seed": config.seed,
        "selected_task_ids": list(config.selected_task_ids),
        "pair_mode": config.pair_mode,
        "pair_sample_rate": config.pair_sample_rate,
        "pair_sample_count": config.pair_sample_count,
        "direction_mode": config.direction_mode,
        "cliche_profiles_root": str(config.cliche_profiles_root) if config.cliche_profiles_root else None,
        "double_judge": _use_double_judge(config, config.dimension),
        "cycle_min_samples": config.cycle_min_samples,
        "preflight_missing_count": preflight["missing_count"],
        "preflight_empty_count": preflight["empty_count"],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _estimate_api_calls(
    question_count: int,
    model_count: int,
    budget_per_question: int,
    double_judge: bool,
    pair_mode: str = "active",
    pair_sample_rate: float = 1.0,
    pair_sample_count: Optional[int] = None,
) -> Dict[str, Any]:
    full_pairs = model_count * (model_count - 1) // 2
    max_calls_per_question = full_pairs * (2 if double_judge else 1)
    if pair_mode == "all_pairs_global" and pair_sample_count and pair_sample_count > 0:
        upper_bound = pair_sample_count * (2 if double_judge else 1)
        planned = None
    elif pair_mode in {"all_pairs", "all_pairs_global"}:
        sampled_pairs = max(1 if full_pairs else 0, math.ceil(full_pairs * max(0.0, min(1.0, pair_sample_rate))))
        planned = sampled_pairs * (2 if double_judge else 1)
        if budget_per_question > 0:
            planned = min(planned, budget_per_question)
        upper_bound = planned * question_count
    else:
        planned = budget_per_question if budget_per_question > 0 else max_calls_per_question
        upper_bound = planned * question_count
    return {
        "full_pairs_per_question": full_pairs,
        "max_calls_per_question_full_round": max_calls_per_question,
        "planned_budget_per_question": budget_per_question,
        "pair_mode": pair_mode,
        "pair_sample_rate": pair_sample_rate,
        "pair_sample_count": pair_sample_count,
        "planned_calls_per_question": planned,
        "upper_bound_api_calls": upper_bound,
    }


def _use_double_judge(config: PairwiseBTConfig, dimension: str) -> bool:
    if config.double_judge is not None:
        return config.double_judge
    return dimension in DOUBLE_JUDGE_DIMENSIONS


def _spanning_tree_pairs(model_names: List[str]) -> List[Tuple[str, str]]:
    return [(model_names[i], model_names[i + 1]) for i in range(len(model_names) - 1)]


def _pair_counts(records: List[Dict[str, Any]], model_names: List[str]) -> Dict[Tuple[str, str], int]:
    model_set = set(model_names)
    counts: Dict[Tuple[str, str], int] = {}
    for record in records:
        left, right = record.get("candidate_left"), record.get("candidate_right")
        if left in model_set and right in model_set:
            key = tuple(sorted((left, right)))
            counts[key] = counts.get(key, 0) + 1
    return counts


def _next_repeat_index(records: List[Dict[str, Any]], left: str, right: str) -> int:
    pair = tuple(sorted((left, right)))
    indices = [
        int(r.get("repeat_index", 0))
        for r in records
        if tuple(sorted((r.get("candidate_left"), r.get("candidate_right")))) == pair
    ]
    return (max(indices) + 1) if indices else 0


def _rng_for_task_pair(seed: int, question_id: str, dimension: str, left: str, right: str) -> random.Random:
    payload = f"{seed}|{dimension}|{question_id}|{left}|{right}|rng"
    value = int(hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12], 16)
    return random.Random(value % (2**31))


def _random_direction(left: str, right: str, rng: random.Random) -> Tuple[str, str, bool]:
    if rng.random() < 0.5:
        return left, right, False
    return right, left, True


def _hash_direction(
    left: str,
    right: str,
    *,
    seed: int,
    dimension: str,
    question_id: str,
    swapped: bool,
) -> Tuple[str, str, bool]:
    payload = f"{seed}|{dimension}|{question_id}|{left}|{right}|direction"
    value = int(hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12], 16) / float(16**12)
    use_swapped = value >= 0.5
    if swapped:
        use_swapped = not use_swapped
    return (right, left, True) if use_swapped else (left, right, False)


def _single_direction(
    left: str,
    right: str,
    rng: random.Random,
    direction_mode: str,
    *,
    seed: int,
    dimension: str,
    question_id: str,
) -> Tuple[str, str, bool]:
    mode = (direction_mode or "random").strip().lower()
    if mode in {"canonical", "left", "ab"}:
        return left, right, False
    if mode in {"swapped", "swap", "right", "ba"}:
        return right, left, True
    if mode in {"hash", "balanced_hash", "hash_balanced"}:
        return _hash_direction(left, right, seed=seed, dimension=dimension, question_id=question_id, swapped=False)
    if mode in {"hash_swapped", "balanced_hash_swapped", "hash-balanced-swapped"}:
        return _hash_direction(left, right, seed=seed, dimension=dimension, question_id=question_id, swapped=True)
    return _random_direction(left, right, rng)


def _sample_pairs_for_question(
    *,
    all_pairs: List[Tuple[str, str]],
    question_id: str,
    dimension: str,
    rate: float,
    seed: int,
) -> List[Tuple[str, str]]:
    if rate >= 1.0:
        return list(all_pairs)
    if rate <= 0:
        return []
    selected: List[Tuple[str, str]] = []
    for left, right in all_pairs:
        payload = f"{seed}|{dimension}|{question_id}|{left}|{right}"
        value = int(hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12], 16) / float(16**12)
        if value < rate:
            selected.append((left, right))
    if not selected and all_pairs:
        selected.append(min(all_pairs, key=lambda pair: hashlib.sha1(f"{seed}|{dimension}|{question_id}|{pair}".encode("utf-8")).hexdigest()))
    return selected


def _fixed_global_pair_selection(
    *,
    tasks: List[Dict[str, Any]],
    model_names: List[str],
    dimension: str,
    seed: int,
    pair_sample_count: Optional[int],
) -> Optional[set[Tuple[str, Tuple[str, str]]]]:
    if not pair_sample_count or pair_sample_count <= 0:
        return None
    candidates: List[Tuple[str, str, Tuple[str, str]]] = []
    all_pairs = [(model_names[i], model_names[j]) for i in range(len(model_names)) for j in range(i + 1, len(model_names))]
    for task in tasks:
        question_id = str(task.get("task_id") or "")
        for left, right in all_pairs:
            pair = tuple(sorted((left, right)))
            payload = f"{seed}|{dimension}|{question_id}|{pair[0]}|{pair[1]}|fixed-global-pair"
            score = hashlib.sha1(payload.encode("utf-8")).hexdigest()
            candidates.append((score, question_id, pair))
    candidates.sort(key=lambda row: row[0])
    keep = candidates[: min(pair_sample_count, len(candidates))]
    return {(question_id, pair) for _, question_id, pair in keep}


def _comparison_key(
    *,
    dimension: str,
    question_id: str,
    left: str,
    right: str,
    presented_a: str,
    presented_b: str,
    repeat_index: int,
    judge_model_name: str,
) -> str:
    pair = "::".join(sorted((left, right)))
    payload = f"{dimension}|{question_id}|{pair}|{presented_a}>{presented_b}|{repeat_index}|{judge_model_name}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"{question_id}:{dimension}:{digest}"


def _winner_model(record: Dict[str, Any]) -> Optional[str]:
    winner = record.get("winner")
    if winner == "A":
        return record.get("presented_a")
    if winner == "B":
        return record.get("presented_b")
    return None


def _loser_model(record: Dict[str, Any]) -> Optional[str]:
    winner = record.get("winner")
    if winner == "A":
        return record.get("presented_b")
    if winner == "B":
        return record.get("presented_a")
    return None


def _normalize_pairwise_result(data: Dict[str, Any]) -> Dict[str, Any]:
    winner = str(data.get("winner", "tie")).strip()
    if winner not in {"A", "B", "tie"}:
        winner = "tie"
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    outcomes = data.get("per_item_outcomes") or []
    if not isinstance(outcomes, list):
        outcomes = []
    return {
        "winner": winner,
        "confidence": confidence,
        "overall_rationale": str(data.get("overall_rationale") or ""),
        "per_item_outcomes": outcomes,
    }


def _parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", stripped, flags=re.S)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _records_by_question(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        out.setdefault(record.get("task_id", ""), []).append(record)
    return out


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_comparisons(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records = []
    seen = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                key = record.get("comparison_key")
                if key:
                    if key in seen:
                        continue
                    seen.add(key)
                records.append(record)
    return records


def _append_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _tarjan_scc(graph: Dict[str, List[str]]) -> List[List[str]]:
    index = 0
    stack: List[str] = []
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    on_stack = set()
    components: List[List[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for neighbor in graph.get(node, []):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])
        if lowlink[node] == indices[node]:
            component = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            components.append(sorted(component))

    for node in graph:
        if node not in indices:
            strongconnect(node)
    return components
