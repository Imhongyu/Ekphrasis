#!/usr/bin/env python3
"""Materialize all leave-two-models-out novelty checklist profiles.

Input is the 400 task-level TIG cache directory produced by
run_build_tig_task_caches_global_embedding.py. This script derives all
task/model-pair L2MO profiles by provenance masking, then summarizes each
profile into a Novelty checklist item with a high-concurrency DeepSeek stage.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from copy import deepcopy
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
import json
import re
import sys
import threading
from time import perf_counter
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompts.cliche_profile.summarize_profile import build_profile_summary_prompt  # noqa: E402
from src.clients.llm_gateway import LLMGateway  # noqa: E402
from src.runner.cliche_profile.common import chat_json, load_chat_model  # noqa: E402
from src.runner.cliche_profile.summarize import (  # noqa: E402
    _cluster_payload,
    _fallback_summary,
    _normalize_summary,
    _valid_summary,
    select_materialization_clusters,
)
from src.utils.english_only import assert_no_han  # noqa: E402
from src.utils.io import read_json, write_json  # noqa: E402


_LOCK = threading.Lock()
_GATEWAY_LOCAL = threading.local()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _thread_gateway() -> LLMGateway:
    gateway = getattr(_GATEWAY_LOCAL, "gateway", None)
    if gateway is None:
        gateway = LLMGateway()
        _GATEWAY_LOCAL.gateway = gateway
    return gateway


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_progress(path: Path, state: dict[str, Any]) -> None:
    with _LOCK:
        state["last_update_at"] = _now_iso()
        write_json(path, state)


def _profile_pair_key(left: str, right: str) -> str:
    safe = [re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") for value in sorted((left, right))]
    return "__".join(safe)


def _profile_path(run_dir: Path, task_type: str, task_id: str, left: str, right: str) -> Path:
    return run_dir / "cliche_profiles_l2mo" / task_type / task_id / f"{_profile_pair_key(left, right)}.json"


def _profile_is_summarized(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = read_json(path)
    except Exception:
        return False
    if str(data.get("summary_status") or "").lower() == "fallback":
        return False
    return bool(data.get("checklist_first_item") and data.get("ranked_cliches"))


def _is_fatal_api_error_text(text: str | None) -> bool:
    if not text:
        return False
    lowered = text.lower()
    if re.search(r"\b(http|status|code)\s*[:=]?\s*402\b", lowered):
        return True
    fatal_markers = [
        "insufficient balance",
        "payment required",
        "can't assign requested address",
        "cannot assign requested address",
    ]
    return any(marker in lowered for marker in fatal_markers)


def _models_from_cache(cache: dict[str, Any]) -> list[str]:
    return sorted({str(s.get("model_id") or "") for s in cache.get("samples", []) if s.get("model_id")})


def _filter_cluster_for_pair(
    *,
    cluster: dict[str, Any],
    atom_by_id: dict[str, dict[str, Any]],
    excluded_models: set[str],
    total_models: int,
    total_responses: int,
    alpha: float,
    beta: float,
    gamma: float,
) -> dict[str, Any] | None:
    atom_ids: list[str] = []
    aliases: set[str] = set()
    examples: list[str] = []
    models: set[str] = set()
    responses: set[str] = set()
    for atom_id in cluster.get("atom_ids") or []:
        atom = atom_by_id.get(str(atom_id))
        if not atom:
            continue
        retained_prov = [
            prov
            for prov in atom.get("provenance", [])
            if str(prov.get("model_id") or "") not in excluded_models
        ]
        if not retained_prov:
            continue
        atom_ids.append(str(atom_id))
        label = str(atom.get("label") or "").strip()
        if label:
            examples.append(label)
        aliases.update(str(alias) for alias in atom.get("aliases", []) if str(alias).strip())
        for prov in retained_prov:
            if prov.get("model_id"):
                models.add(str(prov["model_id"]))
            if prov.get("response_id"):
                responses.add(str(prov["response_id"]))
    if not atom_ids:
        return None

    model_coverage = len(models) / max(1, total_models)
    response_coverage = len(responses) / max(1, total_responses)
    centrality = float(cluster.get("centrality") or 0.0)
    convergence = float(cluster.get("convergence") or 0.0)
    score = alpha * model_coverage + beta * centrality + gamma * convergence
    label_counter = Counter(examples)
    label = str(cluster.get("label") or "")
    if examples:
        label = label_counter.most_common(1)[0][0]
    return {
        "id": cluster.get("id"),
        "type": cluster.get("type"),
        "level": cluster.get("level", 1),
        "label": label,
        "atom_ids": atom_ids,
        "aliases": sorted(aliases)[:40],
        "examples": list(dict.fromkeys(examples))[:8],
        "model_count": len(models),
        "response_count": len(responses),
        "total_models": total_models,
        "total_responses": total_responses,
        "model_coverage": round(model_coverage, 4),
        "response_coverage": round(response_coverage, 4),
        "centrality": round(centrality, 4),
        "convergence": round(convergence, 4),
        "cliche_score": round(score, 4),
    }


def _derive_pair_clusters(
    *,
    cache: dict[str, Any],
    left: str,
    right: str,
    alpha: float,
    beta: float,
    gamma: float,
    max_clusters_store: int,
) -> tuple[list[dict[str, Any]], list[str], int, int]:
    excluded = {left, right}
    reference_samples = [s for s in cache.get("samples", []) if str(s.get("model_id") or "") not in excluded]
    reference_models = sorted({str(s.get("model_id") or "") for s in reference_samples if s.get("model_id")})
    total_models = len(reference_models)
    total_responses = len(reference_samples)
    atom_by_id = {str(atom.get("id") or ""): atom for atom in cache.get("canonical_atoms", [])}
    ranked: list[dict[str, Any]] = []
    for cluster in cache.get("ranked_clusters") or cache.get("clusters") or []:
        updated = _filter_cluster_for_pair(
            cluster=cluster,
            atom_by_id=atom_by_id,
            excluded_models=excluded,
            total_models=total_models,
            total_responses=total_responses,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )
        if updated:
            ranked.append(updated)
    ranked = sorted(ranked, key=lambda c: float(c.get("cliche_score") or 0.0), reverse=True)
    return ranked[:max_clusters_store], reference_models, total_models, total_responses


def derive_task_profiles_job(
    *,
    run_dir: Path,
    cache_path: Path,
    alpha: float,
    beta: float,
    gamma: float,
    max_clusters_store: int,
    overwrite: bool,
) -> dict[str, Any]:
    cache = read_json(cache_path)
    task_type = str(cache.get("task_type") or cache_path.parent.name)
    task_id = str(cache.get("task_id") or cache_path.stem)
    models = _models_from_cache(cache)
    created = 0
    skipped = 0
    for left, right in combinations(models, 2):
        out_path = _profile_path(run_dir, task_type, task_id, left, right)
        if out_path.exists() and not overwrite:
            try:
                existing = read_json(out_path)
            except Exception:
                existing = {}
            if existing.get("clusters"):
                skipped += 1
                continue
        clusters, reference_models, total_models, total_responses = _derive_pair_clusters(
            cache=cache,
            left=left,
            right=right,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            max_clusters_store=max_clusters_store,
        )
        profile = {
            "schema_version": 1,
            "method": "typed_idea_graph_l2mo_v2_masked_from_task_cache",
            "run_id": run_dir.name,
            "task_id": task_id,
            "task_type": task_type,
            "task_brief": cache.get("task_brief"),
            "excluded_models": sorted([left, right]),
            "reference_models": reference_models,
            "total_models": total_models,
            "total_responses": total_responses,
            "clusters": clusters,
            "ranked_cliches": existing.get("ranked_cliches", []) if out_path.exists() and not overwrite else [],
            "checklist_first_item": existing.get("checklist_first_item", "") if out_path.exists() and not overwrite else "",
            "summary_status": "done" if out_path.exists() and _profile_is_summarized(out_path) and not overwrite else "pending",
            "updated_at": _now_iso(),
        }
        write_json(out_path, profile)
        created += 1
    return {"ok": True, "task_id": task_id, "task_type": task_type, "created": created, "skipped": skipped}


def _summarize_clusters(
    *,
    task_brief: str,
    clusters: list[dict[str, Any]],
    model_cfg: dict[str, Any],
    max_clusters: int,
    max_attempts: int,
) -> tuple[dict[str, Any], str | None, bool, bool]:
    materialization_clusters = select_materialization_clusters(clusters, max_clusters=max_clusters)
    payload_clusters = [_cluster_payload(cluster) for cluster in materialization_clusters]
    prompt = build_profile_summary_prompt(
        task_brief=task_brief,
        clusters=payload_clusters,
        max_clusters=max_clusters,
    )
    last_error: str | None = None
    for _ in range(max(1, max_attempts)):
        try:
            payload = chat_json(_thread_gateway(), model_cfg, prompt)
            payload = _normalize_summary(payload, task_brief, payload_clusters)
            assert_no_han(payload, context="l2mo checklist summary")
            if _valid_summary(payload):
                return payload, None, False, False
            last_error = "summary JSON failed validation"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:800]}"
            if _is_fatal_api_error_text(last_error):
                return {}, last_error, False, True
    fallback = _fallback_summary(task_brief, payload_clusters)
    return fallback, last_error, True, False


def summarize_profile_job(
    *,
    path: Path,
    model_cfg: dict[str, Any],
    max_clusters: int,
    max_attempts: int,
    overwrite: bool,
) -> dict[str, Any]:
    profile = read_json(path)
    if _profile_is_summarized(path) and not overwrite:
        return {"ok": True, "status": "skipped", "path": str(path), "fallback": False}
    clusters = profile.get("clusters") or []
    summary, error, fallback, fatal = _summarize_clusters(
        task_brief=str(profile.get("task_brief") or ""),
        clusters=clusters,
        model_cfg=model_cfg,
        max_clusters=max_clusters,
        max_attempts=max_attempts,
    )
    if fatal:
        return {"ok": False, "status": "fatal", "path": str(path), "fallback": False, "error": error}
    profile["ranked_cliches"] = summary.get("ranked_cliches", [])
    profile["checklist_first_item"] = str(summary.get("checklist_first_item") or "")
    profile["summary_status"] = "fallback" if fallback else "done"
    profile["summary_error"] = error
    profile["summary_model"] = model_cfg.get("name") or model_cfg.get("model_id")
    profile["summary_updated_at"] = _now_iso()
    write_json(path, profile)
    return {"ok": True, "status": "done", "path": str(path), "fallback": fallback, "error": error}


def _collect_profile_paths(run_dir: Path) -> list[Path]:
    return sorted((run_dir / "cliche_profiles_l2mo").glob("*/*/*.json"))


def main() -> None:
    parser = ArgumentParser(description="Materialize all L2MO novelty checklist profiles")
    parser.add_argument("--run-dir", default="final_complete_experiment_clean_data/tig_task_cache_full_v1")
    parser.add_argument("--models-config", default="final_complete_experiment_clean_data/config/models.yaml")
    parser.add_argument("--summary-model", default="deepseek-v4-flash-official")
    parser.add_argument("--derive-workers", type=int, default=32)
    parser.add_argument("--summary-workers", type=int, default=500)
    parser.add_argument("--summary-attempts", type=int, default=1)
    parser.add_argument("--max-outstanding", type=int, default=0)
    parser.add_argument("--max-summary-clusters", type=int, default=6)
    parser.add_argument("--max-clusters-store", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--gamma", type=float, default=0.20)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--derive-only", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    models_config_path = Path(args.models_config)
    cache_paths = sorted((run_dir / "cliche_profile_cache").glob("*/*.json"))
    if not cache_paths:
        raise FileNotFoundError(f"No task caches found under {run_dir / 'cliche_profile_cache'}")

    first_cache = read_json(cache_paths[0])
    model_count = len(_models_from_cache(first_cache))
    pairs_per_task = model_count * (model_count - 1) // 2
    expected_profiles = len(cache_paths) * pairs_per_task
    progress_path = run_dir / "progress_l2mo_full_materialization.json"
    error_path = run_dir / "errors_l2mo_full_materialization.jsonl"
    existing_profiles = _collect_profile_paths(run_dir)
    existing_summaries = sum(1 for path in existing_profiles if _profile_is_summarized(path))
    state = {
        "run_name": "l2mo_full_novelty_checklists",
        "started_at": _now_iso(),
        "current_stage": "dry_run" if args.dry_run else "starting",
        "tasks_total": len(cache_paths),
        "model_count": model_count,
        "pairs_per_task": pairs_per_task,
        "profiles_total": expected_profiles,
        "profiles_existing": len(existing_profiles),
        "summaries_existing": existing_summaries,
        "derive_tasks_done": 0,
        "profiles_derived": len(existing_profiles),
        "summaries_done": existing_summaries,
        "summary_fallbacks": 0,
        "summary_exceptions": 0,
        "derive_workers": args.derive_workers,
        "summary_workers": args.summary_workers,
        "summary_model": args.summary_model,
        "run_dir": str(run_dir),
    }
    _write_progress(progress_path, state)
    print(
        "[l2mo-full] "
        f"tasks={len(cache_paths)} models={model_count} pairs_per_task={pairs_per_task} "
        f"profiles={expected_profiles} existing_profiles={len(existing_profiles)} "
        f"existing_summaries={existing_summaries} summary_workers={args.summary_workers}"
    )
    if args.dry_run:
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return

    start = perf_counter()

    if not args.summary_only:
        state["current_stage"] = "derive_l2mo_clusters"
        _write_progress(progress_path, state)
        with tqdm(total=len(cache_paths), desc="L2MO derive clusters", unit="task") as pbar:
            with ThreadPoolExecutor(max_workers=max(1, args.derive_workers)) as ex:
                futures = [
                    ex.submit(
                        derive_task_profiles_job,
                        run_dir=run_dir,
                        cache_path=cache_path,
                        alpha=args.alpha,
                        beta=args.beta,
                        gamma=args.gamma,
                        max_clusters_store=args.max_clusters_store,
                        overwrite=args.overwrite,
                    )
                    for cache_path in cache_paths
                ]
                for idx, fut in enumerate(as_completed(futures), start=1):
                    try:
                        result = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        result = {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:1000]}"}
                    if not result.get("ok"):
                        _append_jsonl(error_path, {"stage": "derive", **result, "time": _now_iso()})
                    state["derive_tasks_done"] += 1
                    state["profiles_derived"] += int(result.get("created") or 0)
                    pbar.update(1)
                    if idx % 10 == 0 or idx == len(futures):
                        state["derive_elapsed_sec"] = round(perf_counter() - start, 2)
                        _write_progress(progress_path, state)
        state["profiles_existing"] = len(_collect_profile_paths(run_dir))
        _write_progress(progress_path, state)

    if args.derive_only:
        state["current_stage"] = "derive_only_done"
        state["elapsed_sec"] = round(perf_counter() - start, 2)
        _write_progress(progress_path, state)
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return

    summary_model_cfg = load_chat_model(models_config_path, args.summary_model)
    all_profiles = _collect_profile_paths(run_dir)
    pending = [path for path in all_profiles if args.overwrite or not _profile_is_summarized(path)]
    state["current_stage"] = "summarize_checklists"
    state["summaries_existing"] = len(all_profiles) - len(pending)
    state["summaries_done"] = len(all_profiles) - len(pending)
    _write_progress(progress_path, state)
    max_outstanding = args.max_outstanding or max(1, args.summary_workers * 2)
    with tqdm(total=len(all_profiles), initial=len(all_profiles) - len(pending), desc="L2MO summarize", unit="profile") as pbar:
        ex = ThreadPoolExecutor(max_workers=max(1, args.summary_workers))
        pending_iter = iter(pending)
        futures: set[Any] = set()
        submitted = 0
        completed = 0
        fatal_result: dict[str, Any] | None = None

        def submit_more() -> None:
            nonlocal submitted
            while len(futures) < max_outstanding:
                try:
                    path = next(pending_iter)
                except StopIteration:
                    return
                futures.add(
                    ex.submit(
                        summarize_profile_job,
                        path=path,
                        model_cfg=summary_model_cfg,
                        max_clusters=args.max_summary_clusters,
                        max_attempts=args.summary_attempts,
                        overwrite=args.overwrite,
                    )
                )
                submitted += 1

        submit_more()
        try:
            while futures:
                done_futures, futures = wait(futures, return_when=FIRST_COMPLETED)
                for fut in done_futures:
                    completed += 1
                    try:
                        result = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        error = f"{type(exc).__name__}: {str(exc)[:1000]}"
                        result = {
                            "ok": False,
                            "status": "fatal" if _is_fatal_api_error_text(error) else "exception",
                            "fallback": False,
                            "error": error,
                        }
                    if result.get("status") == "fatal" or _is_fatal_api_error_text(str(result.get("error") or "")):
                        fatal_result = result
                        _append_jsonl(error_path, {"stage": "summary", **result, "time": _now_iso()})
                        state["current_stage"] = "fatal_stopped"
                        state["fatal_error"] = result.get("error")
                        _write_progress(progress_path, state)
                        break
                    if not result.get("ok"):
                        state["summary_exceptions"] += 1
                        _append_jsonl(error_path, {"stage": "summary", **result, "time": _now_iso()})
                        continue
                    if result.get("fallback"):
                        state["summary_fallbacks"] += 1
                        _append_jsonl(error_path, {"stage": "summary", **result, "time": _now_iso()})
                    state["summaries_done"] += 1
                    pbar.update(1)
                if fatal_result:
                    break
                submit_more()
                if completed % 100 == 0 or submitted == completed:
                    elapsed = max(0.001, perf_counter() - start)
                    state["summary_rate_per_sec"] = round(completed / elapsed, 3)
                    _write_progress(progress_path, state)
        finally:
            if fatal_result:
                for fut in futures:
                    fut.cancel()
                ex.shutdown(wait=False, cancel_futures=True)
            else:
                ex.shutdown(wait=True)
        if fatal_result:
            print(json.dumps(state, indent=2, ensure_ascii=False))
            return

    state["current_stage"] = "done"
    state["elapsed_sec"] = round(perf_counter() - start, 2)
    state["profiles_existing"] = len(_collect_profile_paths(run_dir))
    state["summaries_done"] = sum(1 for path in _collect_profile_paths(run_dir) if _profile_is_summarized(path))
    _write_progress(progress_path, state)
    print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
