#!/usr/bin/env python3
"""Build full task-level Typed Idea Graph caches with global API queues.

This script intentionally separates the expensive API stages:
1. Global atom extraction over task/model/sample responses.
2. Task-level canonicalization, embedding, graph construction, and ranking.

It builds one task-level cache per task. Leave-two-models-out novelty profiles
can later be derived from these caches by provenance masking.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import sys
import threading
from time import perf_counter
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prompts.cliche_profile.idea_atoms import build_idea_atom_extraction_prompt  # noqa: E402
from src.clients.llm_gateway import LLMGateway  # noqa: E402
from src.runner.cliche_profile.canonicalize import canonicalize_atoms  # noqa: E402
from src.runner.cliche_profile.cluster import cluster_atoms  # noqa: E402
from src.runner.cliche_profile.common import chat_json, load_chat_model, load_task_brief  # noqa: E402
from src.runner.cliche_profile.extract import _fallback_atom_payload  # noqa: E402
from src.runner.cliche_profile.graph import attach_embeddings, build_typed_graph  # noqa: E402
from src.runner.cliche_profile.rank import rank_clusters  # noqa: E402
from src.runner.cliche_profile.schemas import ExtractedAtom, IdeaSample, TypedEdge  # noqa: E402
from src.utils.io import read_json, write_json  # noqa: E402


_gateway_local = threading.local()
_state_lock = threading.Lock()


def _thread_gateway() -> LLMGateway:
    gw = getattr(_gateway_local, "gw", None)
    if gw is None:
        gw = LLMGateway()
        _gateway_local.gw = gw
    return gw


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sample_response_id(sample: dict[str, Any], task_id: str, model_id: str, sample_index: int) -> str:
    return str(sample.get("response_id") or f"{model_id}:{task_id}:{sample_index:03d}")


def _task_type_from_path(path: Path) -> str:
    return path.parent.name


def discover_tasks(clean_root: Path) -> list[dict[str, Any]]:
    runs_root = clean_root / "data" / "runs"
    task_records: dict[str, dict[str, Any]] = {}
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        task_root = run_dir / "tasks_with_checklists"
        if not task_root.exists():
            task_root = run_dir / "tasks"
        for task_path in sorted(task_root.glob("*/*.json")):
            if task_path.name == "summary.json":
                continue
            task = read_json(task_path)
            task_id = str(task.get("task_id") or task_path.stem)
            task_type = str(task.get("task_type") or _task_type_from_path(task_path))
            task_records[task_id] = {
                "task_id": task_id,
                "task_type": task_type,
                "task_path": str(task_path),
                "run_dir": str(run_dir),
            }
    return sorted(task_records.values(), key=lambda x: x["task_id"])


def load_idea_samples_from_run(run_dir: Path, task_id: str) -> list[IdeaSample]:
    samples: list[IdeaSample] = []
    samples_root = run_dir / "idea_samples"
    for model_dir in sorted(p for p in samples_root.iterdir() if p.is_dir()):
        task_dir = model_dir / task_id
        if not task_dir.exists():
            continue
        for sample_path in sorted(task_dir.glob("sample_*.json")):
            data = read_json(sample_path)
            model_id = str(data.get("model_id") or model_dir.name)
            sample_index = int(data.get("sample_index") or 0)
            response_id = _sample_response_id(data, task_id, model_id, sample_index)
            samples.append(
                {
                    "response_id": response_id,
                    "run_id": str(data.get("run_id") or run_dir.name),
                    "task_id": task_id,
                    "task_type": str(data.get("task_type") or ""),
                    "model_id": model_id,
                    "sample_index": sample_index,
                    "core_idea": str(data.get("core_idea") or ""),
                    "visual_description": str(data.get("visual_description") or ""),
                }
            )
    return [sample for sample in samples if sample.get("core_idea")]


def atom_cache_path(output_root: Path, sample: IdeaSample) -> Path:
    return (
        output_root
        / "atom_samples"
        / str(sample["task_type"])
        / str(sample["task_id"])
        / str(sample["model_id"])
        / f"sample_{int(sample['sample_index']):03d}.json"
    )


def task_cache_path(output_root: Path, task_type: str, task_id: str) -> Path:
    return output_root / "cliche_profile_cache" / task_type / f"{task_id}.json"


def _parse_atom_payload(
    *,
    payload: dict[str, Any],
    sample: IdeaSample,
) -> tuple[list[ExtractedAtom], list[TypedEdge]]:
    response_id = str(sample["response_id"])
    atoms: list[ExtractedAtom] = []
    local_to_global: dict[str, str] = {}
    for idx, atom in enumerate(payload.get("atoms") or []):
        atom_type = str(atom.get("type") or "").strip().lower()
        if atom_type not in {"concept", "motif", "mechanism", "purpose", "audience"}:
            continue
        text = str(atom.get("text") or "").strip()
        if not text:
            continue
        local_id = str(atom.get("id") or f"a{idx + 1}")
        global_id = f"{response_id}:{local_id}"
        local_to_global[local_id] = global_id
        atoms.append(
            {
                "id": global_id,
                "type": atom_type,
                "text": text,
                "canonical_hint": str(atom.get("canonical_hint") or text).strip(),
                "response_id": response_id,
                "model_id": sample.get("model_id", ""),
                "sample_index": int(sample.get("sample_index", 0)),
            }
        )

    edges: list[TypedEdge] = []
    for edge in payload.get("typed_edges") or []:
        source = local_to_global.get(str(edge.get("source") or ""))
        target = local_to_global.get(str(edge.get("target") or ""))
        if not source or not target or source == target:
            continue
        edges.append(
            {
                "source": source,
                "target": target,
                "relation": str(edge.get("relation") or "related_to").strip() or "related_to",
                "response_id": response_id,
                "weight": 1.0,
            }
        )
    return atoms, edges


def extract_atom_job(
    *,
    output_root: Path,
    sample: IdeaSample,
    task_brief: str,
    model_cfg: dict[str, Any],
    overwrite: bool,
    use_fallback_atoms: bool = False,
) -> dict[str, Any]:
    out_path = atom_cache_path(output_root, sample)
    if out_path.exists() and not overwrite:
        data = read_json(out_path)
        if data.get("ok", True):
            return {"status": "skipped", "ok": True, "path": str(out_path)}

    prompt = build_idea_atom_extraction_prompt(task_brief, str(sample.get("core_idea") or ""))
    ok = True
    error = None
    try:
        payload = chat_json(_thread_gateway(), model_cfg, prompt)
    except Exception as exc:
        ok = False
        error = f"{type(exc).__name__}: {str(exc)[:800]}"
        payload = _fallback_atom_payload(str(sample.get("core_idea") or "")) if use_fallback_atoms else {"atoms": [], "typed_edges": []}

    atoms, edges = _parse_atom_payload(payload=payload, sample=sample)
    record = {
        "schema_version": 1,
        "ok": ok,
        "error": error,
        "task_id": sample.get("task_id"),
        "task_type": sample.get("task_type"),
        "model_id": sample.get("model_id"),
        "sample_index": sample.get("sample_index"),
        "response_id": sample.get("response_id"),
        "atoms": atoms,
        "typed_edges": edges,
        "source_core_idea_chars": len(str(sample.get("core_idea") or "")),
        "updated_at": _now_iso(),
    }
    write_json(out_path, record)
    return {"status": "done", "ok": ok, "path": str(out_path), "error": error}


def load_atom_records(output_root: Path, samples: list[IdeaSample]) -> tuple[list[ExtractedAtom], list[TypedEdge], list[dict[str, Any]]]:
    atoms: list[ExtractedAtom] = []
    edges: list[TypedEdge] = []
    records: list[dict[str, Any]] = []
    for sample in samples:
        path = atom_cache_path(output_root, sample)
        if not path.exists():
            records.append(
                {
                    "ok": False,
                    "error": "missing atom extraction record",
                    "path": str(path),
                    "task_id": sample.get("task_id"),
                    "model_id": sample.get("model_id"),
                    "sample_index": sample.get("sample_index"),
                }
            )
            continue
        data = read_json(path)
        records.append(data)
        if not data.get("ok", True):
            continue
        atoms.extend(data.get("atoms") or [])
        edges.extend(data.get("typed_edges") or [])
    return atoms, edges, records


def build_task_cache_job(
    *,
    output_root: Path,
    task_record: dict[str, Any],
    models_config_path: Path,
    atom_model_cfg: dict[str, Any],
    embedding_model_name: str,
    canonical_workers_per_task: int,
    canonical_chunk_size: int,
    use_llm_canonicalization: bool,
    embedding_batch_size: int,
    similarity_threshold: float,
    min_edge_weight: float,
    alpha: float,
    beta: float,
    gamma: float,
    overwrite: bool,
) -> dict[str, Any]:
    task_id = str(task_record["task_id"])
    task_type = str(task_record["task_type"])
    out_path = task_cache_path(output_root, task_type, task_id)
    if out_path.exists() and not overwrite:
        return {"status": "skipped", "ok": True, "path": str(out_path)}

    task_path = Path(str(task_record["task_path"]))
    run_dir = Path(str(task_record["run_dir"]))
    task = read_json(task_path)
    _, task_brief = load_task_brief(task)
    samples = load_idea_samples_from_run(run_dir, task_id)
    if not samples:
        raise ValueError(f"No samples for task {task_id}")
    atoms, raw_typed_edges, atom_records = load_atom_records(output_root, samples)
    failed_atom_extractions = [r for r in atom_records if not r.get("ok", True)]
    if failed_atom_extractions:
        return {
            "status": "blocked",
            "ok": False,
            "path": str(out_path),
            "error": "task cache requires all atom extractions to be ok",
            "atom_failures": len(failed_atom_extractions),
            "samples": len(samples),
        }

    canonical_atoms, _, typed_edges = canonicalize_atoms(
        atoms=atoms,
        typed_edges=raw_typed_edges,
        model_cfg=atom_model_cfg,
        use_llm=use_llm_canonicalization,
        max_workers=canonical_workers_per_task,
        canonical_chunk_size=canonical_chunk_size,
    )
    embedding_error = None
    try:
        attach_embeddings(
            canonical_atoms,
            models_config_path=models_config_path,
            embedding_model_name=embedding_model_name,
            batch_size=embedding_batch_size,
        )
    except Exception as exc:
        embedding_error = f"{type(exc).__name__}: {str(exc)[:800]}"

    edges = build_typed_graph(
        atoms=canonical_atoms,
        typed_edges=typed_edges,
        similarity_threshold=similarity_threshold,
    )
    clusters = cluster_atoms(atoms=canonical_atoms, edges=edges, min_edge_weight=min_edge_weight)
    total_models = len({str(sample.get("model_id") or "") for sample in samples if sample.get("model_id")})
    total_responses = len(samples)
    ranked_clusters = rank_clusters(
        clusters=clusters,
        atoms=canonical_atoms,
        edges=edges,
        total_models=total_models,
        total_responses=total_responses,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    cache = {
        "schema_version": 1,
        "method": "typed_idea_graph_task_cache_v2_global",
        "run_id": "final_complete_experiment_clean_data",
        "source_run_dir": str(run_dir),
        "task_id": task_id,
        "task_type": task_type,
        "task_brief": task_brief,
        "similarity_threshold": similarity_threshold,
        "samples": samples,
        "atom_extraction_failures": len(failed_atom_extractions),
        "embedding_error": embedding_error,
        "canonical_atoms": canonical_atoms,
        "typed_edges": typed_edges,
        "edges": edges,
        "clusters": clusters,
        "ranked_clusters": ranked_clusters,
        "total_models": total_models,
        "total_responses": total_responses,
        "updated_at": _now_iso(),
    }
    write_json(out_path, cache)
    return {
        "status": "done",
        "ok": embedding_error is None,
        "path": str(out_path),
        "atom_failures": len(failed_atom_extractions),
        "embedding_error": embedding_error,
        "canonical_atoms": len(canonical_atoms),
    }


def write_progress(path: Path, state: dict[str, Any]) -> None:
    with _state_lock:
        state["last_update_at"] = _now_iso()
        write_json(path, state)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _state_lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = ArgumentParser(description="Build full task-level TIG caches with global queues")
    parser.add_argument("--clean-root", default="final_complete_experiment_clean_data")
    parser.add_argument("--output-root", default="final_complete_experiment_clean_data/tig_task_cache_full_v1")
    parser.add_argument("--models-config", default="final_complete_experiment_clean_data/config/models.yaml")
    parser.add_argument("--atom-model", default="deepseek-v4-flash-official")
    parser.add_argument("--embedding-model", default="qwen3-embedding-8b-openrouter")
    parser.add_argument("--deepseek-workers", type=int, default=2000)
    parser.add_argument("--task-workers", type=int, default=250)
    parser.add_argument("--canonical-workers-per-task", type=int, default=8)
    parser.add_argument("--canonical-chunk-size", type=int, default=35)
    parser.add_argument("--no-llm-canonicalization", action="store_true")
    parser.add_argument("--embedding-batch-size", type=int, default=256)
    parser.add_argument("--use-fallback-atoms", action="store_true")
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--task-cache-only", action="store_true")
    parser.add_argument("--similarity-threshold", type=float, default=0.78)
    parser.add_argument("--min-edge-weight", type=float, default=0.20)
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--gamma", type=float, default=0.20)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    clean_root = Path(args.clean_root)
    output_root = Path(args.output_root)
    progress_path = output_root / "progress_state.json"
    error_path = output_root / "errors.jsonl"
    models_config_path = Path(args.models_config)

    task_records = discover_tasks(clean_root)
    jobs: list[tuple[dict[str, Any], IdeaSample, str]] = []
    for task_record in task_records:
        task = read_json(Path(str(task_record["task_path"])))
        _, task_brief = load_task_brief(task)
        samples = load_idea_samples_from_run(Path(str(task_record["run_dir"])), str(task_record["task_id"]))
        for sample in samples:
            sample["task_type"] = str(task_record["task_type"])
            jobs.append((task_record, sample, task_brief))

    expected_samples_per_task = defaultdict(int)
    for _, sample, _ in jobs:
        expected_samples_per_task[str(sample["task_id"])] += 1

    total_extraction = len(jobs)
    total_task_cache = len(task_records)
    state = {
        "run_name": "tig_task_cache_full_v1",
        "started_at": _now_iso(),
        "current_stage": "dry_run" if args.dry_run else "starting",
        "tasks": total_task_cache,
        "atom_extraction_total": total_extraction,
        "atom_extraction_done": 0,
        "atom_extraction_failed": 0,
        "task_cache_total": total_task_cache,
        "task_cache_done": 0,
        "task_cache_failed": 0,
        "deepseek_workers": args.deepseek_workers,
        "task_workers": args.task_workers,
        "canonical_workers_per_task": args.canonical_workers_per_task,
        "embedding_batch_size": args.embedding_batch_size,
        "output_root": str(output_root),
    }
    write_progress(progress_path, state)

    print(
        "[tig-full] "
        f"tasks={total_task_cache} atom_jobs={total_extraction} "
        f"deepseek_workers={args.deepseek_workers} task_workers={args.task_workers} "
        f"canonical_workers_per_task={args.canonical_workers_per_task} "
        f"embedding_batch_size={args.embedding_batch_size}"
    )
    if args.dry_run:
        return

    atom_model_cfg = load_chat_model(models_config_path, args.atom_model)
    start = perf_counter()

    existing_ok = 0
    extraction_todo: list[tuple[dict[str, Any], IdeaSample, str]] = []
    for task_record, sample, task_brief in jobs:
        path = atom_cache_path(output_root, sample)
        if path.exists() and not args.overwrite:
            try:
                data = read_json(path)
            except Exception:
                data = {"ok": False}
            if data.get("ok", True):
                existing_ok += 1
                continue
        extraction_todo.append((task_record, sample, task_brief))
    state["current_stage"] = "atom_extraction"
    state["atom_extraction_done"] = existing_ok
    write_progress(progress_path, state)

    if not args.task_cache_only:
        with tqdm(total=total_extraction, initial=existing_ok, desc="TOTAL atom extraction", unit="sample") as pbar:
            workers = max(1, int(args.deepseek_workers))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = [
                    ex.submit(
                        extract_atom_job,
                        output_root=output_root,
                        sample=sample,
                        task_brief=task_brief,
                        model_cfg=atom_model_cfg,
                        overwrite=args.overwrite,
                        use_fallback_atoms=args.use_fallback_atoms,
                    )
                    for _, sample, task_brief in extraction_todo
                ]
                for idx, fut in enumerate(as_completed(futures), start=1):
                    try:
                        result = fut.result()
                    except Exception as exc:
                        result = {"status": "exception", "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:1000]}"}
                    if not result.get("ok", True):
                        state["atom_extraction_failed"] += 1
                        append_jsonl(error_path, {"stage": "atom_extraction", **result, "time": _now_iso()})
                    state["atom_extraction_done"] += 1
                    pbar.update(1)
                    if idx % 25 == 0 or idx == len(futures):
                        elapsed = max(0.001, perf_counter() - start)
                        state["atom_extraction_rate_per_sec"] = round((state["atom_extraction_done"] - existing_ok) / elapsed, 3)
                        write_progress(progress_path, state)

    if args.extract_only:
        state["current_stage"] = "extract_only_done"
        state["elapsed_sec"] = round(perf_counter() - start, 2)
        write_progress(progress_path, state)
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return

    state["current_stage"] = "task_cache_build"
    write_progress(progress_path, state)
    cache_todo = []
    existing_task_caches = 0
    for task_record in task_records:
        path = task_cache_path(output_root, str(task_record["task_type"]), str(task_record["task_id"]))
        if path.exists() and not args.overwrite:
            existing_task_caches += 1
        else:
            cache_todo.append(task_record)
    state["task_cache_done"] = existing_task_caches
    write_progress(progress_path, state)

    cache_start = perf_counter()
    with tqdm(total=total_task_cache, initial=existing_task_caches, desc="TOTAL task TIG caches", unit="task") as pbar:
        workers = max(1, int(args.task_workers))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [
                ex.submit(
                    build_task_cache_job,
                    output_root=output_root,
                    task_record=task_record,
                    models_config_path=models_config_path,
                    atom_model_cfg=atom_model_cfg,
                    embedding_model_name=args.embedding_model,
                    canonical_workers_per_task=args.canonical_workers_per_task,
                    canonical_chunk_size=args.canonical_chunk_size,
                    use_llm_canonicalization=not args.no_llm_canonicalization,
                    embedding_batch_size=args.embedding_batch_size,
                    similarity_threshold=args.similarity_threshold,
                    min_edge_weight=args.min_edge_weight,
                    alpha=args.alpha,
                    beta=args.beta,
                    gamma=args.gamma,
                    overwrite=args.overwrite,
                )
                for task_record in cache_todo
            ]
            for idx, fut in enumerate(as_completed(futures), start=1):
                try:
                    result = fut.result()
                except Exception as exc:
                    result = {"status": "exception", "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:1000]}"}
                if not result.get("ok", True):
                    state["task_cache_failed"] += 1
                    append_jsonl(error_path, {"stage": "task_cache", **result, "time": _now_iso()})
                state["task_cache_done"] += 1
                pbar.update(1)
                if idx % 5 == 0 or idx == len(futures):
                    elapsed = max(0.001, perf_counter() - cache_start)
                    state["task_cache_rate_per_sec"] = round((state["task_cache_done"] - existing_task_caches) / elapsed, 3)
                    write_progress(progress_path, state)

    state["current_stage"] = "done"
    state["elapsed_sec"] = round(perf_counter() - start, 2)
    write_progress(progress_path, state)
    print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
