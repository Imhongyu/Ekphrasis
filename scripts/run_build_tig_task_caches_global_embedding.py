#!/usr/bin/env python3
"""Build task-level TIG caches with a global embedding queue.

This runner assumes atom extraction has already been completed by
run_build_tig_task_caches_global.py. It avoids per-task embedding long tails by
splitting the pipeline into three resumable stages:
1. Local canonicalization for each task.
2. Global embedding jobs, one compact task/chunk at a time.
3. Local graph, cluster, and rank construction from cached embeddings.
"""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import json
import sys
import threading
import time
from time import perf_counter
from typing import Any

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_build_tig_task_caches_global import (  # noqa: E402
    discover_tasks,
    load_atom_records,
    load_idea_samples_from_run,
    task_cache_path,
)
from src.clients.embeddings import embed_texts  # noqa: E402
from src.runner.cliche_profile.canonicalize import canonicalize_atoms  # noqa: E402
from src.runner.cliche_profile.cluster import cluster_atoms  # noqa: E402
from src.runner.cliche_profile.common import load_task_brief  # noqa: E402
from src.runner.cliche_profile.graph import build_typed_graph  # noqa: E402
from src.runner.cliche_profile.rank import rank_clusters  # noqa: E402
from src.utils.io import read_json, write_json  # noqa: E402


_LOCK = threading.Lock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compact_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_progress(path: Path, state: dict[str, Any]) -> None:
    with _LOCK:
        state["last_update_at"] = _now_iso()
        write_json(path, state)


def _canonical_path(output_root: Path, task_type: str, task_id: str) -> Path:
    return output_root / "canonical_task_atoms" / task_type / f"{task_id}.json"


def _embedding_path(output_root: Path, task_type: str, task_id: str) -> Path:
    return output_root / "embedding_cache" / task_type / f"{task_id}.json"


def _label_key(atom: dict[str, Any]) -> str:
    return f"{atom.get('type')}: {atom.get('label')}"


def _load_compact_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def canonicalize_task_job(
    *,
    output_root: Path,
    task_record: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    task_id = str(task_record["task_id"])
    task_type = str(task_record["task_type"])
    out_path = _canonical_path(output_root, task_type, task_id)
    if out_path.exists() and not overwrite:
        data = read_json(out_path)
        return {
            "status": "skipped",
            "ok": True,
            "path": str(out_path),
            "label_count": len(data.get("labels") or []),
        }

    task = read_json(Path(str(task_record["task_path"])))
    _, task_brief = load_task_brief(task)
    run_dir = Path(str(task_record["run_dir"]))
    samples = load_idea_samples_from_run(run_dir, task_id)
    for sample in samples:
        sample["task_type"] = task_type
    atoms, raw_typed_edges, atom_records = load_atom_records(output_root, samples)
    failed_records = [record for record in atom_records if not record.get("ok", True)]
    if failed_records:
        return {
            "status": "blocked",
            "ok": False,
            "task_id": task_id,
            "task_type": task_type,
            "error": "atom extraction records are missing or failed",
            "failed_records": len(failed_records),
        }

    canonical_atoms, _, typed_edges = canonicalize_atoms(
        atoms=atoms,
        typed_edges=raw_typed_edges,
        model_cfg={},
        use_llm=False,
        max_workers=1,
        canonical_chunk_size=1000000,
    )
    labels = sorted({_label_key(atom) for atom in canonical_atoms if atom.get("label")})
    record = {
        "schema_version": 1,
        "method": "local_canonicalization_for_global_embedding_v1",
        "run_id": "final_complete_experiment_clean_data",
        "source_run_dir": str(run_dir),
        "task_id": task_id,
        "task_type": task_type,
        "task_brief": task_brief,
        "samples": samples,
        "canonical_atoms": canonical_atoms,
        "typed_edges": typed_edges,
        "labels": labels,
        "total_models": len({str(sample.get("model_id") or "") for sample in samples if sample.get("model_id")}),
        "total_responses": len(samples),
        "updated_at": _now_iso(),
    }
    write_json(out_path, record)
    return {"status": "done", "ok": True, "path": str(out_path), "label_count": len(labels)}


def embed_task_job(
    *,
    output_root: Path,
    task_record: dict[str, Any],
    models_config_path: Path,
    embedding_model_name: str,
    batch_size: int,
    max_attempts: int,
    overwrite: bool,
) -> dict[str, Any]:
    task_id = str(task_record["task_id"])
    task_type = str(task_record["task_type"])
    canonical_path = _canonical_path(output_root, task_type, task_id)
    out_path = _embedding_path(output_root, task_type, task_id)
    canonical = read_json(canonical_path)
    labels = list(canonical.get("labels") or [])
    if out_path.exists() and not overwrite:
        existing = _load_compact_json(out_path)
        vectors = existing.get("vectors") or {}
        if all(label in vectors for label in labels):
            return {
                "status": "skipped",
                "ok": True,
                "path": str(out_path),
                "label_count": len(labels),
            }

    vectors: dict[str, list[float]] = {}
    for start in range(0, len(labels), max(1, batch_size)):
        chunk = labels[start : start + max(1, batch_size)]
        last_error = None
        for attempt in range(max(1, max_attempts)):
            try:
                embedded = embed_texts(
                    chunk,
                    models_config_path=models_config_path,
                    model_name=embedding_model_name,
                )
                vectors.update({label: vector for label, vector in zip(chunk, embedded)})
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {str(exc)[:800]}"
                if attempt + 1 < max_attempts:
                    time.sleep(min(20.0, 1.5 * (attempt + 1)))
        if last_error:
            return {
                "status": "failed",
                "ok": False,
                "task_id": task_id,
                "task_type": task_type,
                "path": str(out_path),
                "error": last_error,
                "completed_labels": len(vectors),
                "label_count": len(labels),
            }

    _compact_write_json(
        out_path,
        {
            "schema_version": 1,
            "task_id": task_id,
            "task_type": task_type,
            "embedding_model": embedding_model_name,
            "label_count": len(labels),
            "vectors": vectors,
            "updated_at": _now_iso(),
        },
    )
    return {"status": "done", "ok": True, "path": str(out_path), "label_count": len(labels)}


def build_graph_job(
    *,
    output_root: Path,
    task_record: dict[str, Any],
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

    canonical_path = _canonical_path(output_root, task_type, task_id)
    embedding_path = _embedding_path(output_root, task_type, task_id)
    canonical = read_json(canonical_path)
    embedding_cache = _load_compact_json(embedding_path)
    vectors = embedding_cache.get("vectors") or {}
    atoms = canonical.get("canonical_atoms") or []
    missing = []
    for atom in atoms:
        key = _label_key(atom)
        vector = vectors.get(key)
        if vector is None:
            missing.append(key)
        else:
            atom["embedding"] = vector
    if missing:
        return {
            "status": "blocked",
            "ok": False,
            "task_id": task_id,
            "task_type": task_type,
            "error": "embedding vectors missing",
            "missing": len(missing),
        }

    typed_edges = canonical.get("typed_edges") or []
    edges = build_typed_graph(
        atoms=atoms,
        typed_edges=typed_edges,
        similarity_threshold=similarity_threshold,
    )
    clusters = cluster_atoms(atoms=atoms, edges=edges, min_edge_weight=min_edge_weight)
    ranked_clusters = rank_clusters(
        clusters=clusters,
        atoms=atoms,
        edges=edges,
        total_models=int(canonical.get("total_models") or 0),
        total_responses=int(canonical.get("total_responses") or 0),
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    atoms_without_embeddings = []
    for atom in atoms:
        item = {key: value for key, value in atom.items() if key != "embedding"}
        item["embedding_key"] = _label_key(atom)
        atoms_without_embeddings.append(item)
    cache = {
        "schema_version": 1,
        "method": "typed_idea_graph_task_cache_v3_global_embedding",
        "run_id": "final_complete_experiment_clean_data",
        "source_run_dir": canonical.get("source_run_dir"),
        "task_id": task_id,
        "task_type": task_type,
        "task_brief": canonical.get("task_brief"),
        "similarity_threshold": similarity_threshold,
        "embedding_model": embedding_cache.get("embedding_model"),
        "embedding_cache_path": str(embedding_path),
        "samples": canonical.get("samples") or [],
        "atom_extraction_failures": 0,
        "embedding_error": None,
        "canonical_atoms": atoms_without_embeddings,
        "typed_edges": typed_edges,
        "edges": edges,
        "clusters": clusters,
        "ranked_clusters": ranked_clusters,
        "total_models": canonical.get("total_models"),
        "total_responses": canonical.get("total_responses"),
        "updated_at": _now_iso(),
    }
    write_json(out_path, cache)
    return {
        "status": "done",
        "ok": True,
        "path": str(out_path),
        "canonical_atoms": len(atoms_without_embeddings),
        "edges": len(edges),
        "clusters": len(clusters),
    }


def _existing_ok_count(paths: list[Path]) -> int:
    return sum(1 for path in paths if path.exists())


def main() -> None:
    parser = ArgumentParser(description="Build TIG task caches with global embedding queue")
    parser.add_argument("--clean-root", default="final_complete_experiment_clean_data")
    parser.add_argument("--output-root", default="final_complete_experiment_clean_data/tig_task_cache_full_v1")
    parser.add_argument("--models-config", default="final_complete_experiment_clean_data/config/models.yaml")
    parser.add_argument("--embedding-model", default="qwen3-embedding-8b-openrouter")
    parser.add_argument("--canonical-workers", type=int, default=80)
    parser.add_argument("--embedding-workers", type=int, default=80)
    parser.add_argument("--graph-workers", type=int, default=80)
    parser.add_argument("--embedding-batch-size", type=int, default=256)
    parser.add_argument("--embedding-attempts", type=int, default=2)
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
    models_config_path = Path(args.models_config)
    progress_path = output_root / "progress_state_global_embedding.json"
    errors_path = output_root / "errors_global_embedding.jsonl"
    task_records = discover_tasks(clean_root)
    total_tasks = len(task_records)
    canonical_paths = [_canonical_path(output_root, str(t["task_type"]), str(t["task_id"])) for t in task_records]
    embedding_paths = [_embedding_path(output_root, str(t["task_type"]), str(t["task_id"])) for t in task_records]
    graph_paths = [task_cache_path(output_root, str(t["task_type"]), str(t["task_id"])) for t in task_records]
    state = {
        "run_name": "tig_task_cache_full_v1_global_embedding",
        "started_at": _now_iso(),
        "current_stage": "dry_run" if args.dry_run else "starting",
        "tasks_total": total_tasks,
        "canonical_done": _existing_ok_count(canonical_paths),
        "embedding_done": _existing_ok_count(embedding_paths),
        "graph_done": _existing_ok_count(graph_paths),
        "canonical_failed": 0,
        "embedding_failed": 0,
        "graph_failed": 0,
        "canonical_workers": args.canonical_workers,
        "embedding_workers": args.embedding_workers,
        "graph_workers": args.graph_workers,
        "embedding_batch_size": args.embedding_batch_size,
        "output_root": str(output_root),
    }
    _write_progress(progress_path, state)
    print(
        "[tig-global-embedding] "
        f"tasks={total_tasks} canonical_workers={args.canonical_workers} "
        f"embedding_workers={args.embedding_workers} graph_workers={args.graph_workers} "
        f"embedding_batch_size={args.embedding_batch_size}"
    )
    if args.dry_run:
        print(json.dumps(state, indent=2, ensure_ascii=False))
        return

    start_time = perf_counter()

    canonical_todo = [
        task for task, path in zip(task_records, canonical_paths)
        if args.overwrite or not path.exists()
    ]
    state["current_stage"] = "canonicalize"
    _write_progress(progress_path, state)
    with tqdm(total=total_tasks, initial=total_tasks - len(canonical_todo), desc="TIG canonicalize", unit="task") as pbar:
        with ThreadPoolExecutor(max_workers=max(1, args.canonical_workers)) as ex:
            futures = [
                ex.submit(canonicalize_task_job, output_root=output_root, task_record=task, overwrite=args.overwrite)
                for task in canonical_todo
            ]
            for idx, fut in enumerate(as_completed(futures), start=1):
                result = fut.result()
                if not result.get("ok", True):
                    state["canonical_failed"] += 1
                    _append_jsonl(errors_path, {"stage": "canonicalize", **result, "time": _now_iso()})
                state["canonical_done"] += 1
                pbar.update(1)
                if idx % 10 == 0 or idx == len(futures):
                    _write_progress(progress_path, state)

    embedding_todo = [
        task for task, path in zip(task_records, embedding_paths)
        if args.overwrite or not path.exists()
    ]
    state["current_stage"] = "embedding"
    _write_progress(progress_path, state)
    with tqdm(total=total_tasks, initial=total_tasks - len(embedding_todo), desc="TIG embeddings", unit="task") as pbar:
        with ThreadPoolExecutor(max_workers=max(1, args.embedding_workers)) as ex:
            futures = [
                ex.submit(
                    embed_task_job,
                    output_root=output_root,
                    task_record=task,
                    models_config_path=models_config_path,
                    embedding_model_name=args.embedding_model,
                    batch_size=args.embedding_batch_size,
                    max_attempts=args.embedding_attempts,
                    overwrite=args.overwrite,
                )
                for task in embedding_todo
            ]
            for idx, fut in enumerate(as_completed(futures), start=1):
                result = fut.result()
                if not result.get("ok", True):
                    state["embedding_failed"] += 1
                    _append_jsonl(errors_path, {"stage": "embedding", **result, "time": _now_iso()})
                state["embedding_done"] += 1
                pbar.update(1)
                if idx % 5 == 0 or idx == len(futures):
                    _write_progress(progress_path, state)

    graph_todo = [
        task for task, path in zip(task_records, graph_paths)
        if args.overwrite or not path.exists()
    ]
    state["current_stage"] = "graph_build"
    _write_progress(progress_path, state)
    with tqdm(total=total_tasks, initial=total_tasks - len(graph_todo), desc="TIG graph build", unit="task") as pbar:
        with ThreadPoolExecutor(max_workers=max(1, args.graph_workers)) as ex:
            futures = [
                ex.submit(
                    build_graph_job,
                    output_root=output_root,
                    task_record=task,
                    similarity_threshold=args.similarity_threshold,
                    min_edge_weight=args.min_edge_weight,
                    alpha=args.alpha,
                    beta=args.beta,
                    gamma=args.gamma,
                    overwrite=args.overwrite,
                )
                for task in graph_todo
            ]
            for idx, fut in enumerate(as_completed(futures), start=1):
                result = fut.result()
                if not result.get("ok", True):
                    state["graph_failed"] += 1
                    _append_jsonl(errors_path, {"stage": "graph_build", **result, "time": _now_iso()})
                state["graph_done"] += 1
                pbar.update(1)
                if idx % 10 == 0 or idx == len(futures):
                    _write_progress(progress_path, state)

    state["current_stage"] = "done"
    state["elapsed_sec"] = round(perf_counter() - start_time, 2)
    _write_progress(progress_path, state)
    print(json.dumps(state, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
