"""Lazy leave-two-models-out cliché profile construction."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import re
import threading
from typing import Any

from src.runner.cliche_profile.build import load_idea_samples
from src.runner.cliche_profile.canonicalize import canonicalize_atoms
from src.runner.cliche_profile.cluster import cluster_atoms
from src.runner.cliche_profile.common import load_chat_model, load_task_brief
from src.runner.cliche_profile.extract import extract_atoms_for_task
from src.runner.cliche_profile.graph import attach_embeddings, build_typed_graph
from src.runner.cliche_profile.rank import rank_clusters
from src.runner.cliche_profile.summarize import select_materialization_clusters, summarize_profile
from src.utils.english_only import assert_no_han
from src.utils.io import read_json, write_json


_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}


def profile_pair_key(left: str, right: str) -> str:
    safe = [re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-") for value in sorted((left, right))]
    return "__".join(safe)


def ensure_l2mo_profile(
    *,
    run_dir: Path,
    task_path: Path,
    models_config_path: Path,
    left: str,
    right: str,
    atom_model_name: str = "deepseek-v4-flash-openrouter",
    summary_model_name: str = "deepseek-v4-flash-openrouter",
    embedding_model_name: str | None = "text-embedding-3-large-openrouter",
    extract_workers: int = 8,
    similarity_threshold: float = 0.78,
    min_edge_weight: float = 0.20,
    alpha: float = 0.45,
    beta: float = 0.35,
    gamma: float = 0.20,
    overwrite: bool = False,
) -> Path:
    """Build and cache only the L2MO profile needed for one judged pair."""
    task = read_json(task_path)
    assert_no_han(task, context=f"L2MO task input {task_path}")
    task_type = str(task.get("task_type") or task_path.parent.name)
    task_id = str(task.get("task_id") or task_path.stem)
    output_path = run_dir / "cliche_profiles_l2mo" / task_type / task_id / f"{profile_pair_key(left, right)}.json"
    if output_path.exists() and not overwrite:
        return output_path

    cache_path = run_dir / "cliche_profile_cache" / task_type / f"{task_id}.json"
    with _path_lock(cache_path):
        cache = _build_task_cache(
            run_dir=run_dir,
            task_path=task_path,
            models_config_path=models_config_path,
            atom_model_name=atom_model_name,
            embedding_model_name=embedding_model_name,
            extract_workers=extract_workers,
            similarity_threshold=similarity_threshold,
            overwrite=overwrite,
        )

    with _path_lock(output_path):
        return _build_pair_profile(
            cache=cache,
            run_dir=run_dir,
            models_config_path=models_config_path,
            summary_model_name=summary_model_name,
            left=left,
            right=right,
            similarity_threshold=similarity_threshold,
            min_edge_weight=min_edge_weight,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            overwrite=overwrite,
        )


def ensure_l2mo_task_cache(
    *,
    run_dir: Path,
    task_path: Path,
    models_config_path: Path,
    atom_model_name: str = "deepseek-v4-flash-openrouter",
    embedding_model_name: str | None = "text-embedding-3-large-openrouter",
    extract_workers: int = 8,
    similarity_threshold: float = 0.78,
    overwrite: bool = False,
) -> Path:
    task = read_json(task_path)
    task_type = str(task.get("task_type") or task_path.parent.name)
    task_id = str(task.get("task_id") or task_path.stem)
    cache_path = run_dir / "cliche_profile_cache" / task_type / f"{task_id}.json"
    with _path_lock(cache_path):
        _build_task_cache(
            run_dir=run_dir,
            task_path=task_path,
            models_config_path=models_config_path,
            atom_model_name=atom_model_name,
            embedding_model_name=embedding_model_name,
            extract_workers=extract_workers,
            similarity_threshold=similarity_threshold,
            overwrite=overwrite,
        )
    return cache_path


def _path_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def _filter_atoms(canonical_atoms: list[dict[str, Any]], excluded_models: set[str]) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for atom in canonical_atoms:
        atom_copy = deepcopy(atom)
        provenance = [
            prov
            for prov in atom_copy.get("provenance", [])
            if str(prov.get("model_id") or "") not in excluded_models
        ]
        if provenance:
            atom_copy["provenance"] = provenance
            filtered.append(atom_copy)
    return filtered


def _filter_typed_edges(
    typed_edges: list[dict[str, Any]],
    *,
    retained_atom_ids: set[str],
    response_to_model: dict[str, str],
    excluded_models: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for edge in typed_edges:
        if str(edge.get("source") or "") not in retained_atom_ids:
            continue
        if str(edge.get("target") or "") not in retained_atom_ids:
            continue
        response_id = str(edge.get("response_id") or "")
        if response_to_model.get(response_id) in excluded_models:
            continue
        out.append(deepcopy(edge))
    return out


@lru_cache(maxsize=16)
def _load_embedding_vectors(path_str: str) -> dict[str, list[float]]:
    data = read_json(Path(path_str))
    vectors = data.get("vectors") or {}
    return {str(key): value for key, value in vectors.items() if isinstance(value, list)}


def _resolve_embedding_cache_path(cache: dict[str, Any], run_dir: Path) -> Path | None:
    raw_path = str(cache.get("embedding_cache_path") or "")
    candidates: list[Path] = []
    if raw_path:
        raw = Path(raw_path)
        candidates.append(raw)
        if not raw.is_absolute():
            candidates.append(run_dir / raw)
    task_type = str(cache.get("task_type") or "")
    task_id = str(cache.get("task_id") or "")
    if task_type and task_id:
        candidates.append(run_dir / "embedding_cache" / task_type / f"{task_id}.json")
    for path in candidates:
        if path.exists():
            return path
    return None


def _hydrate_embeddings(cache: dict[str, Any], run_dir: Path, atoms: list[dict[str, Any]]) -> None:
    if all(atom.get("embedding") for atom in atoms):
        return
    path = _resolve_embedding_cache_path(cache, run_dir)
    if path is None:
        return
    vectors = _load_embedding_vectors(str(path.resolve()))
    for atom in atoms:
        if atom.get("embedding"):
            continue
        key = str(atom.get("embedding_key") or f"{atom.get('type')}: {atom.get('label')}")
        vector = vectors.get(key)
        if vector is not None:
            atom["embedding"] = vector


def _build_task_cache(
    *,
    run_dir: Path,
    task_path: Path,
    models_config_path: Path,
    atom_model_name: str,
    embedding_model_name: str | None,
    extract_workers: int,
    similarity_threshold: float,
    overwrite: bool,
) -> dict[str, Any]:
    task = read_json(task_path)
    _, task_brief = load_task_brief(task)
    task_type = str(task.get("task_type") or task_path.parent.name)
    task_id = str(task.get("task_id") or task_path.stem)
    cache_path = run_dir / "cliche_profile_cache" / task_type / f"{task_id}.json"
    if cache_path.exists() and not overwrite:
        return read_json(cache_path)
    if not overwrite:
        legacy_matches = sorted((run_dir / "cliche_profile_cache").glob(f"*/{task_id}.json"))
        if legacy_matches:
            cache = read_json(legacy_matches[0])
            cache["task_type"] = task_type
            write_json(cache_path, cache)
            return cache

    samples = load_idea_samples(run_dir=run_dir, task_id=task_id)
    if not samples:
        raise ValueError(f"No idea samples for task_id={task_id}")
    atom_model = load_chat_model(models_config_path, atom_model_name)
    extracted_atoms, raw_typed_edges = extract_atoms_for_task(
        samples=samples,
        task_brief=task_brief,
        model_cfg=atom_model,
        max_workers=extract_workers,
    )
    canonical_atoms, _, typed_edges = canonicalize_atoms(
        atoms=extracted_atoms,
        typed_edges=raw_typed_edges,
        model_cfg=atom_model,
        use_llm=True,
        max_workers=max(8, extract_workers),
        canonical_chunk_size=35,
    )
    embedding_error = None
    try:
        attach_embeddings(
            canonical_atoms,
            models_config_path=models_config_path,
            embedding_model_name=embedding_model_name,
        )
    except Exception as exc:
        embedding_error = f"{type(exc).__name__}: {str(exc)[:500]}"
    cache = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "task_id": task_id,
        "task_type": task_type,
        "task_brief": task_brief,
        "similarity_threshold": similarity_threshold,
        "embedding_error": embedding_error,
        "samples": samples,
        "canonical_atoms": canonical_atoms,
        "typed_edges": typed_edges,
    }
    write_json(cache_path, cache)
    return cache


def _build_pair_profile(
    *,
    cache: dict[str, Any],
    run_dir: Path,
    models_config_path: Path,
    summary_model_name: str,
    left: str,
    right: str,
    similarity_threshold: float,
    min_edge_weight: float,
    alpha: float,
    beta: float,
    gamma: float,
    overwrite: bool,
) -> Path:
    task_type = str(cache["task_type"])
    task_id = str(cache["task_id"])
    output_path = run_dir / "cliche_profiles_l2mo" / task_type / task_id / f"{profile_pair_key(left, right)}.json"
    if output_path.exists() and not overwrite:
        return output_path
    if not overwrite:
        legacy_matches = sorted((run_dir / "cliche_profiles_l2mo").glob(f"*/{task_id}/{profile_pair_key(left, right)}.json"))
        legacy_matches = [path for path in legacy_matches if path != output_path]
        if legacy_matches:
            profile = read_json(legacy_matches[0])
            profile["task_type"] = task_type
            write_json(output_path, profile)
            return output_path

    excluded = {left, right}
    samples = [s for s in cache.get("samples", []) if str(s.get("model_id") or "") not in excluded]
    response_to_model = {str(s.get("response_id") or ""): str(s.get("model_id") or "") for s in samples}
    atoms = _filter_atoms(cache.get("canonical_atoms", []), excluded)
    _hydrate_embeddings(cache, run_dir, atoms)
    retained_atom_ids = {str(atom.get("id") or "") for atom in atoms}
    typed_edges = _filter_typed_edges(
        cache.get("typed_edges", []),
        retained_atom_ids=retained_atom_ids,
        response_to_model=response_to_model,
        excluded_models=excluded,
    )
    edges = build_typed_graph(atoms=atoms, typed_edges=typed_edges, similarity_threshold=similarity_threshold)
    clusters = cluster_atoms(atoms=atoms, edges=edges, min_edge_weight=min_edge_weight)
    total_models = len({str(sample.get("model_id") or "") for sample in samples if sample.get("model_id")})
    total_responses = len(samples)
    ranked_clusters = rank_clusters(
        clusters=clusters,
        atoms=atoms,
        edges=edges,
        total_models=total_models,
        total_responses=total_responses,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
    )
    summary_error = None
    try:
        summary_model = load_chat_model(models_config_path, summary_model_name)
        summary = summarize_profile(
            task_brief=str(cache.get("task_brief") or ""),
            clusters=ranked_clusters,
            model_cfg=summary_model,
        )
    except Exception as exc:
        summary_error = f"{type(exc).__name__}: {str(exc)[:500]}"
        fallback_items = []
        fallback_clusters = select_materialization_clusters(ranked_clusters, max_clusters=5)
        for idx, cluster in enumerate(fallback_clusters):
            examples = cluster.get("examples") if isinstance(cluster.get("examples"), list) else []
            label = str(cluster.get("label") or (examples[0] if examples else f"cluster {idx + 1}"))
            fallback_items.append(
                {
                    "rank": idx + 1,
                    "cliche": label,
                    "reason": "Automatically generated from recurring typed idea atoms.",
                    "avoidance_check": "The candidate should not merely repeat this recurring pattern without transformation.",
                }
            )
        summary = {
            "ranked_cliches": fallback_items,
            "checklist_first_item": fallback_items[0]["avoidance_check"] if fallback_items else "",
        }
    profile = {
        "schema_version": 1,
        "method": "typed_idea_graph_l2mo_v1",
        "run_id": run_dir.name,
        "task_id": task_id,
        "task_type": task_type,
        "task_brief": cache.get("task_brief"),
        "excluded_models": sorted(excluded),
        "reference_models": sorted({str(sample.get("model_id") or "") for sample in samples if sample.get("model_id")}),
        "total_models": total_models,
        "total_responses": total_responses,
        "clusters": ranked_clusters,
        "ranked_cliches": summary.get("ranked_cliches", []),
        "checklist_first_item": str(summary.get("checklist_first_item") or ""),
        "summary_error": summary_error,
    }
    assert_no_han(profile.get("ranked_cliches") or [], context=f"L2MO ranked_cliches {task_id}")
    assert_no_han(profile.get("checklist_first_item") or "", context=f"L2MO checklist_first_item {task_id}")
    write_json(output_path, profile)
    return output_path
