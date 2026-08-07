"""End-to-end task-level cliché profile builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.runner.cliche_profile.canonicalize import canonicalize_atoms
from src.runner.cliche_profile.cluster import cluster_atoms
from src.runner.cliche_profile.common import load_chat_model, load_task_brief
from src.runner.cliche_profile.extract import extract_atoms_for_task
from src.runner.cliche_profile.graph import attach_embeddings, build_typed_graph
from src.runner.cliche_profile.rank import rank_clusters
from src.runner.cliche_profile.schemas import ClicheProfile, IdeaSample
from src.runner.cliche_profile.summarize import summarize_profile
from src.utils.io import read_json, write_json


def build_profile_for_task(
    *,
    run_dir: Path,
    task_path: Path,
    models_config_path: Path,
    atom_model_name: str,
    summary_model_name: str,
    embedding_model_name: str | None,
    output_path: Path,
    extract_workers: int = 8,
    similarity_threshold: float = 0.78,
    min_edge_weight: float = 0.20,
    alpha: float = 0.45,
    beta: float = 0.35,
    gamma: float = 0.20,
    overwrite: bool = False,
) -> ClicheProfile:
    if output_path.exists() and not overwrite:
        return read_json(output_path)  # type: ignore[return-value]

    task = read_json(task_path)
    task_type, task_brief = load_task_brief(task)
    samples = load_idea_samples(run_dir=run_dir, task_id=str(task.get("task_id") or ""))
    if not samples:
        raise ValueError(f"No idea samples for task_id={task.get('task_id')}")

    atom_model = load_chat_model(models_config_path, atom_model_name)
    summary_model = load_chat_model(models_config_path, summary_model_name)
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
    attach_embeddings(
        canonical_atoms,
        models_config_path=models_config_path,
        embedding_model_name=embedding_model_name,
    )
    edges = build_typed_graph(
        atoms=canonical_atoms,
        typed_edges=typed_edges,
        similarity_threshold=similarity_threshold,
    )
    clusters = cluster_atoms(atoms=canonical_atoms, edges=edges, min_edge_weight=min_edge_weight)
    total_models = len({sample.get("model_id", "") for sample in samples if sample.get("model_id")})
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
    summary = summarize_profile(
        task_brief=task_brief,
        clusters=ranked_clusters,
        model_cfg=summary_model,
    )
    profile: ClicheProfile = {
        "schema_version": 1,
        "method": "typed_idea_graph_hierarchical_leiden_v1",
        "run_id": str(samples[0].get("run_id") or run_dir.name),
        "task_id": str(task.get("task_id") or task_path.stem),
        "task_type": task_type,
        "task_brief": task_brief,
        "total_models": total_models,
        "total_responses": total_responses,
        "atoms": canonical_atoms,
        "edges": edges,
        "clusters": ranked_clusters,
        "ranked_cliches": summary.get("ranked_cliches", []),
        "checklist_first_item": str(summary.get("checklist_first_item") or ""),
    }
    write_json(output_path, profile)
    return profile


def load_idea_samples(*, run_dir: Path, task_id: str) -> list[IdeaSample]:
    samples: list[IdeaSample] = []
    samples_root = run_dir / "idea_samples"
    model_dirs = sorted(p for p in samples_root.iterdir() if p.is_dir()) if samples_root.exists() else []
    for model_dir in model_dirs:
        task_dir = model_dir / task_id
        if not task_dir.exists():
            continue
        for sample_path in sorted(task_dir.glob("sample_*.json")):
            data = read_json(sample_path)
            response_id = f"{data.get('model_id')}:{task_id}:{int(data.get('sample_index') or 0):03d}"
            samples.append(
                {
                    "response_id": response_id,
                    "run_id": str(data.get("run_id") or run_dir.name),
                    "task_id": task_id,
                    "task_type": str(data.get("task_type") or ""),
                    "model_id": str(data.get("model_id") or model_dir.name),
                    "sample_index": int(data.get("sample_index") or 0),
                    "core_idea": str(data.get("core_idea") or ""),
                    "visual_description": str(data.get("visual_description") or ""),
                }
            )
    return [sample for sample in samples if sample.get("core_idea")]


def iter_task_paths(run_dir: Path, task_types: list[str]) -> list[Path]:
    paths: list[Path] = []
    for task_type in task_types:
        task_dir = run_dir / "tasks_with_checklists" / task_type
        if not task_dir.exists():
            task_dir = run_dir / "tasks" / task_type
        paths.extend(p for p in sorted(task_dir.glob("*.json")) if p.name != "summary.json")
    return paths
