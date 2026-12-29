"""Leave two models out of each task graph and rank the remaining clusters."""

from collections import Counter
from typing import Any

from .prompts import build_profile_summary_prompt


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


def derive_pair_clusters(
    *,
    cache: dict[str, Any],
    left: str,
    right: str,
    alpha: float = 0.45,
    beta: float = 0.35,
    gamma: float = 0.20,
    max_clusters_store: int = 30,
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


def select_materialization_clusters(
    clusters: list[dict[str, Any]],
    *,
    max_clusters: int = 6,
) -> list[dict[str, Any]]:
    """Select clusters for natural-language novelty checklist materialization.

    Purpose clusters are useful diagnostics, but they often name the intended
    meaning of the brief itself. Checklist items should instead foreground
    repeated visual carriers and operations.
    """
    preferred_types = {"motif", "mechanism", "concept"}
    preferred = [cluster for cluster in clusters if str(cluster.get("type") or "") in preferred_types]
    fallback = [
        cluster
        for cluster in clusters
        if str(cluster.get("type") or "") not in preferred_types
        and not _generic_purpose_cluster(cluster)
    ]
    selected = preferred[:max_clusters]
    if len(selected) < max_clusters:
        selected.extend(fallback[: max_clusters - len(selected)])
    if not selected:
        selected = clusters[:max_clusters]
    return selected


def _generic_purpose_cluster(cluster: dict[str, Any]) -> bool:
    if str(cluster.get("type") or "") != "purpose":
        return False
    label = " ".join(str(cluster.get("label") or "").lower().split())
    if not label:
        return True
    generic_terms = {
        "despair",
        "desperation",
        "desperateness",
        "hopelessness",
        "sadness",
        "anxiety",
        "fear",
        "calmness",
        "happiness",
        "identity",
        "freedom",
        "trust",
        "innovation",
        "creativity",
    }
    generic_phrases = {
        f"express {term}" for term in generic_terms
    } | {
        f"convey {term}" for term in generic_terms
    } | {
        f"depict {term}" for term in generic_terms
    } | {
        f"show {term}" for term in generic_terms
    } | generic_terms
    return label in generic_phrases


def _cluster_payload(cluster: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": cluster.get("id"),
        "type": cluster.get("type"),
        "label": cluster.get("label"),
        "examples": cluster.get("examples", []),
        "aliases": cluster.get("aliases", [])[:12],
        "score": cluster.get("cliche_score"),
        "model_coverage": f"{cluster.get('model_count', 0)}/{cluster.get('total_models', 0)}",
        "response_coverage": f"{cluster.get('response_count', 0)}/{cluster.get('total_responses', 0)}",
        "centrality": cluster.get("centrality"),
        "convergence": cluster.get("convergence"),
    }


def summary_prompt(task_brief, clusters):
    selected = select_materialization_clusters(clusters, max_clusters=6)
    return build_profile_summary_prompt(
        task_brief=task_brief,
        clusters=[_cluster_payload(c) for c in selected],
        max_clusters=6,
    )
