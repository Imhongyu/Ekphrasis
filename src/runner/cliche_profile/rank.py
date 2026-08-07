"""Rank cliché clusters with prevalence, centrality, and convergence."""

from __future__ import annotations

from collections import defaultdict

from src.runner.cliche_profile.common import cosine
from src.runner.cliche_profile.schemas import CanonicalAtom, ClicheCluster, GraphEdge


def rank_clusters(
    *,
    clusters: list[ClicheCluster],
    atoms: list[CanonicalAtom],
    edges: list[GraphEdge],
    total_models: int,
    total_responses: int,
    alpha: float = 0.45,
    beta: float = 0.35,
    gamma: float = 0.20,
) -> list[ClicheCluster]:
    atom_by_id = {str(atom["id"]): atom for atom in atoms}
    centrality = _weighted_degree_centrality(edges)
    max_centrality = max(centrality.values() or [1.0])

    ranked: list[ClicheCluster] = []
    for cluster in clusters:
        atom_ids = [atom_id for atom_id in cluster.get("atom_ids", []) if atom_id in atom_by_id]
        models: set[str] = set()
        responses: set[str] = set()
        aliases: set[str] = set(cluster.get("aliases") or [])
        examples: list[str] = []
        for atom_id in atom_ids:
            atom = atom_by_id[atom_id]
            examples.append(str(atom.get("label") or ""))
            aliases.update(str(a) for a in atom.get("aliases", []))
            for prov in atom.get("provenance") or []:
                if prov.get("model_id"):
                    models.add(str(prov["model_id"]))
                if prov.get("response_id"):
                    responses.add(str(prov["response_id"]))
        model_coverage = len(models) / max(1, total_models)
        response_coverage = len(responses) / max(1, total_responses)
        raw_centrality = sum(centrality.get(atom_id, 0.0) for atom_id in atom_ids)
        norm_centrality = raw_centrality / max(1.0, max_centrality * max(1, len(atom_ids)))
        convergence = _cluster_convergence([atom_by_id[atom_id] for atom_id in atom_ids])
        score = alpha * model_coverage + beta * norm_centrality + gamma * convergence
        updated: ClicheCluster = {
            **cluster,
            "aliases": sorted(aliases),
            "examples": [ex for ex in examples if ex][:8],
            "model_count": len(models),
            "response_count": len(responses),
            "total_models": total_models,
            "total_responses": total_responses,
            "model_coverage": round(model_coverage, 4),
            "response_coverage": round(response_coverage, 4),
            "centrality": round(norm_centrality, 4),
            "convergence": round(convergence, 4),
            "cliche_score": round(score, 4),
        }
        ranked.append(updated)
    return sorted(ranked, key=lambda c: float(c.get("cliche_score") or 0.0), reverse=True)


def _weighted_degree_centrality(edges: list[GraphEdge]) -> dict[str, float]:
    degree: dict[str, float] = defaultdict(float)
    for edge in edges:
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        weight = float(edge.get("weight") or 0.0)
        if source:
            degree[source] += weight
        if target:
            degree[target] += weight
    return dict(degree)


def _cluster_convergence(atoms: list[CanonicalAtom]) -> float:
    vectors = [atom.get("embedding") or [] for atom in atoms if atom.get("embedding")]
    if len(vectors) <= 1:
        return 1.0
    similarities: list[float] = []
    for i, left in enumerate(vectors):
        for right in vectors[i + 1 :]:
            similarities.append(max(0.0, cosine(left, right)))
    if not similarities:
        return 0.0
    return sum(similarities) / len(similarities)
