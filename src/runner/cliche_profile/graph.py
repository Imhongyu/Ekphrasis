"""Build a typed idea graph from canonical atoms."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
from typing import Any

from src.clients.embeddings import embed_texts
from src.runner.cliche_profile.common import cosine
from src.runner.cliche_profile.schemas import CanonicalAtom, GraphEdge, TypedEdge


def attach_embeddings(
    atoms: list[CanonicalAtom],
    *,
    models_config_path: Path,
    embedding_model_name: str | None = None,
    batch_size: int = 64,
) -> None:
    labels = [f"{atom.get('type')}: {atom.get('label')}" for atom in atoms]
    vectors: list[list[float]] = []
    for start in range(0, len(labels), batch_size):
        vectors.extend(
            embed_texts(
                labels[start : start + batch_size],
                models_config_path=models_config_path,
                model_name=embedding_model_name,
            )
        )
    for atom, vector in zip(atoms, vectors):
        atom["embedding"] = vector


def build_typed_graph(
    *,
    atoms: list[CanonicalAtom],
    typed_edges: list[TypedEdge],
    similarity_threshold: float = 0.78,
) -> list[GraphEdge]:
    edges: list[GraphEdge] = []
    edges.extend(_cooccurrence_edges(atoms))
    edges.extend(_similarity_edges(atoms, similarity_threshold))
    edges.extend(_typed_edges(typed_edges))
    return _merge_edges(edges)


def _cooccurrence_edges(atoms: list[CanonicalAtom]) -> list[GraphEdge]:
    node_by_response: dict[str, set[str]] = defaultdict(set)
    for atom in atoms:
        for prov in atom.get("provenance") or []:
            response_id = str(prov.get("response_id") or "")
            if response_id:
                node_by_response[response_id].add(str(atom["id"]))

    total = max(1, len(node_by_response))
    node_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for nodes in node_by_response.values():
        for node in nodes:
            node_counts[node] += 1
        sorted_nodes = sorted(nodes)
        for i, left in enumerate(sorted_nodes):
            for right in sorted_nodes[i + 1 :]:
                pair_counts[(left, right)] += 1

    out: list[GraphEdge] = []
    for (left, right), pair_count in pair_counts.items():
        p_xy = pair_count / total
        p_x = node_counts[left] / total
        p_y = node_counts[right] / total
        if p_xy <= 0 or p_x <= 0 or p_y <= 0:
            continue
        pmi = math.log(p_xy / (p_x * p_y))
        npmi = pmi / (-math.log(p_xy)) if p_xy < 1 else 1.0
        weight = max(0.0, npmi)
        if weight > 0:
            out.append({"source": left, "target": right, "relation": "cooc", "weight": weight})
    return out


def _similarity_edges(atoms: list[CanonicalAtom], threshold: float) -> list[GraphEdge]:
    by_type: dict[str, list[CanonicalAtom]] = defaultdict(list)
    for atom in atoms:
        if atom.get("embedding"):
            by_type[str(atom.get("type") or "concept")].append(atom)
    try:
        return _similarity_edges_numpy(by_type, threshold)
    except Exception:
        return _similarity_edges_python(by_type, threshold)


def _similarity_edges_numpy(
    by_type: dict[str, list[CanonicalAtom]],
    threshold: float,
) -> list[GraphEdge]:
    import numpy as np

    out: list[GraphEdge] = []
    for group in by_type.values():
        if len(group) <= 1:
            continue
        matrix = np.asarray([atom.get("embedding", []) for atom in group], dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] <= 1:
            continue
        norms = np.linalg.norm(matrix, axis=1)
        valid = norms > 0
        if valid.sum() <= 1:
            continue
        group_valid = [atom for atom, keep in zip(group, valid) if bool(keep)]
        matrix = matrix[valid] / norms[valid, None]
        sims = matrix @ matrix.T
        rows, cols = np.triu_indices(len(group_valid), k=1)
        selected = np.where(sims[rows, cols] >= threshold)[0]
        for index in selected:
            left = group_valid[int(rows[index])]
            right = group_valid[int(cols[index])]
            out.append(
                {
                    "source": str(left["id"]),
                    "target": str(right["id"]),
                    "relation": "sim",
                    "weight": float(sims[rows[index], cols[index]]),
                }
            )
    return out


def _similarity_edges_python(
    by_type: dict[str, list[CanonicalAtom]],
    threshold: float,
) -> list[GraphEdge]:
    out: list[GraphEdge] = []
    for group in by_type.values():
        for i, left in enumerate(group):
            for right in group[i + 1 :]:
                sim = cosine(left.get("embedding", []), right.get("embedding", []))
                if sim >= threshold:
                    out.append(
                        {
                            "source": str(left["id"]),
                            "target": str(right["id"]),
                            "relation": "sim",
                            "weight": float(sim),
                        }
                    )
    return out


def _typed_edges(typed_edges: list[TypedEdge]) -> list[GraphEdge]:
    counts: Counter[tuple[str, str, str]] = Counter()
    for edge in typed_edges:
        source = str(edge.get("source") or "")
        target = str(edge.get("target") or "")
        relation = str(edge.get("relation") or "related_to")
        if source and target and source != target:
            counts[(source, target, relation)] += 1
    return [
        {"source": source, "target": target, "relation": relation, "weight": float(count)}
        for (source, target, relation), count in counts.items()
    ]


def _merge_edges(edges: list[GraphEdge]) -> list[GraphEdge]:
    merged: dict[tuple[str, str, str], float] = defaultdict(float)
    for edge in edges:
        source = str(edge.get("source"))
        target = str(edge.get("target"))
        if source > target and edge.get("relation") in {"cooc", "sim"}:
            source, target = target, source
        relation = str(edge.get("relation") or "related_to")
        merged[(source, target, relation)] += float(edge.get("weight") or 0.0)
    return [
        {"source": source, "target": target, "relation": relation, "weight": weight}
        for (source, target, relation), weight in sorted(merged.items())
    ]
