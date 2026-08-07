"""Cluster typed idea graph nodes."""

from __future__ import annotations

from collections import defaultdict, deque
import os
from typing import Any

from src.runner.cliche_profile.schemas import CanonicalAtom, ClicheCluster, GraphEdge


def cluster_atoms(
    *,
    atoms: list[CanonicalAtom],
    edges: list[GraphEdge],
    min_edge_weight: float = 0.20,
) -> list[ClicheCluster]:
    """Cluster atoms within same-type subgraphs.

    Uses graspologic hierarchical Leiden when available; otherwise falls back to
    weighted connected components. The output schema stays identical.
    """
    if os.environ.get("TIG_CLUSTER_BACKEND", "components").lower() != "leiden":
        return _cluster_with_components(atoms=atoms, edges=edges, min_edge_weight=min_edge_weight)
    try:
        return _cluster_with_graspologic(atoms=atoms, edges=edges, min_edge_weight=min_edge_weight)
    except Exception as exc:
        print(f"[cliche-profile] Leiden unavailable, using fallback components: {exc}", flush=True)
        return _cluster_with_components(atoms=atoms, edges=edges, min_edge_weight=min_edge_weight)


def _cluster_with_graspologic(
    *,
    atoms: list[CanonicalAtom],
    edges: list[GraphEdge],
    min_edge_weight: float,
) -> list[ClicheCluster]:
    from graspologic.partition import hierarchical_leiden  # type: ignore

    atom_by_id = {str(atom["id"]): atom for atom in atoms}
    clusters: list[ClicheCluster] = []
    for atom_type, type_atoms in _atoms_by_type(atoms).items():
        type_ids = {str(atom["id"]) for atom in type_atoms}
        graph_edges = [
            (str(e["source"]), str(e["target"]), float(e.get("weight") or 0.0))
            for e in edges
            if e.get("relation") in {"cooc", "sim"}
            and str(e.get("source")) in type_ids
            and str(e.get("target")) in type_ids
            and float(e.get("weight") or 0.0) >= min_edge_weight
        ]
        if not graph_edges:
            clusters.extend(_singleton_clusters(atom_type, type_atoms))
            continue
        partitions = list(hierarchical_leiden(graph_edges))
        by_cluster: dict[str, list[str]] = defaultdict(list)
        for item in partitions:
            node = str(getattr(item, "node"))
            cluster = str(getattr(item, "cluster"))
            by_cluster[cluster].append(node)
        for idx, node_ids in enumerate(by_cluster.values(), start=1):
            clusters.append(_make_cluster(atom_type, idx, [atom_by_id[n] for n in node_ids if n in atom_by_id]))
    return clusters


def _cluster_with_components(
    *,
    atoms: list[CanonicalAtom],
    edges: list[GraphEdge],
    min_edge_weight: float,
) -> list[ClicheCluster]:
    atom_by_id = {str(atom["id"]): atom for atom in atoms}
    clusters: list[ClicheCluster] = []
    for atom_type, type_atoms in _atoms_by_type(atoms).items():
        type_ids = {str(atom["id"]) for atom in type_atoms}
        adjacency: dict[str, set[str]] = {node_id: set() for node_id in type_ids}
        for edge in edges:
            if edge.get("relation") not in {"cooc", "sim"}:
                continue
            if float(edge.get("weight") or 0.0) < min_edge_weight:
                continue
            source = str(edge.get("source"))
            target = str(edge.get("target"))
            if source in type_ids and target in type_ids:
                adjacency[source].add(target)
                adjacency[target].add(source)
        seen: set[str] = set()
        idx = 0
        for node_id in sorted(type_ids):
            if node_id in seen:
                continue
            idx += 1
            component: list[str] = []
            queue: deque[str] = deque([node_id])
            seen.add(node_id)
            while queue:
                cur = queue.popleft()
                component.append(cur)
                for nxt in sorted(adjacency[cur]):
                    if nxt not in seen:
                        seen.add(nxt)
                        queue.append(nxt)
            clusters.append(_make_cluster(atom_type, idx, [atom_by_id[n] for n in component]))
    return clusters


def _atoms_by_type(atoms: list[CanonicalAtom]) -> dict[str, list[CanonicalAtom]]:
    grouped: dict[str, list[CanonicalAtom]] = defaultdict(list)
    for atom in atoms:
        grouped[str(atom.get("type") or "concept")].append(atom)
    return grouped


def _singleton_clusters(atom_type: str, atoms: list[CanonicalAtom]) -> list[ClicheCluster]:
    return [_make_cluster(atom_type, idx, [atom]) for idx, atom in enumerate(atoms, start=1)]


def _make_cluster(atom_type: str, idx: int, atoms: list[CanonicalAtom]) -> ClicheCluster:
    atom_ids = [str(atom["id"]) for atom in atoms]
    aliases = sorted({alias for atom in atoms for alias in atom.get("aliases", [])})
    examples = [str(atom.get("label") or "") for atom in atoms[:5]]
    return {
        "id": f"{atom_type}_cluster_{idx:03d}",
        "type": atom_type,
        "level": 1,
        "label": examples[0] if examples else f"{atom_type} cluster",
        "atom_ids": atom_ids,
        "aliases": aliases,
        "examples": examples,
    }
