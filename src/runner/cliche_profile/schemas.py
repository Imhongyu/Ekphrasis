"""Shared structures for typed idea graph cliché profiles."""

from __future__ import annotations

from typing import Any, Literal, TypedDict


AtomType = Literal["concept", "motif", "mechanism", "purpose", "audience"]


class IdeaSample(TypedDict, total=False):
    response_id: str
    run_id: str
    task_id: str
    task_type: str
    model_id: str
    sample_index: int
    core_idea: str
    visual_description: str


class ExtractedAtom(TypedDict, total=False):
    id: str
    type: str
    text: str
    canonical_hint: str
    response_id: str
    model_id: str
    sample_index: int


class TypedEdge(TypedDict, total=False):
    source: str
    target: str
    relation: str
    response_id: str
    weight: float


class CanonicalAtom(TypedDict, total=False):
    id: str
    type: str
    label: str
    aliases: list[str]
    provenance: list[dict[str, Any]]
    embedding: list[float]


class GraphEdge(TypedDict, total=False):
    source: str
    target: str
    relation: str
    weight: float


class ClicheCluster(TypedDict, total=False):
    id: str
    type: str
    level: int
    label: str
    atom_ids: list[str]
    aliases: list[str]
    examples: list[str]
    model_count: int
    response_count: int
    total_models: int
    total_responses: int
    model_coverage: float
    response_coverage: float
    centrality: float
    convergence: float
    cliche_score: float


class ClicheProfile(TypedDict, total=False):
    schema_version: int
    method: str
    run_id: str
    task_id: str
    task_type: str
    task_brief: str
    total_models: int
    total_responses: int
    atoms: list[CanonicalAtom]
    edges: list[GraphEdge]
    clusters: list[ClicheCluster]
    ranked_cliches: list[dict[str, Any]]
    checklist_first_item: str
