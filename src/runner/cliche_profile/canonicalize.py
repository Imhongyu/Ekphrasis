"""Canonicalize extracted idea atoms into typed graph nodes."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from prompts.cliche_profile.idea_atoms import build_canonicalization_prompt
from src.clients.llm_gateway import LLMGateway
from src.runner.cliche_profile.common import chat_json, slug_text
from src.runner.cliche_profile.schemas import CanonicalAtom, ExtractedAtom, TypedEdge


def canonicalize_atoms(
    *,
    atoms: list[ExtractedAtom],
    typed_edges: list[TypedEdge],
    model_cfg: dict[str, Any],
    use_llm: bool = True,
    max_workers: int = 16,
    canonical_chunk_size: int = 35,
    llm_atom_types: set[str] | None = None,
) -> tuple[list[CanonicalAtom], dict[str, str], list[TypedEdge]]:
    """Return canonical nodes, raw->canonical mapping, and remapped typed edges."""
    grouped: dict[str, list[ExtractedAtom]] = defaultdict(list)
    for atom in atoms:
        grouped[str(atom.get("type") or "concept")].append(atom)

    canonical_nodes: list[CanonicalAtom] = []
    raw_to_canonical: dict[str, str] = {}
    llm_atom_types = llm_atom_types or {"concept", "motif", "mechanism", "audience"}
    canonical_by_type = _canonicalize_groups_parallel(
        grouped=grouped,
        model_cfg=model_cfg,
        use_llm=use_llm,
        max_workers=max_workers,
        canonical_chunk_size=canonical_chunk_size,
        llm_atom_types=llm_atom_types,
    )

    for atom_type, group in sorted(grouped.items()):
        canonical_groups = canonical_by_type.get(atom_type) or []

        alias_to_canonical: dict[str, str] = {}
        for item in canonical_groups:
            canonical = str(item.get("canonical") or "").strip()
            if not canonical:
                continue
            aliases = [str(a).strip() for a in item.get("aliases") or [] if str(a).strip()]
            for alias in aliases:
                alias_to_canonical[alias.lower()] = canonical

        pending: dict[tuple[str, str], list[ExtractedAtom]] = defaultdict(list)
        for atom in group:
            raw_label = str(atom.get("canonical_hint") or atom.get("text") or "").strip()
            canonical = alias_to_canonical.get(raw_label.lower()) or raw_label
            pending[(atom_type, canonical)].append(atom)

        for (node_type, canonical), members in pending.items():
            node_id = f"{node_type}:{slug_text(canonical)}"
            suffix = 2
            existing = {node["id"] for node in canonical_nodes}
            base_id = node_id
            while node_id in existing:
                node_id = f"{base_id}_{suffix}"
                suffix += 1
            aliases = sorted({str(m.get("text") or "").strip() for m in members if str(m.get("text") or "").strip()})
            provenance = [
                {
                    "raw_atom_id": m.get("id"),
                    "response_id": m.get("response_id"),
                    "model_id": m.get("model_id"),
                    "sample_index": m.get("sample_index"),
                    "text": m.get("text"),
                }
                for m in members
            ]
            canonical_nodes.append(
                {
                    "id": node_id,
                    "type": node_type,
                    "label": canonical,
                    "aliases": aliases,
                    "provenance": provenance,
                }
            )
            for member in members:
                raw_to_canonical[str(member.get("id"))] = node_id

    remapped_edges: list[TypedEdge] = []
    seen_edges: set[tuple[str, str, str, str]] = set()
    for edge in typed_edges:
        source = raw_to_canonical.get(str(edge.get("source") or ""))
        target = raw_to_canonical.get(str(edge.get("target") or ""))
        if not source or not target or source == target:
            continue
        key = (source, target, str(edge.get("relation") or "related_to"), str(edge.get("response_id") or ""))
        if key in seen_edges:
            continue
        seen_edges.add(key)
        remapped_edges.append({**edge, "source": source, "target": target})

    return canonical_nodes, raw_to_canonical, remapped_edges


def _canonicalize_groups_parallel(
    *,
    grouped: dict[str, list[ExtractedAtom]],
    model_cfg: dict[str, Any],
    use_llm: bool,
    max_workers: int,
    canonical_chunk_size: int,
    llm_atom_types: set[str],
) -> dict[str, list[dict[str, Any]]]:
    jobs: list[tuple[str, int, list[str], bool]] = []
    raw_labels_by_type: dict[str, list[str]] = {}
    for atom_type, group in sorted(grouped.items()):
        labels = [str(a.get("canonical_hint") or a.get("text") or "").strip() for a in group]
        labels = [label for label in labels if label]
        labels = sorted(set(labels))
        raw_labels_by_type[atom_type] = labels
        should_use_llm = bool(use_llm and atom_type in llm_atom_types)
        if should_use_llm:
            for chunk_index, chunk in enumerate(_chunks(labels, max(5, canonical_chunk_size))):
                jobs.append((atom_type, chunk_index, chunk, True))
        else:
            jobs.append((atom_type, 0, labels, False))

    def _run(job: tuple[str, int, list[str], bool]) -> tuple[str, int, list[str], list[dict[str, Any]]]:
        atom_type, chunk_index, labels, should_use_llm = job
        canonical_groups: list[dict[str, Any]] = []
        if should_use_llm:
            canonical_groups = _canonical_groups_with_llm(atom_type, labels, model_cfg, LLMGateway())
        if not canonical_groups:
            canonical_groups = _fallback_canonical_groups(atom_type, labels)
        return atom_type, chunk_index, labels, canonical_groups

    workers = max(1, min(int(max_workers), len(jobs) or 1))
    if workers == 1:
        partial: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for job in jobs:
            atom_type, _, _, canonical_groups = _run(job)
            partial[atom_type].extend(canonical_groups)
        return {
            atom_type: _normalize_canonical_groups(atom_type, raw_labels_by_type.get(atom_type, []), groups)
            for atom_type, groups in partial.items()
        }
    partial: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run, job) for job in jobs]
        for fut in as_completed(futures):
            atom_type, _, _, canonical_groups = fut.result()
            partial[atom_type].extend(canonical_groups)
    return {
        atom_type: _normalize_canonical_groups(atom_type, raw_labels_by_type.get(atom_type, []), groups)
        for atom_type, groups in partial.items()
    }


def _chunks(values: list[str], chunk_size: int) -> list[list[str]]:
    return [values[i : i + chunk_size] for i in range(0, len(values), chunk_size)]


def _normalize_canonical_groups(
    atom_type: str,
    raw_labels: list[str],
    groups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge chunked LLM outputs and guarantee every input label remains covered."""
    known = {label for label in raw_labels if label}
    merged: dict[str, dict[str, Any]] = {}
    covered: set[str] = set()
    for group in groups:
        canonical = str(group.get("canonical") or "").strip()
        if not canonical:
            continue
        aliases = [str(alias).strip() for alias in group.get("aliases") or [] if str(alias).strip()]
        aliases = [alias for alias in aliases if alias in known]
        if canonical in known and canonical not in aliases:
            aliases.append(canonical)
        if not aliases:
            continue
        key = " ".join(canonical.lower().split())
        target = merged.setdefault(key, {"canonical": canonical, "aliases": [], "type": atom_type})
        target_aliases = set(target["aliases"])
        for alias in aliases:
            if alias not in target_aliases:
                target["aliases"].append(alias)
                target_aliases.add(alias)
                covered.add(alias)
    for label in sorted(known - covered):
        key = " ".join(label.lower().split())
        target = merged.setdefault(key, {"canonical": label, "aliases": [], "type": atom_type})
        if label not in target["aliases"]:
            target["aliases"].append(label)
    return [
        {"canonical": item["canonical"], "aliases": sorted(item["aliases"]), "type": atom_type}
        for item in merged.values()
    ]


def _canonical_groups_with_llm(
    atom_type: str,
    labels: list[str],
    model_cfg: dict[str, Any],
    gateway: LLMGateway,
) -> list[dict[str, Any]]:
    if not labels:
        return []
    try:
        prompt = build_canonicalization_prompt(atom_type, sorted(set(labels)))
        payload = chat_json(gateway, model_cfg, prompt)
        groups = payload if isinstance(payload, list) else payload.get("canonical_atoms") or []
        if isinstance(groups, list):
            return [g for g in groups if isinstance(g, dict)]
    except Exception as exc:
        print(f"[cliche-profile] canonicalization fallback type={atom_type}: {exc}", flush=True)
    return []


def _fallback_canonical_groups(atom_type: str, labels: list[str]) -> list[dict[str, Any]]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for label in labels:
        key = " ".join(label.lower().split())
        buckets[key].append(label)
    return [
        {"canonical": aliases[0], "aliases": sorted(set(aliases)), "type": atom_type}
        for aliases in buckets.values()
    ]
