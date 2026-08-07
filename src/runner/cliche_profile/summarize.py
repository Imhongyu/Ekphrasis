"""Summarize ranked cliché clusters into profile text."""

from __future__ import annotations

import os
from typing import Any

from prompts.cliche_profile.summarize_profile import build_profile_summary_prompt
from src.clients.llm_gateway import LLMGateway
from src.runner.cliche_profile.common import chat_json
from src.runner.cliche_profile.schemas import ClicheCluster
from src.utils.english_only import assert_no_han


def summarize_profile(
    *,
    task_brief: str,
    clusters: list[ClicheCluster],
    model_cfg: dict[str, Any],
    max_clusters: int = 6,
) -> dict[str, Any]:
    materialization_clusters = select_materialization_clusters(clusters, max_clusters=max_clusters)
    payload_clusters = [_cluster_payload(cluster) for cluster in materialization_clusters]
    gateway = LLMGateway()
    prompt = build_profile_summary_prompt(
        task_brief=task_brief,
        clusters=payload_clusters,
        max_clusters=max_clusters,
    )
    last_error: Exception | None = None
    max_attempts = max(1, int(os.environ.get("CLICHE_SUMMARY_MAX_ATTEMPTS", "1")))
    for attempt in range(1, max_attempts + 1):
        try:
            payload = chat_json(gateway, model_cfg, prompt)
            payload = _normalize_summary(payload, task_brief, payload_clusters)
            assert_no_han(payload, context="cliche profile summary")
            if _valid_summary(payload):
                return payload
            last_error = RuntimeError("Summary JSON failed validation")
        except Exception as exc:
            last_error = exc
            print(f"[cliche-profile] summary retry {attempt}/{max_attempts} task={task_brief}: {exc}", flush=True)
    print(f"[cliche-profile] summary fallback task={task_brief}: {last_error}", flush=True)
    fallback = _fallback_summary(task_brief, payload_clusters)
    assert_no_han(fallback, context="cliche profile fallback summary")
    return fallback


def select_materialization_clusters(
    clusters: list[ClicheCluster],
    *,
    max_clusters: int = 6,
) -> list[ClicheCluster]:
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


def _generic_purpose_cluster(cluster: ClicheCluster) -> bool:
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


def _cluster_payload(cluster: ClicheCluster) -> dict[str, Any]:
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


def _valid_summary(payload: dict[str, Any]) -> bool:
    item = str(payload.get("checklist_first_item") or "")
    return (
        item.startswith("[Inspects: Core Idea]")
        and isinstance(payload.get("ranked_cliches"), list)
        and _ranked_cliches_are_english(payload.get("ranked_cliches") or [])
    )


def _normalize_summary(payload: dict[str, Any], task_brief: str, clusters: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    ranked = payload.get("ranked_cliches")
    if not isinstance(ranked, list) or not ranked:
        return payload
    item = str(payload.get("checklist_first_item") or "").strip()
    if not item:
        payload["checklist_first_item"] = _fallback_summary(task_brief, clusters)["checklist_first_item"]
    elif not item.startswith("[Inspects: Core Idea]"):
        payload["checklist_first_item"] = "[Inspects: Core Idea] " + item
    return payload


def _ranked_cliches_are_english(ranked: list[Any]) -> bool:
    try:
        assert_no_han(ranked, context="ranked_cliches")
        return True
    except ValueError:
        return False


def _fallback_summary(task_brief: str, clusters: list[dict[str, Any]]) -> dict[str, Any]:
    ranked = []
    for idx, cluster in enumerate(clusters[:6], start=1):
        name = str(cluster.get("label") or f"cliche {idx}")
        ranked.append(
            {
                "rank": idx,
                "cliche_name": name[:80],
                "category": cluster.get("type") or "concept",
                "description": f"For this task, responses often use {name} as a conventional way to address the brief.",
                "typical_example": (cluster.get("examples") or [name])[0],
                "detection_criteria": [
                    f"The idea uses {name}.",
                    "The idea treats this pattern as a central carrier.",
                    "The idea does not substantially transform the pattern.",
                ],
                "why_cliched": (
                    f"Coverage {cluster.get('model_coverage')} responses {cluster.get('response_coverage')}; "
                    f"score={cluster.get('score')}."
                ),
                "score": cluster.get("score"),
                "model_coverage": cluster.get("model_coverage"),
                "response_coverage": cluster.get("response_coverage"),
            }
        )
    explained = []
    brief_hint = " ".join(task_brief.split())
    if len(brief_hint) > 120:
        brief_hint = brief_hint[:117].rstrip() + "..."
    for idx, cluster in enumerate(clusters[:5], start=1):
        name = str(cluster.get("label") or f"cliche {idx}")
        examples = ", ".join(str(x) for x in (cluster.get("examples") or [])[:3] if str(x))
        coverage = f"{cluster.get('model_coverage')} models, {cluster.get('response_coverage')} responses"
        detail = examples or "this recurring visual idea"
        explained.append(
            f"{idx}. {name}: for this brief, responses often use {detail} as the main way to address "
            f"'{brief_hint}' ({coverage})."
        )
    return {
        "ranked_cliches": ranked,
        "checklist_first_item": (
            "[Inspects: Core Idea] Which response moves further away from this task's cross-model "
            "cliché profile while still answering the brief?\n"
            "Common clichés include:\n"
            + "\n".join(explained)
        ),
    }
