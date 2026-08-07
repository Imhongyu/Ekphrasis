"""Extract typed idea atoms from repeated Core Idea samples."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import threading
from typing import Any

from tqdm import tqdm

from prompts.cliche_profile.idea_atoms import build_idea_atom_extraction_prompt
from src.clients.llm_gateway import LLMGateway
from src.runner.cliche_profile.common import chat_json
from src.runner.cliche_profile.schemas import ExtractedAtom, IdeaSample, TypedEdge


_gateway_local = threading.local()


def _thread_gateway() -> LLMGateway:
    gw = getattr(_gateway_local, "gw", None)
    if gw is None:
        gw = LLMGateway()
        _gateway_local.gw = gw
    return gw


def extract_atoms_for_sample(
    *,
    sample: IdeaSample,
    task_brief: str,
    model_cfg: dict[str, Any],
    gateway: LLMGateway,
) -> tuple[list[ExtractedAtom], list[TypedEdge]]:
    response_id = sample["response_id"]
    prompt = build_idea_atom_extraction_prompt(task_brief, sample.get("core_idea", ""))
    try:
        payload = chat_json(gateway, model_cfg, prompt)
    except Exception as exc:
        print(f"[cliche-profile] atom extraction fallback response={response_id}: {exc}", flush=True)
        payload = _fallback_atom_payload(sample.get("core_idea", ""))
    atoms: list[ExtractedAtom] = []
    local_to_global: dict[str, str] = {}
    for idx, atom in enumerate(payload.get("atoms") or []):
        atom_type = str(atom.get("type") or "").strip().lower()
        if atom_type not in {"concept", "motif", "mechanism", "purpose", "audience"}:
            continue
        text = str(atom.get("text") or "").strip()
        if not text:
            continue
        local_id = str(atom.get("id") or f"a{idx + 1}")
        global_id = f"{response_id}:{local_id}"
        local_to_global[local_id] = global_id
        atoms.append(
            {
                "id": global_id,
                "type": atom_type,
                "text": text,
                "canonical_hint": str(atom.get("canonical_hint") or text).strip(),
                "response_id": response_id,
                "model_id": sample.get("model_id", ""),
                "sample_index": int(sample.get("sample_index", 0)),
            }
        )

    edges: list[TypedEdge] = []
    for edge in payload.get("typed_edges") or []:
        source = local_to_global.get(str(edge.get("source") or ""))
        target = local_to_global.get(str(edge.get("target") or ""))
        if not source or not target or source == target:
            continue
        edges.append(
            {
                "source": source,
                "target": target,
                "relation": str(edge.get("relation") or "related_to").strip() or "related_to",
                "response_id": response_id,
                "weight": 1.0,
            }
        )
    return atoms, edges


def _fallback_atom_payload(core_idea: str) -> dict[str, Any]:
    text = re.sub(r"\s+", " ", core_idea).strip()
    chunks = [
        chunk.strip(" .,:;()[]{}\"'")
        for chunk in re.split(r"\b(?:with|using|through|by|as|into|where|that|and)\b|[,;]", text, flags=re.I)
        if chunk.strip(" .,:;()[]{}\"'")
    ]
    atoms = []
    for idx, chunk in enumerate(chunks[:5], start=1):
        atom_type = "concept" if idx == 1 else "motif"
        atoms.append(
            {
                "id": f"a{idx}",
                "type": atom_type,
                "text": chunk[:120],
                "canonical_hint": chunk[:120],
            }
        )
    if not atoms and text:
        atoms.append({"id": "a1", "type": "concept", "text": text[:120], "canonical_hint": text[:120]})
    return {"atoms": atoms, "typed_edges": []}


def extract_atoms_for_task(
    *,
    samples: list[IdeaSample],
    task_brief: str,
    model_cfg: dict[str, Any],
    max_workers: int = 8,
) -> tuple[list[ExtractedAtom], list[TypedEdge]]:
    atoms: list[ExtractedAtom] = []
    edges: list[TypedEdge] = []
    workers = max(1, int(max_workers))
    if workers == 1:
        gateway = LLMGateway()
        for sample in tqdm(samples, desc="extract atoms", unit="sample"):
            sample_atoms, sample_edges = extract_atoms_for_sample(
                sample=sample,
                task_brief=task_brief,
                model_cfg=model_cfg,
                gateway=gateway,
            )
            atoms.extend(sample_atoms)
            edges.extend(sample_edges)
        return atoms, edges

    def _run(sample: IdeaSample) -> tuple[list[ExtractedAtom], list[TypedEdge]]:
        return extract_atoms_for_sample(
            sample=sample,
            task_brief=task_brief,
            model_cfg=model_cfg,
            gateway=_thread_gateway(),
        )

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run, sample) for sample in samples]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="extract atoms", unit="sample"):
            sample_atoms, sample_edges = fut.result()
            atoms.extend(sample_atoms)
            edges.extend(sample_edges)
    return atoms, edges
