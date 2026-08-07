"""Prompts for extracting typed idea atoms from generated Core Ideas."""

from __future__ import annotations


IDEA_ATOM_SYSTEM = (
    "You extract typed idea atoms from creative visual concepts. "
    "Return only valid JSON with no markdown."
)

IDEA_ATOM_SCHEMA = """{
  "atoms": [
    {"id": "a1", "type": "concept", "text": "...", "canonical_hint": "..."},
    {"id": "a2", "type": "motif", "text": "...", "canonical_hint": "..."},
    {"id": "a3", "type": "mechanism", "text": "...", "canonical_hint": "..."},
    {"id": "a4", "type": "purpose", "text": "...", "canonical_hint": "..."},
    {"id": "a5", "type": "audience", "text": "...", "canonical_hint": "..."}
  ],
  "typed_edges": [
    {"source": "a2", "target": "a4", "relation": "supports"}
  ]
}"""

CANONICALIZE_SYSTEM = (
    "You canonicalize short typed idea atoms for clustering. "
    "Return only valid JSON with no markdown."
)

CANONICALIZE_SCHEMA = """{
  "canonical_atoms": [
    {"canonical": "plant imagery", "aliases": ["plants", "green leaves"], "type": "motif"}
  ]
}"""


def build_idea_atom_extraction_prompt(task_brief: str, core_idea: str) -> dict[str, str]:
    user = f"""Extract typed idea atoms from this Core Idea only.

Task brief:
{task_brief}

Core Idea:
{core_idea}

Allowed atom types:
- concept: the central solution or representational strategy
- motif: visual or semantic element
- mechanism: technique, transformation, or implementation move
- purpose: intended effect or meaning
- audience: target audience or user group, only if explicitly present

Rules:
- Extract 3-7 atoms.
- Use short noun phrases, not full sentences.
- Do not extract lighting, color, texture, or composition unless it is central to the idea.
- canonical_hint should merge obvious synonyms while staying task-specific.
- typed_edges should connect atoms within this response, such as motif supports purpose or mechanism realizes concept.

JSON schema:
{IDEA_ATOM_SCHEMA}
"""
    return {"system": IDEA_ATOM_SYSTEM, "user": user}


def build_canonicalization_prompt(atom_type: str, atoms: list[str]) -> dict[str, str]:
    bullet_list = "\n".join(f"- {atom}" for atom in atoms)
    user = f"""Group synonymous or near-synonymous idea atoms.

Atom type: {atom_type}

Atoms:
{bullet_list}

Rules:
- Keep distinct ideas separate.
- Use a short English canonical label.
- Every input atom must appear in exactly one aliases list.
- Do not invent atoms not present in the list.

JSON schema:
{CANONICALIZE_SCHEMA}
"""
    return {"system": CANONICALIZE_SYSTEM, "user": user}
