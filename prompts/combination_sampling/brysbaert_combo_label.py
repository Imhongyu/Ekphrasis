"""Batch prompts: Combination-task taxonomy for Brysbaert nouns split by concreteness pool."""

from __future__ import annotations

# Must match tasks/combination/abstract/taxonomy.json
ABSTRACT_LABEL_SLUGS = [
    "emotional",
    "relational",
    "process",
    "mathematical",
    "perceptual",
    "metaphysical",
    "other",
]

# Must match tasks/combination/concrete/taxonomy.json
CONCRETE_LABEL_SLUGS = [
    "a1_natural",
    "b1_organism",
    "b2_body_product",
    "c1_tool",
    "c2_container",
    "c3_furniture",
    "c4_architecture",
    "c5_transport_machine",
    "c6_garment",
    "c7_symbol_media",
    "c8_food_consumable",
    "other",
]

ABSTRACTION_CONTEXT = """
### Combination benchmark — **abstract** lemma pool

These lemmas come from rows with **low concreteness** (abstract pool). Tag each noun for which **abstraction subtype** it best fits as a *concept* for visualization research (same epistemic categories as the Abstraction task set).
""".strip()

ABSTRACT_TABLE = """
| JSON slug | Meaning |
| --- | --- |
| emotional | Emotional–Psychological: inner states, subjective experience without stable outer form. |
| relational | Relational–Structural: relations / organization between entities, not the entities alone. |
| process | Process–Temporal: change over time, dynamics, generative mechanisms. |
| mathematical | Mathematical–Logical: formal, rule-like, beyond everyday intuition. |
| perceptual | Perceptual–Qualia: felt qualities, cross-modal, hard to verbalize. |
| metaphysical | Metaphysical: existence, essence, consciousness, foundational “being”. |
| other | Does not fit any row, or dominant sense is not abstract enough for this subtype task. |
""".strip()

SYSTEM_ABSTRACT = f"""{ABSTRACTION_CONTEXT}

{ABSTRACT_TABLE}

Respond with **only** valid JSON (no markdown), shape:
{{"labels": {{"0": "<slug>", "1": "<slug>", ...}}}}
Keys must be string indices "0" … "N-1" matching batch order. Each value must be exactly one of: {", ".join(ABSTRACT_LABEL_SLUGS)}.
"""


CONCRETE_CONTEXT = """
### Combination benchmark — **concrete** lemma pool

These lemmas come from rows with **high concreteness** (concrete pool). Tag each English noun into **one** fine-grained **material / domain** class below (natural vs biological vs human-made branches).
""".strip()

CONCRETE_TABLE = """
| JSON slug | Branch | Description |
| --- | --- | --- |
| a1_natural | A Natural entity — A1 | Celestial, landforms, water, weather, natural materials (sand, ice, …). |
| b1_organism | B Biological — B1 | Plants, animals, fungi (living organisms / typical life-form nouns). |
| b2_body_product | B Biological — B2 | Body parts, eggs, feathers, shells, biological products. |
| c1_tool | C Human artifact — C1 | Tools and utensils. |
| c2_container | C — C2 | Containers, baskets, bottles, cages, … |
| c3_furniture | C — C3 | Furniture and indoor furnishings. |
| c4_architecture | C — C4 | Buildings, bridges, fences, stairs, spatial structures. |
| c5_transport_machine | C — C5 | Vehicles, clocks, cameras, engines, machines. |
| c6_garment | C — C6 | Clothing and wearable accessories. |
| c7_symbol_media | C — C7 | Books, flags, maps, coins, information-bearing objects. |
| c8_food_consumable | C — C8 | Food, drink, consumables (candle, soap, …). |
| other | — | Does not fit any row, or multi-domain / unclear. |
""".strip()

SYSTEM_CONCRETE = f"""{CONCRETE_CONTEXT}

{CONCRETE_TABLE}

Respond with **only** valid JSON (no markdown), shape:
{{"labels": {{"0": "<slug>", "1": "<slug>", ...}}}}
Keys must be string indices "0" … "N-1" matching batch order. Each value must be exactly one of: {", ".join(CONCRETE_LABEL_SLUGS)}.
"""


def build_user_message(lines: list[tuple[int, str]]) -> str:
    body = "\n".join(f"{i}\t{w}" for i, w in lines)
    return (
        "For each numbered lemma, assign exactly one JSON label from the system taxonomy.\n"
        "Do not change indices or spellings.\n\n"
        f"{body}\n\n"
        f'Return: {{"labels": {{"0":"...", ...}}}} with keys "0" through "{len(lines) - 1}".'
    )
