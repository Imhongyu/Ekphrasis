"""Prompt templates used for idea atoms, graph summaries and pairwise judging."""

import json
from typing import Any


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


PROFILE_SUMMARY_SYSTEM = (
    "You summarize recurring visual cliches that multiple LLMs use for the same task "
    "into checklist text that human annotators can understand. Return valid JSON only. "
    "Write every output string in English. Do not use Chinese characters, bilingual labels, "
    "or Chinese punctuation."
)

PROFILE_SUMMARY_SCHEMA = """{
  "ranked_cliches": [
    {
      "rank": 1,
      "cliche_name": "...",
      "category": "paradigm|motif|mechanism|purpose|concept|audience",
      "description": "...",
      "typical_example": "...",
      "detection_criteria": ["...", "...", "..."],
      "why_cliched": "...",
      "score": 0.81,
      "model_coverage": "3/3",
      "response_coverage": "9/15"
    }
  ],
  "checklist_first_item": "[Inspects: Core Idea] Which response better avoids the LLM population's common visual cliches for this task while still answering the brief?\nCommon cliches include:\n1. Cliche name: one sentence explaining how this pattern is used for this specific brief.\n2. Cliche name: one sentence explaining how this pattern is used for this specific brief.\n3. Cliche name: one sentence explaining how this pattern is used for this specific brief.\n4. Cliche name: one sentence explaining how this pattern is used for this specific brief.\n5. Cliche name: one sentence explaining how this pattern is used for this specific brief."
}"""


def build_profile_summary_prompt(
    *,
    task_brief: str,
    clusters: list[dict[str, Any]],
    max_clusters: int = 6,
) -> dict[str, str]:
    payload = json.dumps(clusters[:max_clusters], ensure_ascii=False, indent=2)
    user = f"""Generate a human-readable cliche profile for the following creative task.

Task brief:
{task_brief}

Ranked graph clusters:
{payload}

Return:
- ranked_cliches: concise descriptions of the highest-ranked cliches. Each entry must explain how the pattern is used to answer this specific brief, not merely define the phrase.
- checklist_first_item: one item that can be inserted directly into the Novelty checklist. It must include a pairwise comparison question and an explained list of common cliches.

Checklist item requirements:
- Every string in the JSON must be English only.
- Do not output Chinese characters, Chinese punctuation, or bilingual Chinese-English labels.
- If the input clusters contain non-English text or Chinese characters, translate,
  romanize, or describe them in English; never copy the original characters into
  the JSON.
- Prefer concrete recurring visual carriers and operations: motifs, mechanisms, and visual concepts.
- Avoid turning broad intended meanings into checklist cliches. For example, "despair depiction" or "convey desperation" is too generic unless it is tied to a specific repeated visual carrier or action.
- The first line must start with "[Inspects: Core Idea]".
- The first line must ask which response better avoids this task's common LLM-population visual cliches while still answering the brief.
- The second line must be: "Common cliches include:"
- Then list up to 5 cliches in ranked order; if fewer than 5 are available, list all available cliches.
- Each cliche must use this format: "1. <cliche name>: <one sentence explaining how this pattern is used for this specific brief>."
- Each explanation must explicitly connect to the brief: state the repeated visual/conceptual move and what role it plays in the task.
- Use task-facing language such as "uses X to express/solve/represent Y" or "turns the brief requirement Y into X".
- Good example: "Celebrating diversity: turns an LGBTQ identity theme into rainbow figures or multi-identity symbols, using visible multiplicity to communicate affirmation and inclusion."
- Bad example: "Celebrating diversity means showing many identities." This is too generic.
- Do not only repeat the cliche name, and do not give dictionary-style definitions.
- The list should let annotators understand the task-specific cliches without opening the graph.
- You may say "multiple models repeatedly use..." in plain language, but do not mention internal graph terms such as nodes, edges, Leiden, PageRank, centrality, or embeddings.
- Keep checklist_first_item concise, ideally under 220 English words.

JSON schema:
{PROFILE_SUMMARY_SCHEMA}
"""
    return {"system": PROFILE_SUMMARY_SYSTEM, "user": user}


USEFULNESS_CORE_DEFINITION = (
    "Usefulness = whether the idea truly maps to this brief, rather than being generic."
)

EXPRESSIVENESS_CORE_DEFINITION = (
    "Expressiveness = whether the Visual Description gives enough specific visual "
    "information that two readers would imagine nearly the same image."
)

PAIRWISE_EVAL_SYSTEM = (
    "You are a careful pairwise evaluator. Compare two written responses for one fixed "
    "evaluation dimension. Judge only the text provided. Prefer tie when the evidence "
    "does not show a clear dimension-relevant difference. Output valid JSON only."
)


NOVELTY_CORE_DEFINITION = (
    "Novelty measures whether the response proposes a meaningfully original visual concept, "
    "relationship, metaphor, composition, or representational strategy. A novel response avoids "
    "generic stock imagery, obvious restatements of the brief, and template-like visual ideas."
)


NOVELTY_CHECKLIST_ITEMS = [
    "The response introduces a non-obvious visual concept or metaphor rather than restating the brief.",
    "The response combines elements in a distinctive way that would make the output recognizable.",
    "The response avoids generic stock-illustration tropes unless it adds a specific twist.",
    "The response contains enough concrete detail to distinguish the idea from common alternatives.",
]


def dimension_definition(dimension: str) -> str:
    label = dimension.strip().lower()
    if label == "expressiveness":
        return EXPRESSIVENESS_CORE_DEFINITION
    if label == "novelty":
        return NOVELTY_CORE_DEFINITION
    return USEFULNESS_CORE_DEFINITION


def default_checklist_items(dimension: str) -> list[str]:
    if dimension.strip().lower() == "novelty":
        return list(NOVELTY_CHECKLIST_ITEMS)
    return []


def _format_checklist(items: list[str]) -> str:
    if not items:
        return "(none)"
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, start=1))


def build_pairwise_evaluation_prompt(
    *,
    question: str,
    dimension: str,
    checklist_items: list[str],
    response_a: str,
    response_b: str,
) -> dict:
    label = dimension.strip().lower()
    definition = dimension_definition(label)
    checklist_text = _format_checklist(checklist_items or default_checklist_items(label))
    brief_section = ""
    if label in {"usefulness", "novelty"}:
        brief_section = f"""## Brief
{question}

"""
    elif label == "expressiveness" and question:
        brief_section = f"""## Task Context
{question}

Use this context only to understand what kind of visual object, scene, or deliverable
the description is trying to make concrete. Do not score task fit here.

"""
    scope = {
        "usefulness": (
            "For usefulness, use the brief to judge task fit, communication goal, constraints, "
            "audience, medium or format, and required source concepts. Do not reward novelty, "
            "visual vividness, elegant prose, or originality unless it directly improves task fit. "
            "If one response more clearly fits the brief or completes the required operation without "
            "substantially violating constraints, that is enough to choose it over a weaker response."
        ),
        "expressiveness": (
            "For expressiveness, do not use the brief for task-fit scoring. Compare only how well "
            "each response renders its own visual concept into concrete, unambiguous visual language. "
            "Use the task context only to identify the intended visual target: for Combination, look for "
            "a drawable fused entity rather than separately described sources; for Transformation, look "
            "for a recognizable object whose altered state or material is visibly specified; for "
            "Adaptation, look for the whole intended deliverable rather than isolated decorative motifs. "
            "Longer text is not better by itself: count a detail only if it improves spatial layout, "
            "visible object relations, bound visual attributes, or single-image renderability. Ignore "
            "ornate adjectives, atmosphere, persuasive phrasing, symbolic explanation, or extra words "
            "that do not make the image more visually determinate."
        ),
        "novelty": (
            "For novelty, use the brief only as context for what would be obvious. Reward explicit, "
            "specific originality in the response text. Do not reward length, fluency, or vivid prose "
            "unless the response actually departs from population-level clichés or stock visual patterns."
        ),
    }.get(label, "Compare the two responses for the requested dimension only.")
    if label == "usefulness":
        decision_policy = (
            '- For usefulness, choose `"A"` or `"B"` when one response is clearly stronger on brief fit, '
            "operation completion, or constraint-context fit, even if both responses are acceptable.\n"
            '- Use `"tie"` only when both responses satisfy the brief similarly, fail the brief similarly, '
            "or have genuinely unresolved tradeoffs with no dominant task-fit advantage."
        )
    else:
        decision_policy = (
            '- Choose `"A"` or `"B"` only when one response is clearly better on dimension-relevant evidence.\n'
            '- Choose `"tie"` when the difference is slight, evidence is mixed, checklist items split without '
            "a dominant winner, both responses satisfy the dimension similarly, or the apparent advantage is "
            "mostly length/prose polish.\n"
            '- If most item-level outcomes are ties or not_applicable, the overall winner should usually be `"tie"`.'
        )
        if label == "expressiveness":
            decision_policy = (
                '- Choose `"A"` or `"B"` when one response gives a more determinate single image: clearer '
                "object structure, spatial layout, visible relations, material/color/texture bindings, or "
                "renderable composition.\n"
                '- Choose `"tie"` when both descriptions would lead to similarly concrete images, both are '
                "similarly vague, they emphasize different but equally drawable visual aspects, or the only "
                "advantage is length, mood words, symbolism, or prose polish.\n"
                '- Do not let a longer response win unless its extra details make the same image easier to draw.\n'
                '- Order-control check: before choosing A or B, verify that the same response would still win '
                "if it appeared in the other position. If the margin is mostly first-read salience, choose tie."
            )

    user = f"""Compare Response A and Response B for **{label}** only.

## Dimension Definition (Anchor)
{definition}

## Evaluation Scope
{scope}

Score strictly from explicit evidence in the response text. Do not infer unstated intent. If evidence is absent, treat it as absent.
Ignore prose polish, rhetorical confidence, and response length unless they change the target dimension itself.

{brief_section}## Checklist Items
Use these items as operational anchors. For each item, pick the better response, or a tie if neither is clearly better.

{checklist_text}

## Response A
{response_a}

## Response B
{response_b}

## Output Rules
Return only valid JSON. Do not include markdown or commentary.
- `winner` must be `"A"`, `"B"`, or `"tie"`.
- `confidence` must be a number from 0 to 1.
- `per_item_outcomes[].winner` must be `"A"`, `"B"`, `"tie"`, or `"not_applicable"`.
- `per_item_outcomes[].confidence` must be a number from 0 to 1.
- `evidence_a` and `evidence_b` must be short verbatim quotes, or `null` if absent.
- Include concise rationales grounded in the quoted text.
{decision_policy}

Expected JSON shape:
{{
  "dimension": "{label}",
  "winner": "A",
  "confidence": 0.0,
  "overall_rationale": "one or two sentences",
  "per_item_outcomes": [
    {{
      "item_index": 1,
      "item": "verbatim checklist item text",
      "winner": "A",
      "confidence": 0.0,
      "evidence_a": "short quote or null",
      "evidence_b": "short quote or null",
      "rationale": "one sentence"
    }}
  ]
}}
"""
    return {"system": PAIRWISE_EVAL_SYSTEM, "user": user}
