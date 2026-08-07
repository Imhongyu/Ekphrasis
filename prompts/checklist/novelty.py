"""
Prompt for generating a novelty checklist from a task brief.
"""

from __future__ import annotations

from prompts.task_normalization import normalized_task_type_and_concept


NOVELTY_CHECKLIST_SYSTEM = (
    "You write pairwise checklist questions for comparing two Core Ideas on Novelty. "
    "Annotators will see two ideas, but you will not. Questions must compare distance "
    "from common task-specific patterns and must not invent candidate content."
)

NOVELTY_FORMAT_SYSTEM = (
    "You are a JSON formatting assistant. You must output only valid JSON, "
    "with no markdown fences and no extra commentary."
)

NOVELTY_SCHEMA = """{
  "novelty_checklist": [
    "[Inspects: Core Idea] Which response ...?",
    "[Inspects: Core Idea] Which response ...?",
    "[Inspects: Core Idea] Which response ...?"
  ]
}"""


def _clean(value: object) -> str:
    return str(value or "").strip()


def _cliche_context(task: dict) -> str:
    profile = (
        task.get("cliche_profile")
        or (task.get("raw_task") or {}).get("cliche_profile")
        or {}
    )
    ranked = profile.get("ranked_cliches") or []
    lines: list[str] = []
    for item in ranked[:5]:
        name = _clean(item.get("cliche_name"))
        category = _clean(item.get("category"))
        description = _clean(item.get("description"))
        if name or description:
            bits = [bit for bit in [name, category, description] if bit]
            lines.append("- " + " | ".join(bits))
    if not lines:
        return "No cliche profile is available; the first item should ask whether the response avoids the most obvious symbols, tropes, or scenes for this brief."
    return "\n".join(lines)


def build_novelty_checklist_generation_prompt(task: dict) -> dict:
    task_type, concept = normalized_task_type_and_concept(task)
    concept = _clean(task.get("brief")) or concept
    task_type = _clean(task.get("task_type_label")) or task_type
    cliche_context = _cliche_context(task)
    user = f"""Generate exactly 3 pairwise checklist questions for judging Novelty.

Brief: {concept}
Task type: {task_type}

Novelty = whether the Core Idea departs from common task-specific visual patterns while still addressing the brief.

Task-specific cliche profile:
{cliche_context}

Use the following three fixed facets, one question per facet:
1. Cliche distance: Which response better avoids the central patterns in the cliche profile?
2. Source-domain shift: Which response draws its central inspiration from a less expected source domain for this brief?
3. Perspective or relation shift: Which response uses a less common perspective, relation, role arrangement, or conceptual angle for "{concept}"?

Rules:
- Each item must be a single comparative question.
- Each item must start with "[Inspects: Core Idea]".
- Do not score brief fit, visual vividness, writing quality, or aesthetic polish.
- You may reuse words explicitly present in the brief or cliche profile, but do not invent concrete response content.
- The first item may summarize at most 1-2 short cliche names; do not include a long list.
- Do not include examples, parentheticals, explanations, or references to "A" or "B".
- The three questions must be clearly non-redundant and must map to the three fixed facets above.

Output a numbered list with exactly 3 items."""
    return {"system": NOVELTY_CHECKLIST_SYSTEM, "user": user}


def build_novelty_checklist_format_prompt(task: dict, draft_text: str) -> dict:
    task_type, concept = normalized_task_type_and_concept(task)
    concept = _clean(task.get("brief")) or concept
    cliche_context = _cliche_context(task)
    user = f"""Convert the draft Novelty checklist into strict JSON.

## Task
{task_type} task.

## Brief
{concept}

## Cliché Profile Reference
{cliche_context}

## Draft Checklist Content
{draft_text}

## Formatting Rules
- Preserve the intended meaning of the draft.
- Output exactly 3 novelty checklist items.
- Each item must start with "[Inspects: Core Idea]".
- The three items must correspond, in order, to: cliche distance, source-domain shift, and perspective or relation shift.
- Each item must be a single comparative question beginning with "Which response".
- You may reuse words explicitly present in the brief or cliche profile, but do not invent concrete response content.
- The first item may summarize at most 1-2 short cliche names; do not include a long list.
- Do not include examples, parentheticals, explanations, or multi-clause conditions.
- Do not mention "Response A", "Response B", "A says", or "B says".
- Do not ask yes/no questions.
- Exclude brief fit, usefulness, visual vividness, aesthetic quality, and writing quality.
- Output only valid JSON, with no markdown and no commentary.

## JSON Schema
{NOVELTY_SCHEMA}
"""
    return {"system": NOVELTY_FORMAT_SYSTEM, "user": user}


def build_novelty_checklist_prompt(task: dict) -> dict:
    """Backward-compatible alias for the first-stage novelty prompt."""
    return build_novelty_checklist_generation_prompt(task)
