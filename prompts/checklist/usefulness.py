"""
Prompt for generating a usefulness checklist from a task brief.
"""

from __future__ import annotations

import re
from typing import Any

from prompts.task_normalization import normalized_task_type_and_concept


USEFULNESS_CHECKLIST_SYSTEM = (
    "You write pairwise checklist questions for comparing two visual ideas. "
    "Annotators will see two responses, but you will not. Questions must be "
    "general, comparative, and usable without assuming any specific content in the responses."
)

USEFULNESS_FORMAT_SYSTEM = (
    "You are a JSON formatting assistant. You must output only valid JSON, "
    "with no markdown fences and no extra commentary."
)

USEFULNESS_CORE_DEFINITION = (
    "Usefulness = whether the idea truly maps to this brief, rather than being generic."
)

USEFULNESS_SCHEMA = """{
  "usefulness_checklist": [
    "[Inspects: Core Idea] Which response ...?",
    "[Inspects: Core Idea] Which response ...?",
    "[Inspects: Core Idea] Which response ...?"
  ]
}"""

def _props(task: dict) -> dict:
    return task.get("task_properties", {}) or {}


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _constraints_text(task: dict) -> str:
    constraints = _props(task).get("constraints") or task.get("constraints") or []
    if isinstance(constraints, str):
        text = constraints.strip()
        return text if text else "(none)"
    if isinstance(constraints, list):
        items = [_clean(item) for item in constraints if _clean(item)]
        return "\n".join(f"- {item}" for item in items) if items else "(none)"
    return "(none)"


def _source_pair(task: dict) -> tuple[str, str]:
    props = _props(task)
    sample1 = _clean(props.get("Sample1") or props.get("sample1") or task.get("Sample1"))
    sample2 = _clean(props.get("Sample2") or props.get("sample2") or task.get("Sample2"))
    if sample1 or sample2:
        return sample1, sample2

    combined = _clean(props.get("cob_item") or task.get("cob_item") or task.get("elements") or task.get("concept"))
    parts = [p.strip() for p in re.split(r"\s*(?:\||\+|&| x | X |,| and )\s*", combined, maxsplit=1) if p.strip()]
    if len(parts) == 2:
        return parts[0], parts[1]
    return combined, ""


def _task_header(task: dict) -> list[str]:
    lines = [
        f"Task ID: {task.get('task_id', '')}",
        f"Task type: {task.get('task_type', '')}",
    ]
    subtype = _clean(task.get("task_subtype"))
    if subtype:
        lines.append(f"Task subtype: {subtype}")
    return lines


def format_abstraction_brief(task: dict) -> str:
    """Turn an abstraction task into a concise brief for evaluation prompts."""
    concept = _clean(_props(task).get("abs_concept") or task.get("abs_concept") or task.get("concept"))
    lines = _task_header(task)
    lines.extend(
        [
            "",
            "Design brief (abstraction):",
            f"Design a visual concept that expresses the abstract concept: {concept}.",
            "The required operation is visualizing an abstract concept through a concrete visual carrier, such as an object, scene, relationship, or action whose meaning maps to the target concept.",
        ]
    )
    return "\n".join(lines)


def format_combination_brief(task: dict) -> str:
    """Turn a combination task into a concise brief for evaluation prompts."""
    sample1, sample2 = _source_pair(task)
    source_text = f"{sample1} and {sample2}" if sample2 else sample1
    lines = _task_header(task)
    lines.extend(
        [
            "",
            "Design brief (combination):",
            f"Fuse the source objects - {source_text} - into one coherent visual entity.",
            "The required operation is fusion: producing a new single entity in which both source objects jointly participate in structure, function, or form.",
        ]
    )
    return "\n".join(lines)


def format_transformation_brief(task: dict) -> str:
    """Turn a transformation task into a concise brief for evaluation prompts."""
    sample1, sample2 = _source_pair(task)
    subtype = _clean(task.get("task_subtype")).lower()
    lines = _task_header(task)
    lines.append("")
    if subtype == "material":
        lines.extend(
            [
                "Design brief (material transformation):",
                f"Re-present {sample2} as if it were made of {sample1}.",
                "The required operation is material transformation: the physical properties of the new material should reconstruct the target object rather than merely cover its surface.",
            ]
        )
    elif subtype == "temporal":
        lines.extend(
            [
                "Design brief (temporal transformation):",
                f"Re-present {sample2} in the temporal state of \"{sample1}\".",
                "The required operation is temporal transformation: the temporal state should substantially reshape the object's form, structure, or constitution.",
            ]
        )
    elif subtype == "contextual":
        lines.extend(
            [
                "Design brief (contextual transformation):",
                f"Place {sample2} within the context of \"{sample1}\" and let that context reshape it.",
                "The required operation is contextual transformation: the rules of the context should rewrite the object's mode of existence rather than merely provide a background.",
            ]
        )
    else:
        lines.extend(["Design brief (transformation):", f"Transform {sample2} according to {sample1}."])
    return "\n".join(lines)


def format_adaption_brief(task: dict) -> str:
    """Turn an adaption task into a concise brief for evaluation prompts."""
    props = _props(task)
    task_brief = _clean(
        props.get("task_breif")
        or props.get("task_brief")
        or task.get("task_breif")
        or task.get("task_brief")
    )
    constraints = _constraints_text(task)
    lines = _task_header(task)
    lines.extend(["", "Design brief (adaption):", task_brief])
    if constraints != "(none)":
        lines.extend(["", "Explicit constraints:", constraints])
    return "\n".join(lines)


def format_usefulness_brief(task: dict) -> str:
    """Dispatch usefulness brief formatter by task_type."""
    task_type = str(task.get("task_type") or "").strip().lower()
    if task_type == "combination":
        return format_combination_brief(task)
    if task_type == "transformation":
        return format_transformation_brief(task)
    if task_type == "adaption":
        return format_adaption_brief(task)
    return format_abstraction_brief(task)


def _build_pairwise_usefulness_prompt(task: dict) -> str:
    task_type, concept = normalized_task_type_and_concept(task)
    concept = _clean(task.get("brief")) or concept
    task_type = _clean(task.get("task_type_label")) or task_type
    return f"""Generate exactly 3 pairwise checklist questions for judging Usefulness.

Brief: {concept}
Task type: {task_type}

Usefulness = whether the Core Idea truly satisfies this brief, rather than being generic.

Use the following three fixed facets, one question per facet:
1. Brief fit: Which response targets the requested concept, object, audience, or deliverable more specifically?
2. Operation completion: Which response better performs the required creative operation for this task type?
3. Constraint-context fit: Which response better respects the stated medium, constraints, audience, or use context?

Rules:
- Each item must be a single comparative question.
- Each item must start with "[Inspects: Core Idea]".
- Do not mention novelty, originality, surprise, visual vividness, beauty, or writing quality.
- You may reuse words explicitly present in the brief, but do not invent concrete response content.
- Do not assume that either response contains a particular object, action, person, expression, or style unless the brief explicitly requires it.
- Do not include examples, parentheticals, explanations, or references to "A" or "B".
- The three questions must be clearly non-redundant and must map to the three fixed facets above.

Output a numbered list with exactly 3 items."""


def _build_pairwise_usefulness_prompt_from_text(task_or_question: str) -> str:
    return f"""Generate exactly 3 pairwise checklist questions for judging Usefulness.

Brief: {task_or_question}

Usefulness = whether the Core Idea truly satisfies this brief, rather than being generic.

Use the following three fixed facets, one question per facet:
1. Brief fit: Which response targets the requested concept, object, audience, or deliverable more specifically?
2. Operation completion: Which response better performs the required creative operation?
3. Constraint-context fit: Which response better respects the stated medium, constraints, audience, or use context?

Rules:
- Each item must be a single comparative question.
- Each item must start with "[Inspects: Core Idea]".
- Do not mention novelty, originality, surprise, visual vividness, beauty, or writing quality.
- You may reuse words explicitly present in the brief, but do not invent concrete response content.
- Do not assume that either response contains a particular object, action, person, expression, or style unless the brief explicitly requires it.
- Do not include examples, parentheticals, explanations, or references to "A" or "B".
- The three questions must be clearly non-redundant and must map to the three fixed facets above.

Output a numbered list with exactly 3 items."""


def _legacy_pairwise_usefulness_prompt(task: dict) -> str:
    task_type, concept = normalized_task_type_and_concept(task)
    return f"""## Task
{task_type} task. Each response is judged by its Core Idea.

## Brief
{concept}

## Scoring
**Pairwise**: A-better / tie / B-better. Items must probe gradable dimensions where two competent responses plausibly differ. Items that almost always tie are useless.

## Definition
Usefulness = whether the carrier maps specifically to the brief above, without leaning on text-in-image or forced verbal chains.

## Rules
1. Output **exactly 3 items**.
2. Each item phrased comparatively: "Which response's X is more / closer to / further from Y?" - never "Does response X do Y?".
3. Each item probes exactly one of these fixed facets: (a) brief fit, (b) operation completion, (c) constraint-context fit.
4. Each item starts with `[Inspects: Core Idea]`.
5. **Forbidden comparators**: better, more effective, more compelling, higher quality. Use specific gradable comparators: "more specifically encodes", "further from", "with fewer inferential steps", "more structurally committed than".
6. Do not mention novelty, originality, visual vividness, beauty, or writing quality.

## Output Format
Numbered list. One line per item."""


def build_usefulness_checklist_generation_prompt(task_or_question: dict | str) -> dict:
    """Build the task-specific draft-generation prompt."""
    if isinstance(task_or_question, str):
        user = _build_pairwise_usefulness_prompt_from_text(task_or_question)
        return {"system": USEFULNESS_CHECKLIST_SYSTEM, "user": user}

    task = task_or_question
    user = _build_pairwise_usefulness_prompt(task)
    return {"system": USEFULNESS_CHECKLIST_SYSTEM, "user": user}


def build_usefulness_checklist_format_prompt(task: dict, draft_text: str) -> dict:
    """Build the second-stage prompt that formats a usefulness draft as strict JSON."""
    brief = format_usefulness_brief(task)
    _task_type, concept = normalized_task_type_and_concept(task)
    concept = _clean(task.get("brief")) or concept
    user = f"""Convert the draft Usefulness checklist into strict JSON.

## Task Brief
{brief}

## Draft Checklist Content
{draft_text}

## Formatting Rules
- Preserve the intended meaning of the draft.
- Output exactly 3 usefulness checklist items.
- Each item must start with "[Inspects: Core Idea]".
- The three items must correspond, in order, to: brief fit, operation completion, and constraint-context fit.
- Each item must be a single comparative question beginning with "Which response".
- You may reuse words explicitly present in the brief, but do not invent concrete response content.
- Do not include examples, parentheticals, explanations, or multi-clause conditions.
- Do not mention "Response A", "Response B", "A says", or "B says".
- Do not assume a specific object, action, person, expression, or style unless the brief explicitly requires it.
- Do not ask yes/no questions.
- Exclude novelty, originality, visual vividness, aesthetic quality, and writing quality.
- Output only valid JSON, with no markdown and no commentary.

## JSON Schema
{USEFULNESS_SCHEMA}
"""
    return {"system": USEFULNESS_FORMAT_SYSTEM, "user": user}


def build_usefulness_checklist_prompt(task_or_question: dict | str) -> dict:
    """Backward-compatible alias for the first-stage usefulness prompt."""
    return build_usefulness_checklist_generation_prompt(task_or_question)
