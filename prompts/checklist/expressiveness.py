"""
Prompt for generating an expressiveness checklist from a task brief.
"""

from __future__ import annotations

from prompts.checklist.usefulness import _clean, _props, _source_pair
from prompts.task_normalization import normalized_task_type_and_concept


EXPRESSIVENESS_CHECKLIST_SYSTEM = (
    "You write pairwise checklist questions for comparing two Visual Descriptions. "
    "Annotators will see two descriptions, but you will not. Questions must be "
    "general, comparative, and usable without assuming that the image contains "
    "a particular person, action, object, or style unless the task requires it."
)

EXPRESSIVENESS_FORMAT_SYSTEM = (
    "You are a JSON formatting assistant. You must output only valid JSON, "
    "with no markdown fences and no extra commentary."
)

EXPRESSIVENESS_CORE_DEFINITION = (
    "Expressiveness = whether the Visual Description gives enough specific visual "
    "information that two readers would imagine nearly the same image."
)

COMMON_FAILURE_MODES = (
    "Common expressiveness differences include physical-carrier depiction, "
    "spatial-relation density, attribute-binding density, and element-level specificity."
)

EXPRESSIVENESS_SCHEMA = """{
  "expressiveness_checklist": [
    "[Inspects: Visual Description] Which description ...?",
    "[Inspects: Visual Description] Which description ...?",
    "[Inspects: Visual Description] Which description ...?"
  ]
}"""


def _expressiveness_task_context(task: dict) -> str:
    """Describe the task-specific object that most needs concrete visualization."""
    task_type = str(task.get("task_type") or "").strip().lower()
    sample1, sample2 = _source_pair(task)

    if task_type == "combination":
        return (
            "## Task Context\n"
            f"This is a **combination** task: fusing **{sample1}** and **{sample2}**. "
            "The visual element that most needs concrete presentation is the **fused entity itself** - "
            "its form, structure, and material qualities. If the description only depicts the two source objects separately, "
            "without showing what the fused result actually looks like, it cannot pass expressiveness evaluation no matter how vivid those separate descriptions are."
        )

    if task_type == "abstraction":
        props = _props(task)
        concept = _clean(props.get("abs_concept") or task.get("concept") or task.get("Sample1"))
        return (
            "## Task Context\n"
            f"This is an **abstraction** task: visualizing the concept **'{concept}'**. "
            "The visual element that most needs concrete presentation is the **physical carrier** used to express the concept - "
            "the actual scene, object, or situation in the image. If the description only explains how the metaphor relates to the concept, "
            "without showing what the image itself looks like, it cannot pass expressiveness evaluation."
        )

    if task_type == "transformation":
        subtype = str(task.get("task_subtype") or "").strip().lower()
        if subtype == "material":
            return (
                "## Task Context\n"
                f"This is a **material transformation** task: presenting **{sample2}** in the material of **{sample1}**. "
                "The visual element that most needs concrete presentation is the **transformed object** - "
                "how the new material reshapes its silhouette, surface, and structural details, and which concrete visual cues reveal that material's properties."
            )
        if subtype == "temporal":
            return (
                "## Task Context\n"
                f"This is a **temporal transformation** task: **{sample2}** in the temporal state of **'{sample1}'**. "
                "The visual element that most needs concrete presentation is the **object in its transformed temporal state** - "
                "its changed form, surface, and structural condition, with concrete visual cues that show the temporal state's characteristics."
            )
        if subtype == "contextual":
            context = _clean(_props(task).get("Sample1_expanded") or sample1)
            return (
                "## Task Context\n"
                f"This is a **contextual transformation** task: placing **{sample2}** in the context of **'{context}'**. "
                "The visual element that most needs concrete presentation is the **object reshaped by the context** - "
                "both how the object itself changes and how its relationship to the context is visually shown."
            )

    if task_type == "adaption":
        return (
            "## Task Context\n"
            "This is an **adaption** task based on a design brief. The visual element that most needs concrete presentation is "
            "the **entire intended image** - subject, composition, color, lighting, and all brief-required elements - "
            "at a level concrete enough to guide execution."
        )

    raise ValueError(f"Unknown task: {task}")


def build_expressiveness_checklist_generation_prompt(task: dict) -> dict:
    task_type, concept = normalized_task_type_and_concept(task)
    concept = _clean(task.get("brief")) or concept
    task_type = _clean(task.get("task_type_label")) or task_type
    task_context = _expressiveness_task_context(task)
    user = f"""Generate exactly 3 pairwise checklist questions for judging Expressiveness.

Brief: {concept}
Task type: {task_type}

{task_context}

Expressiveness = whether the Visual Description provides enough specific visible information that two readers would imagine nearly the same image.

Use the following three fixed facets, one question per facet:
1. Visual grounding: Which description presents an actual drawable image rather than explaining meaning, feeling, or intent? Do not ask about position, size, or relations in this item.
2. Spatial organization: Which description more clearly specifies where the main elements are, including position, scale, foreground/background, or adjacency?
3. Appearance specificity: Which description binds concrete shape, color, material, texture, or surface details to named visible elements?

Rules:
- Each item must be a single comparative question.
- Each item must start with "[Inspects: Visual Description]".
- Do not score brief fit, usefulness, novelty, originality, or aesthetic quality.
- You may reuse words explicitly present in the brief, but do not invent concrete response content.
- Do not assume that the image contains a particular person, action, object, expression, or style unless the brief explicitly requires it.
- Do not include examples, parentheticals, explanations, or references to "A" or "B".
- The three questions must be clearly non-redundant and must map to the three fixed facets above.

Output a numbered list with exactly 3 items."""
    return {"system": EXPRESSIVENESS_CHECKLIST_SYSTEM, "user": user}


def build_expressiveness_checklist_format_prompt(task: dict, draft_text: str) -> dict:
    user = f"""Convert the draft Expressiveness checklist into strict JSON.

## Task Brief
{normalized_task_type_and_concept(task)[0]} task.

## Brief
{normalized_task_type_and_concept(task)[1]}

{_expressiveness_task_context(task)}

## Draft Checklist Content
{draft_text}

## Formatting Rules
- Preserve the intended meaning of the draft.
- Output exactly 3 expressiveness checklist items.
- Each item must start with "[Inspects: Visual Description]".
- The three items must correspond, in order, to: visual grounding, spatial organization, and appearance specificity.
- Each item must be a single comparative question beginning with "Which description".
- You may reuse words explicitly present in the brief, but do not invent concrete response content.
- Do not include examples, parentheticals, explanations, or multi-clause conditions.
- Do not mention "Description A", "Description B", "A says", or "B says".
- Do not assume a specific person, action, object, expression, or style unless the brief explicitly requires it.
- The first item must ask about actual drawable image vs. meaning/feeling/intent, and must not ask about position, size, or relation.
- The second item must ask about position, scale, foreground/background, adjacency, or other spatial relations.
- Do not ask yes/no questions.
- Exclude brief fit, usefulness, novelty, originality, aesthetic quality, and writing quality.
- Output only valid JSON, with no markdown and no commentary.

## JSON Schema
{EXPRESSIVENESS_SCHEMA}
"""
    return {"system": EXPRESSIVENESS_FORMAT_SYSTEM, "user": user}


def build_expressiveness_checklist_prompt(task: dict) -> dict:
    """Backward-compatible alias for the first-stage expressiveness prompt."""
    return build_expressiveness_checklist_generation_prompt(task)
