"""
Shared task normalization for prompt builders.
"""

from __future__ import annotations

import re
from typing import Any


def clean(value: Any) -> str:
    return str(value or "").strip()


def props(task: dict) -> dict:
    return task.get("task_properties", {}) or {}


def source_pair(task: dict) -> tuple[str, str]:
    task_props = props(task)
    sample1 = clean(task_props.get("Sample1") or task_props.get("sample1") or task.get("Sample1"))
    sample2 = clean(task_props.get("Sample2") or task_props.get("sample2") or task.get("Sample2"))
    if sample1 or sample2:
        return sample1, sample2

    combined = clean(
        task_props.get("cob_item")
        or task.get("cob_item")
        or task.get("elements")
        or task.get("concept")
    )
    parts = [
        part.strip()
        for part in re.split(r"\s*(?:\||\+|&| x | X |,| and )\s*", combined, maxsplit=1)
        if part.strip()
    ]
    if len(parts) == 2:
        return parts[0], parts[1]
    return combined, ""


def normalized_task_type_and_concept(task: dict) -> tuple[str, str]:
    """Return display task_type and normalized concept text for concise prompts."""
    task_type = clean(task.get("task_type")).lower()
    task_props = props(task)

    if task_type == "combination":
        sample1, sample2 = source_pair(task)
        source_text = f"{sample1} and {sample2}" if sample2 else sample1
        return "Combination", f"fuse {source_text}".strip()

    if task_type == "transformation":
        sample1, sample2 = source_pair(task)
        subtype = clean(task.get("task_subtype") or task_props.get("task_subtype")).lower()
        if subtype == "material":
            return "Material Transformation", f"show {sample2} as made of {sample1}".strip()
        if subtype in {"temporal", "state"}:
            return "State Transformation", f"show {sample2} in the state of {sample1}".strip()
        if subtype == "contextual":
            context = clean(task_props.get("Sample1_expanded") or sample1)
            return "Contextual Transformation", (
                f"place {sample2} in the context of {context} and let that context reshape it"
            ).strip()
        label = f"{subtype.title()} Transformation" if subtype else "Transformation"
        return label, f"show {sample2} as/in {sample1}".strip()

    if task_type == "adaption":
        brief = clean(
            task_props.get("task_breif")
            or task_props.get("task_brief")
            or task.get("task_breif")
            or task.get("task_brief")
        )
        return "Adaption", brief

    concept = clean(
        task_props.get("abs_concept")
        or task.get("abs_concept")
        or task.get("concept")
        or task.get("Sample1")
    )
    return "Abstraction", concept


def expanded_generation_brief(task: dict) -> str:
    """Return a task-type-aware English brief for the generation prompt."""
    task_type, concept = normalized_task_type_and_concept(task)
    raw_task_type = clean(task.get("task_type")).lower()
    task_props = props(task)

    if raw_task_type == "abstraction":
        return f'Turn the abstract concept "{concept}" into a visual idea and image description.'

    if raw_task_type == "combination":
        sample1, sample2 = source_pair(task)
        if sample1 and sample2:
            return (
                f'Fuse the concepts or objects "{sample1}" and "{sample2}" '
                "into one unified visual idea and image description."
            )
        return f'Fuse the concepts or objects in "{concept}" into one unified visual idea and image description.'

    if raw_task_type == "transformation":
        sample1, sample2 = source_pair(task)
        subtype = clean(task.get("task_subtype") or task_props.get("task_subtype")).lower()
        label = task_type.lower()
        if subtype == "material" and sample1 and sample2:
            return (
                f"Complete the {label} task: show a {sample2} made of {sample1}, "
                "and create a visual idea and image description."
            )
        return f"Complete the {label} task: {concept}, and create a visual idea and image description."

    if raw_task_type == "adaption":
        return f"Create a visual idea and image description based on the following design request: {concept}"

    return f"Create a visual idea and image description based on this brief: {concept}"


def build_concise_generation_user_prompt(task: dict) -> str:
    task_type, concept = normalized_task_type_and_concept(task)
    brief = expanded_generation_brief(task)
    if task_type == "Adaption":
        visual_target = (
            "describe only what is literally visible in one visual deliverable or representative static frame"
        )
    else:
        visual_target = "describe only what is literally visible in a single static frame"

    return f"""## Task Type: {task_type}

### Brief
{brief}

### Output Format
Output exactly two labeled blocks, nothing else.

**1. Core Idea** (one sentence, ~25 words): the visual metaphor - the concrete carrier and the key state or action linking it to the brief. No lighting, color, or atmosphere here.

**2. Visual Description** (100-140 words): {visual_target}. Bind every descriptive attribute (color, light, texture, mood word) to a specific named element. Do not explain what the metaphor means.
"""
