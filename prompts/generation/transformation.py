"""
Transformation generation prompt templates.
"""

from .base import build_system_prompt
from prompts.task_normalization import build_concise_generation_user_prompt


def _format_constraints(constraints: object) -> str:
    if isinstance(constraints, str):
        text = constraints.strip()
        return text if text else "(No additional constraints)"
    if isinstance(constraints, list):
        items = [str(item).strip() for item in constraints if str(item).strip()]
        return "\n".join(f"- {item}" for item in items) if items else "(No additional constraints)"
    return "(No additional constraints)"


def build_transformation_prompt(task: dict) -> dict:
    """
    Build prompt for material, temporal, and contextual transformation tasks.
    """
    return {
        "system": build_system_prompt(),
        "user": build_concise_generation_user_prompt(task),
    }
