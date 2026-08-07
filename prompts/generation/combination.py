"""Combination generation prompt template."""

from .base import build_system_prompt
from prompts.task_normalization import build_concise_generation_user_prompt


def build_combination_prompt(task: dict) -> dict:
    """Build a prompt for a combination task."""
    return {
        "system": build_system_prompt(),
        "user": build_concise_generation_user_prompt(task),
    }
