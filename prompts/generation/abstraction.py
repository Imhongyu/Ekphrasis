"""
Abstraction generation prompt template.
"""

from .base import build_system_prompt
from prompts.task_normalization import build_concise_generation_user_prompt


def build_abstraction_prompt(task: dict) -> dict:
    """
    Build prompt for abstraction tasks.

    Expected task schema (relevant fields):
    {
      "task_id": "abs_007",
      "task_type": "abstraction",
      "task_subtype": "...",
      "task_properties": {
        "abs_concept": "..."
      }
    }
    """
    return {"system": build_system_prompt(), "user": build_concise_generation_user_prompt(task)}
