"""Prompts for turning ranked cliché clusters into checklist text."""

from __future__ import annotations

import json
from typing import Any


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
