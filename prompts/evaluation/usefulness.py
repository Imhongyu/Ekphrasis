"""
Usefulness evaluation prompt (English).
Callers should pass the model's idea text as `model_output` (not visual_description).
"""

from prompts.checklist.expressiveness import EXPRESSIVENESS_CORE_DEFINITION
from prompts.checklist.usefulness import USEFULNESS_CORE_DEFINITION
from prompts.evaluation.base import CHECKLIST_SCORING_RUBRIC


CHECKLIST_EVAL_SYSTEM = (
    "You are a careful evaluator. You score a written response against a fixed checklist "
    "using a fixed rubric. You do not judge the response's overall quality; you only score "
    "each checklist item on its own terms. Output valid JSON only."
)

USEFULNESS_EVAL_SYSTEM = CHECKLIST_EVAL_SYSTEM


def _format_checklist(items: list) -> str:
    if not items:
        return "(none)"
    lines = []
    for i, item in enumerate(items, start=1):
        lines.append(f"{i}. {item}")
    return "\n".join(lines)


def build_checklist_evaluation_prompt(
    *,
    question: str,
    dimension: str,
    checklist_items: list,
    model_output: str,
) -> dict:
    checklist_text = _format_checklist(list(checklist_items or []))
    dimension_label = dimension.strip().lower()
    title = dimension_label.capitalize()
    if dimension_label == "expressiveness":
        definition = EXPRESSIVENESS_CORE_DEFINITION
        brief_section = ""
        task_scope = (
            "For expressiveness, score solely on whether the response renders its own proposed "
            "visual concept into concrete, unambiguous visual language. Do **not** penalize or "
            "reward task-fit; task-fit is evaluated separately under usefulness."
        )
    else:
        definition = USEFULNESS_CORE_DEFINITION
        brief_section = f"""## Brief
{question}

"""
        task_scope = (
            "For usefulness, use the brief to judge task fit: communication goal, constraints, "
            "audience, medium or format, and required source concepts."
        )

    user = f"""You are an evaluation expert. Your job is to assess the **{dimension_label}** of a written visual-concept response.

## Dimension Definition (Anchor)
{definition}

## Evaluation Scope
{task_scope}

Score strictly on what is explicitly present in the response text. Do not infer unstated intent. If a checklist item asks about something the response did not address, score it 0, not "N/A".

{brief_section}## {title} Checklist Items (Operationalization)
The following checklist items operationalize the definition above for this specific case. Score each item on its own terms. If an item appears to contradict or fall outside the definition, still score it as written, but mention the drift and lower your confidence in the rationale.

{checklist_text}

## Response to Evaluate
{model_output}

{CHECKLIST_SCORING_RUBRIC}

## Output Format
For each checklist item, return:
- `item_index`: the 1-based checklist item number;
- `item`: the verbatim checklist item text;
- `score`: an integer from 0 to 3;
- `evidence_quote`: a short verbatim span from the response supporting the score, or `null` when the score is 0 because no evidence exists. Escape any double quotes inside the quote so the JSON remains valid;
- `rationale`: one sentence tying the quote, or the absence of a quote, to the item.

Return **only** valid JSON (no markdown, no other text), exactly in this shape:

{{
  "dimension": "{dimension_label}",
  "per_item_scores": [
    {{
      "item_index": 1,
      "item": "verbatim checklist item text",
      "score": 0,
      "evidence_quote": null,
      "rationale": "one sentence"
    }},
    ...
  ],
  "total_score": 0,
  "max_score": 0
}}

Set **dimension** to "{dimension_label}". Set **max_score** to **3 × (number of checklist items)**. Set **total_score** to the **sum** of all item scores.
"""
    return {"system": CHECKLIST_EVAL_SYSTEM, "user": user}


def build_usefulness_evaluation_prompt(
    question: str,
    usefulness_checklist: list,
    model_output: str,
) -> dict:
    return build_checklist_evaluation_prompt(
        question=question,
        dimension="usefulness",
        checklist_items=usefulness_checklist,
        model_output=model_output,
    )
