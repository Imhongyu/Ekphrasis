"""
Pairwise evaluation prompts for Bradley-Terry ranking.
"""

from prompts.checklist.expressiveness import EXPRESSIVENESS_CORE_DEFINITION
from prompts.checklist.usefulness import USEFULNESS_CORE_DEFINITION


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
