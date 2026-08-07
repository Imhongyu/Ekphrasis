"""Legacy scalar Novelty scoring prompt template."""

NOVELTY_SYSTEM = (
    "You are a creative evaluation expert. Your task is to assess the novelty of a visual creative proposal. "
    "Be objective and rigorous, and provide a concise justification."
)

NOVELTY_TEMPLATE = """## Novelty Scoring

Evaluate the novelty of the following visual creative proposal.

### Task Input
{task_input}

### Creative Proposal
- **Concept Name**: {concept_name}
- **Rationale**: {rationale}
- **Visual Description**: {visual_description}
- **Design Elements**: {design_elements}

### Scoring Rubric (1-5)

| Score | Description |
|------|------|
| 5 | Highly original, with an unusual creative combination or visual metaphor. |
| 4 | Clearly novel, with a meaningful twist on familiar material. |
| 3 | Somewhat novel, but the overall idea remains fairly conventional. |
| 2 | Mostly ordinary, with only minor novelty. |
| 1 | Lacks novelty and relies on obvious or common ideas. |

### Output JSON

```json
{{
    "extracted_features": ["key novelty feature 1", "feature 2"],
    "score": <integer from 1 to 5>,
    "justification": "2-3 sentences explaining the score"
}}
```
"""


def build_novelty_prompt(task_input: str, extracted: dict) -> dict:
    """Build a legacy scalar novelty scoring prompt."""
    design_elements = extracted.get("design_elements", [])
    elements_str = ", ".join(design_elements) if isinstance(design_elements, list) else str(design_elements)

    return {
        "system": NOVELTY_SYSTEM,
        "user": NOVELTY_TEMPLATE.format(
            task_input=task_input,
            concept_name=extracted.get("concept_name", "N/A"),
            rationale=extracted.get("rationale", "N/A"),
            visual_description=extracted.get("visual_description", "N/A"),
            design_elements=elements_str,
        ),
    }
