"""Legacy scalar Adequacy scoring prompt template."""

ADEQUACY_SYSTEM = (
    "You are a visual design evaluator. Your task is to assess visual adequacy: "
    "whether the proposal can be faithfully translated into an actual visual artifact."
)

ADEQUACY_TEMPLATE = """## Adequacy Scoring

Evaluate the visual adequacy of the following creative proposal.

### Task Input
{task_input}

### Creative Proposal
- **Concept Name**: {concept_name}
- **Visual Description**: {visual_description}
- **Design Elements**: {design_elements}

### T2I Image Reference
If a generated image path is provided, also use it as evidence for visual adequacy.
Image path: {t2i_image_path}

### Scoring Rubric (1-5)

| Score | Description |
|------|------|
| 5 | The description is very clear and concrete, and can be translated directly into a high-quality visual artifact. |
| 4 | The description is clear and most elements are implementable, with only minor ambiguity. |
| 3 | The proposal is broadly implementable, but some details are underspecified or difficult. |
| 2 | The description is vague or contains clear implementation obstacles. |
| 1 | The description is too abstract or contradictory to translate into a visual artifact. |

### Output JSON

```json
{{
    "t2i_prompt": "English T2I prompt derived from the visual description",
    "score": <integer from 1 to 5>,
    "justification": "2-3 sentences explaining the score"
}}
```
"""


def build_adequacy_prompt(
    task_input: str, extracted: dict, t2i_image_path: str = "N/A"
) -> dict:
    """Build a legacy scalar adequacy scoring prompt."""
    design_elements = extracted.get("design_elements", [])
    elements_str = ", ".join(design_elements) if isinstance(design_elements, list) else str(design_elements)

    return {
        "system": ADEQUACY_SYSTEM,
        "user": ADEQUACY_TEMPLATE.format(
            task_input=task_input,
            concept_name=extracted.get("concept_name", "N/A"),
            visual_description=extracted.get("visual_description", "N/A"),
            design_elements=elements_str,
            t2i_image_path=t2i_image_path,
        ),
    }
