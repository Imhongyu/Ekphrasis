"""Legacy scalar Quality scoring prompt template."""

QUALITY_SYSTEM = (
    "You are a visual design evaluator. Your task is to assess the usefulness of a creative proposal: "
    "whether it effectively serves the design goal and target audience."
)

QUALITY_TEMPLATE = """## Quality Scoring

Evaluate the usefulness of the following visual creative proposal.

### Task Input
{task_input}

### Creative Proposal
- **Concept Name**: {concept_name}
- **Rationale**: {rationale}
- **Visual Description**: {visual_description}
- **Design Elements**: {design_elements}
- **Target Audience**: {target_audience}

### Scoring Rubric (1-5)

| Score | Description |
|------|------|
| 5 | The proposal strongly fits the task goal and communicates very effectively to the target audience. |
| 4 | The proposal serves the design goal well and has clear audience appeal. |
| 3 | The proposal broadly satisfies the task but has only moderate audience fit. |
| 2 | The proposal has weak relevance to the design goal and limited practical value. |
| 1 | The proposal misses the task goal and lacks usefulness. |

### Output JSON

```json
{{
    "score": <integer from 1 to 5>,
    "justification": "2-3 sentences explaining the score"
}}
```
"""


def build_quality_prompt(task_input: str, extracted: dict) -> dict:
    """Build a legacy scalar quality scoring prompt."""
    design_elements = extracted.get("design_elements", [])
    elements_str = ", ".join(design_elements) if isinstance(design_elements, list) else str(design_elements)

    return {
        "system": QUALITY_SYSTEM,
        "user": QUALITY_TEMPLATE.format(
            task_input=task_input,
            concept_name=extracted.get("concept_name", "N/A"),
            rationale=extracted.get("rationale", "N/A"),
            visual_description=extracted.get("visual_description", "N/A"),
            design_elements=elements_str,
            target_audience=extracted.get("target_audience", "N/A"),
        ),
    }
