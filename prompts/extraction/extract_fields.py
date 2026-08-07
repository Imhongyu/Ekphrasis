"""
Prompt template for extracting idea and visual description.
"""


EXTRACT_FIELDS_SYSTEM = (
    "You are a precise information extraction assistant. "
    "Extract only the requested fields and output strict JSON."
)

EXTRACT_FIELDS_TEMPLATE = """Extract structured information from the raw model output below.

## Raw Output
{raw_output}

## Required Fields
Return JSON in exactly this format:

```json
{{
  "idea": "string or null",
  "visual_description": "string or null"
}}
```

Rules:
- Do not add extra keys.
- If a field is missing, use null.
- Keep wording faithful to the original text.
"""


def build_extract_prompt(raw_output: str) -> dict:
    return {"system": EXTRACT_FIELDS_SYSTEM, "user": EXTRACT_FIELDS_TEMPLATE.format(raw_output=raw_output)}
