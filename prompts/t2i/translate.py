"""Visual-description to English T2I prompt rewriting template."""

TRANSLATE_SYSTEM = (
    "You are an expert prompt engineer for AI image generation. "
    "Your task is to faithfully rewrite the provided visual description as an English prompt "
    "for text-to-image models such as DALL-E or Stable Diffusion."
)

TRANSLATE_TEMPLATE = """Rewrite the following visual description as an English prompt suitable for a text-to-image model.

## Visual Description
{visual_description}

## Requirements
1. Faithfully preserve the visual content; do not add or remove major elements.
2. Use common T2I prompt language for composition, lighting, style, and visual details.
3. Output one coherent English prompt of 50-150 words.
4. Do not output JSON; return plain English prompt text only.
"""


def build_translate_prompt(visual_description: str) -> dict:
    """Build a T2I prompt rewriting prompt."""
    return {
        "system": TRANSLATE_SYSTEM,
        "user": TRANSLATE_TEMPLATE.format(visual_description=visual_description),
    }
