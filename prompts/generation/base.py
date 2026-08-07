"""Shared generation prompt fragments."""

OUTPUT_FORMAT_INSTRUCTION = """
Output the creative proposal in the following format:

1. **Concept Name**: summarize the idea in a concise phrase.
2. **Rationale**: explain the creative logic and inspiration in 2-3 sentences.
3. **Visual Description**: describe the final visual image, including composition, color,
   main elements, and spatial relations.
4. **Design Elements**: list 3-5 key visual elements.
5. **Target Audience**: state the intended audience or use context.
"""

CREATIVITY_REMINDER = """
Be imaginative while keeping the proposal meaningful and feasible.
The idea should be original, coherent, and visually actionable.
"""


def build_system_prompt() -> str:
    """Build the shared generation system prompt."""
    return (
        "You are a senior visual creative design expert. "
        "Given a design task, propose one concrete, imaginative visual concept "
        "for a single static image."
    )
