"""Prompts for LLM batch-labeling Brysbaert lemmas for the Abstraction benchmark (subtype tags)."""

# JSON output values (short slugs). "other" means outside the six subtypes or unsuitable as an abstraction task topic.
LABEL_SLUGS = [
    "emotional",
    "relational",
    "process",
    "mathematical",
    "perceptual",
    "metaphysical",
    "other",
]

ABSTRACTION_TASK = """
### Abstraction (benchmark context)

Abstraction tasks require the model to **construct a concrete visual representation for a concept that lacks inherent visual form**. The core challenge is **bridging non-perceptual meaning and perceptual imagery**. Subcategories differ by the **epistemic nature** of the source concept: different abstractions demand **qualitatively different visualization strategies**.

You are tagging **English lemmas** for **which abstraction subtype** (if any) the word would best serve as a **task topic** under this framework.
""".strip()

SUBCATEGORY_TABLE = """
| Subtype (JSON value) | Definition & rationale | Examples |
| --- | --- | --- |
| **emotional** — Emotional-Psychological | Inner emotions and mental states: clear subjective experience **without** a stable outer form; visualization should use **atmosphere, color, composition, or narrative situation** as emotional metaphor. | loneliness, anxiety, relief, nostalgia, well-being |
| **relational** — Relational-Structural | **Patterns of relations and organization among entities**; the abstract target is **not** the entities themselves but **links between them**: spatial relation, level, tension, system organization. | causality, hierarchy, balance, symmetry, contradiction, game/strategy |
| **process** — Process-Temporal | **Change and generative mechanisms over time**; **cannot** be fully expressed by a **single static object**; tests rendering **time** and **dynamics**. | evolution, decay, emergence, cycle, entropy increase |
| **mathematical** — Mathematical-Logical | **Formal definitions and rule-like structure**, often **beyond everyday intuition**; tests making **highly formal** notions visually intuitive. | infinity, recursion, probability, dimension, topology |
| **perceptual** — Perceptual-Qualia | **Hard-to-pinpoint felt qualities and cross-modal experience**, at the **edge of language**; tests **non-propositional** feeling in vision. | synesthesia, atmosphere, sublime, discord, weight of silence |
| **metaphysical** — Metaphysical | **Existence, essence, consciousness** and similar **foundational** propositions: **deeper** than ordinary concepts; tests **high-order existential** visualization. | void, consciousness, essence, being, time-as-such |
| **other** | Does **not** fit any row above, **or** is not plausibly used as this kind of **abstraction task topic** (e.g. concrete objects, pure function words, dominant concrete sense). | — |

Use **only** these JSON label strings: `emotional`, `relational`, `process`, `mathematical`, `perceptual`, `metaphysical`, `other`.
""".strip()

RULES = """
## How to decide
1. **Abstraction-fit:** Would a competent English speaker treat this lemma as naming an **abstract idea** you could set as an **abstraction task** (need to “invent” a visual bridge)? If **no** → `other`.
2. **Pick one subtype** that matches **epistemic kind** (see table), not part of speech.
3. **Polysemy:** Prefer the reading most salient as a **standalone concept** for such a task; if the dominant sense is concrete (e.g. “table” = furniture), → `other`.
4. When in doubt between two rows, choose the **tighter** match; if still unclear → `other`.
""".strip()


SYSTEM = f"""{ABSTRACTION_TASK}

{SUBCATEGORY_TABLE}

{RULES}

Respond with **only** valid JSON (no markdown), shape:
{{"labels": {{"0": "<slug>", "1": "<slug>", ...}}}}
Keys must be string indices "0" through "N-1" matching the user batch order. Each value must be exactly one of: emotional, relational, process, mathematical, perceptual, metaphysical, other."""


def build_user_message(lines: list[tuple[int, str]]) -> str:
    """
    lines: (batch_local_index, word) for one API call (≤ batch size).
    """
    body = "\n".join(f"{i}\t{w}" for i, w in lines)
    return (
        "For each numbered lemma, assign one JSON label for the Abstraction benchmark subtypes above.\n"
        "Do not change indices or spellings.\n\n"
        f"{body}\n\n"
        f'Return: {{"labels": {{"0":"...", ...}}}} with keys "0" through "{len(lines) - 1}".'
    )
