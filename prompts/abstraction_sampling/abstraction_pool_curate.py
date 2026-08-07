"""LLM prompt: curate 20 lemmas per Brysbaert subcategory — morphology + difficulty gradient."""

CURATOR_SYSTEM = """You curate a **final list of exactly 20 English lemmas** for one **Abstraction** benchmark subcategory.

## Requirements
1. Return **exactly 20** distinct single-word lemmas (lowercase as in input unless proper nouns are impossible to avoid—prefer common lemmas).
2. **Morphological families:** Do **not** keep pairs like *anxious / anxiety / anxiously* as separate items; keep at most **one** representative per stem/word-family. Same for inflectional variants.
3. **Target difficulty mix (Concreteness Brysbaert `Conc.M` bands; lower = more abstract on this scale):**
   - **high** band (1.0–1.5): aim for **8** words from candidates tagged this band.
   - **medium** band (1.5 < Conc.M < 2.0): aim for **8** words.
   - **low** band (2.0–2.5, “more concrete-leaning abstract”): aim for **4** words.
4. If the candidate pool **cannot** satisfy the mix (too few in one band), approximate **20% / 40% / 40%** for low / medium / high as well as you can and briefly note this in `note`.
5. Choose words that work well as **standalone abstraction task prompts** (clear denotation as an abstract topic).
6. Output **only** valid JSON (no markdown).

## Output shape
{{"selected": ["lemma1", "lemma2", ...], "note": "optional short comment"}}

The `selected` array must have length **exactly 20**."""


def build_curator_user(
    subcategory_slug: str,
    subcategory_title_en: str,
    candidates_by_band: dict[str, list[tuple[str, float]]],
) -> str:
    """
    candidates_by_band: keys 'high' | 'medium' | 'low', values list of (word, conc_m).
    """
    lines = [
        f"Subcategory slug: `{subcategory_slug}`",
        f"Subcategory: {subcategory_title_en}",
        "",
        "Candidates (pre-filtered; pick **only from these lemmas** or a subset — do not invent new words):",
        "",
    ]
    for band in ("high", "medium", "low"):
        items = candidates_by_band.get(band) or []
        lines.append(f"### Band `{band}` (Conc.M per item) — target quota in final 20: "
                     f"{'8' if band != 'low' else '4'} from this band when possible")
        if not items:
            lines.append("  (empty)")
        else:
            for w, cm in items:
                lines.append(f"  - {w}\t(Conc.M={cm})")
        lines.append("")
    lines.append(
        "Return JSON as specified. Counts: 8 from high-band set, 8 from medium-band set, "
        "4 from low-band set — subject to availability after deduplication by word family."
    )
    return "\n".join(lines)


SUBCATEGORY_TITLES = {
    "emotional": "Emotional-Psychological",
    "relational": "Relational-Structural",
    "process": "Process-Temporal",
    "mathematical": "Mathematical-Logical",
    "perceptual": "Perceptual-Qualia",
    "metaphysical": "Metaphysical",
}
