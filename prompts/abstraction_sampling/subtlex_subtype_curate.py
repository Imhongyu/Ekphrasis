"""LLM prompt: final lemma selection for Abstraction benchmark (per subtype × difficulty tier)."""

from __future__ import annotations

from typing import Any, Dict, List

from prompts.abstraction_sampling.abstraction_pool_curate import SUBCATEGORY_TITLES
from src.runner.abstraction_sampling.build_abstraction_pool_from_brysbaert import LEGACY_LABEL_TO_SHORT

# --- Shared benchmark frame (data strata are already enforced upstream) ---
CURATOR_SYSTEM = """You choose English **lemma prompts** for an **Abstraction** visual-design benchmark.

## What the task is
The model must **invent a concrete visual representation** for a concept that **lacks an obvious image**. The challenge is **bridging non-perceptual meaning and visual imagery**. Subcategories (task_subtype) differ in **what kind of abstraction** is being tested—see the user message for this subtype’s focus.

## What you do here
1. **Upstream preprocessing** (lexical / frequency / concreteness strata) has **already** happened. **Do not** re-rank candidates by SUBTLEX, Conc.M numbers, or percentile logic. Treat the numeric lines in the lists as **reference metadata only**, not selection rules.
2. Choose by **the words themselves**: clarity as a standalone topic, fit for this **task_subtype**, and the **intended difficulty role** below—using your linguistic and conceptual judgment.
3. You may output **only** lemmas that **appear verbatim** in the three candidate lists (one list per tier). That is a **universe constraint**, not an instruction to optimize statistics.
4. Output **only** valid JSON (no markdown fences). Do not pick two lemmas from the same **morphological family**.
5. **Diversity within this `task_subtype`:** Across the full set of lemmas you return for the subtype (all tiers combined), avoid **redundant overlap**—do not pick **near-synonyms**, lemmas that name the **same micro-topic cluster**, or pairs a viewer would read as **the same kind of prompt** with trivial surface variation. Spread topics **semantically** across the 20 items while staying faithful to the subtype’s focus.

## Difficulty roles (semantic)
- **hard** — Prefer prompts that are **especially demanding** to visualize well for this subtype (e.g. highly abstract, subtle, easy to misunderstand, or “heavy” to pin to one image)—**among the hard-list candidates**.
- **mid** — **Moderate** visualization challenge: still a real abstraction task, but less extreme than hard.
- **easy** — **Relatively more tractable** to visualize while still a genuine abstraction topic for this subtype—**among the easy-list candidates**.

## Abstractness × colloquial “leakage” (important)
Automatic strata can still admit **misfits**: e.g. transparent derivatives of very familiar roots may look fine on Conc.M / SUBTLEX lines but feel **too everyday**, too morphologically obvious, or **not genuinely challenging** at the labeled tier. Use your judgment to align tier with **(i) how abstract the *idea* is as a prompt** and **(ii) how colloquial / everyday / cognitively “light” the lemma feels** (common, hand-wavy nouns vs. rarer or heavier concept labels—without using the printed numbers as a ranking formula). In short, **difficulty should track both conceptual abstractness and how ordinary the word feels as a stimulus**, pruning stragglers the pipeline missed.

## Quotas
Pick exactly the counts in the user message for **hard**, **mid**, and **easy** separately.
"""


def _subtype_guide(task_subtype: str) -> str:
    short = LEGACY_LABEL_TO_SHORT.get(task_subtype)
    if short is None:
        short = task_subtype
    title = SUBCATEGORY_TITLES.get(short, "")
    return f"- **task_subtype** `{task_subtype}` — {title}".strip()


USER_TEMPLATE = """## Context
{subtype_guide}

## Your job
Pick lemmas **only** from the three lists below. Choose by **meaning, clarity, and suitability** as an abstraction prompt for this subtype and for each **difficulty role** in the system message—not by recomputing or “optimizing” Conc.M / SUBTLEX.

Also screen out **pipeline stragglers**: if a candidate looks good on the metadata but is **too colloquial**, too much a **banal derivative** of a hyper-common root, or **wrong abstractness / everyday-ness** for its tier, prefer a better alternative from the same list.

Across **all** your picks for this subtype, keep **semantic variety** (no near-duplicate topics; see system message).

## Quotas (exact)
- **{q_hard}** lemmas with `"subtlex_tier": "hard"` — choose **only** from **pool_hard**
- **{q_mid}** with `"subtlex_tier": "mid"` — **only** from **pool_mid**
- **{q_easy}** with `"subtlex_tier": "easy"` — **only** from **pool_easy**

**Total:** {total}

Each candidate line is `lemma` plus reference metadata (do not use these numbers as ranking rules).

### pool_easy (tractable-tier candidates for this subtype)
{pool_easy}

### pool_mid (mid-tier candidates)
{pool_mid}

### pool_hard (demanding-tier candidates)
{pool_hard}

## JSON
{{
  "tasks": [
    {{"lemma": "...", "subtlex_tier": "hard", "task_subtype": "{subtype}"}},
    ...
  ],
  "note": "optional"
}}
"""


def build_subtlex_subtype_user(
    subtype: str,
    pools: Dict[str, List[Dict[str, Any]]],
    quotas: Dict[str, int],
) -> str:
    def fmt_pool(items: List[Dict[str, Any]]) -> str:
        lines = []
        for it in items:
            lines.append(
                f"  - {it['word']}\tConc.M={it['conc_m']:.4g}\tSUBTLEX={it['subtlex']:.6g}"
            )
        return "\n".join(lines) if lines else "  (empty)"

    qh = quotas["hard"]
    qm = quotas["mid"]
    qe = quotas["easy"]
    total = qh + qm + qe
    return USER_TEMPLATE.format(
        subtype=subtype,
        subtype_guide=_subtype_guide(subtype),
        q_hard=qh,
        q_mid=qm,
        q_easy=qe,
        total=total,
        pool_easy=fmt_pool(pools.get("easy") or []),
        pool_mid=fmt_pool(pools.get("mid") or []),
        pool_hard=fmt_pool(pools.get("hard") or []),
    )
