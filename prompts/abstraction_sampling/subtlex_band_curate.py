"""LLM prompt: pick lemmas from three SUBTLEX pools within one Conc.M band, balance 6 subtypes."""

from __future__ import annotations

from typing import Any, Dict, List

CURATOR_SYSTEM = """You curate lemmas for an **Abstraction** visual benchmark (single English content words).

Output **only** valid JSON (no markdown fences). Each lemma must come **verbatim** from the candidate lists (match list items exactly, case as given). Do not invent words.

## Morphological families
Keep **at most one** lemma per word family (e.g. not both *anxiety* and *anxious*).

## Balance (must satisfy exactly)
- Column counts: pick the **tier quotas** from **only** the pool with that tier key.
- Row counts: each of the **six** `task_subtype` values must appear **exactly** `subtype_quota` times in your combined selection (across all three tiers).

If impossible with the given pools, get as close as possible and explain briefly in `note`.
"""

USER_TEMPLATE = """## Conc.M band (abstractness stratum): `{band}`

Tier quotas — pick exactly this many lemmas **from the corresponding pool only**:
- **hard** (rarest ~70%% by SUBTLEX rank within this band): **{q_hard}** lemmas from `pool_hard`
- **mid** (SUBTLEX rank ~40%%–70%%): **{q_mid}** lemmas from `pool_mid`
- **easy** (commonest ~30%% by SUBTLEX rank): **{q_easy}** lemmas from `pool_easy`

**Subtype quota** — each value must appear **exactly** `{sub_quota}` times in the final combined list:

Allowed `task_subtype` strings:
- emotional_psychological
- relational_structural
- process_temporal
- mathematical_logical
- perceptual_qualia
- metaphysical

Each candidate line: `- lemma\\tConc.M=...\\tSUBTLEX=...\\ttask_subtype=...`

### pool_hard
{pool_hard}

### pool_mid
{pool_mid}

### pool_easy
{pool_easy}

## JSON shape
{{
  "tasks": [
    {{"lemma": "...", "subtlex_tier": "hard", "task_subtype": "emotional_psychological"}},
    ...
  ],
  "note": "optional short comment"
}}

- `subtlex_tier` must be exactly **hard**, **mid**, or **easy** (matching the pool).
- Total tasks must be **exactly** `{total}`.
"""


def build_subtlex_band_user(
    band: str,
    pools: Dict[str, List[Dict[str, Any]]],
    quotas: Dict[str, int],
    subtype_quota: int,
) -> str:
    def fmt_pool(items: List[Dict[str, Any]]) -> str:
        lines = []
        for it in items:
            ts = it.get("task_subtype") or ""
            lines.append(
                f"  - {it['word']}\tConc.M={it['conc_m']:.4g}\tSUBTLEX={it['subtlex']:.6g}\ttask_subtype={ts}"
            )
        return "\n".join(lines) if lines else "  (empty)"

    qh = quotas["hard"]
    qm = quotas["mid"]
    qe = quotas["easy"]
    total = qh + qm + qe
    return USER_TEMPLATE.format(
        band=band,
        q_hard=qh,
        q_mid=qm,
        q_easy=qe,
        sub_quota=subtype_quota,
        pool_hard=fmt_pool(pools.get("hard") or []),
        pool_mid=fmt_pool(pools.get("mid") or []),
        pool_easy=fmt_pool(pools.get("easy") or []),
        total=total,
    )
