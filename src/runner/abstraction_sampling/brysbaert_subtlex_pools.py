"""
Task difficulty pools (each **task_subtype** separately).

1. **SUBTLEX safety belt (log space)** — on all usable rows of the subtype, use
   log10(SUBTLEX + 1) and keep ascending percentiles in **[20%, 85%]** (inclusive).
   No difficulty split by SUBTLEX beyond this filter.

2. **Conc.M percentile tiers** — on the belt-filtered rows only, rank **Conc.M** ascending and assign:
   - **hard** — 0–30% (lowest Conc.M → most abstract)
   - **mid** — 40–60%
   - **easy** — 70–100% (highest Conc.M → most concrete)  
   Gaps 30–40% and 60–70% are excluded on purpose.

Up to ``sample_cap`` (default 50) random lemmas per (subtype × tier); curator picks 7/7/6 **only from
the matching pool**.

Legacy `rows_in_conc_band` / `build_subtlex_pools` kept for analysis.

By default, rows are restricted to **is_noun = 1** when the Brysbaert sheet has an ``is_noun`` column
(see ``scripts/tag_brysbaert_is_noun.py``).
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple

from src.runner.abstraction_sampling.build_abstraction_pool_from_brysbaert import (
    LABEL_TO_TASK_SUBTYPE,
    _normalize_subcategory_label,
)
from src.runner.abstraction_sampling.brysbaert_noun_tag import parse_is_noun_cell
from src.runner.abstraction_sampling.concreteness_bands import conc_m_band


def load_brysbaert_rows_with_subtlex(
    xlsx_path,
    sheet_name: str = "Sheet1",
    nouns_only: bool = True,
) -> List[Dict[str, Any]]:
    from openpyxl import load_workbook

    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(f"Sheet {sheet_name!r} not in {wb.sheetnames}")
    ws = wb[sheet_name]
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    wi = headers.index("Word") + 1
    ci = headers.index("Conc.M") + 1
    si = headers.index("SUBTLEX") + 1
    li = headers.index("label") + 1
    if nouns_only:
        if "is_noun" not in headers:
            wb.close()
            raise ValueError(
                'Add column is_noun to the Brysbaert sheet first, e.g. '
                "python scripts/tag_brysbaert_is_noun.py --xlsx <path>"
            )
        noun_i = headers.index("is_noun")

    rows: List[Dict[str, Any]] = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if nouns_only and not parse_is_noun_cell(row[noun_i]):
            continue
        w = row[wi - 1]
        if w is None or str(w).strip() == "":
            continue
        try:
            conc = float(row[ci - 1]) if row[ci - 1] is not None else None
        except (TypeError, ValueError):
            continue
        if conc is None:
            continue
        sx = row[si - 1]
        try:
            subtlex = float(sx) if sx is not None else float("nan")
        except (TypeError, ValueError):
            subtlex = float("nan")
        lab = str(row[li - 1]).strip().lower() if row[li - 1] is not None else ""
        rows.append(
            {
                "word": str(w).strip(),
                "conc_m": conc,
                "subtlex": subtlex,
                "label": lab,
            }
        )
    wb.close()
    return rows


def _rank_percentile_ascending(values: Sequence[float]) -> List[float]:
    """Same-length list of tie-aware percentile ranks in [0, 1], ascending order."""
    n = len(values)
    if n == 0:
        return []
    indexed = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[indexed[j + 1]] == values[indexed[i]]:
            j += 1
        mean_r = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k]] = mean_r
        i = j + 1
    if n == 1:
        return [0.5]
    return [(r / (n - 1)) if n > 1 else 0.5 for r in ranks]


def rows_in_conc_band(
    rows: Sequence[Dict[str, Any]],
    band: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        b = conc_m_band(float(r["conc_m"]))
        if b == band:
            out.append(dict(r))
    return out


def build_subtlex_pools(
    band_rows: Sequence[Dict[str, Any]],
    sample_cap: int = 100,
    seed: int = 42,
) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """
    Legacy: within one Conc.M band only, tier by SUBTLEX rank (not joint).
    """
    usable: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for r in band_rows:
        st = float(r.get("subtlex", float("nan")))
        if st != st:
            dropped.append(dict(r))
            continue
        norm = _normalize_subcategory_label(r.get("label", ""))
        ts = LABEL_TO_TASK_SUBTYPE.get(norm) if norm else None
        if not ts:
            dropped.append(dict(r))
            continue
        usable.append(
            {
                "word": r["word"],
                "conc_m": float(r["conc_m"]),
                "subtlex": st,
                "label": norm or "",
                "task_subtype": ts,
            }
        )

    if not usable:
        return ({"hard": [], "mid": [], "easy": []}, dropped)

    values = [u["subtlex"] for u in usable]
    pct = _rank_percentile_ascending(values)
    for u, p in zip(usable, pct):
        u["subtlex_pct"] = p

    rng = random.Random(seed)

    def take_band(p_lo: float, p_hi: float, closed_hi: bool = False) -> List[Dict[str, Any]]:
        sel: List[Dict[str, Any]] = []
        for u in usable:
            p = u["subtlex_pct"]
            if closed_hi:
                ok = p_lo <= p <= p_hi
            else:
                ok = p_lo <= p < p_hi
            if ok:
                sel.append(dict(u))
        rng.shuffle(sel)
        if len(sel) > sample_cap:
            sel = rng.sample(sel, sample_cap)
        return sel

    pool_hard = take_band(0.0, 0.7, False)
    pool_mid = take_band(0.4, 0.7, False)
    pool_easy = take_band(0.7, 1.0, True)

    pools = {"hard": pool_hard, "mid": pool_mid, "easy": pool_easy}
    return (pools, dropped)


def _usable_rows_for_subtype(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    usable: List[Dict[str, Any]] = []
    for r in rows:
        st = float(r.get("subtlex", float("nan")))
        if st != st:
            continue
        norm = _normalize_subcategory_label(r.get("label", ""))
        ts = LABEL_TO_TASK_SUBTYPE.get(norm) if norm else None
        if not ts:
            continue
        usable.append(
            {
                "word": r["word"],
                "conc_m": float(r["conc_m"]),
                "subtlex": st,
                "label": norm or "",
                "task_subtype": ts,
            }
        )
    return usable


# Pool keys match `difficulty` / `subtlex_tier` in the template
DIFFICULTY_TIER_KEYS: Tuple[str, ...] = ("easy", "mid", "hard")

# --- New joint sampling (logged in module docstring) ---
SUBTLEX_LOG_PCT_LO = 0.20
SUBTLEX_LOG_PCT_HI = 0.85
CONC_P_HARD_MAX = 0.30
CONC_P_MID_LO = 0.40
CONC_P_MID_HI = 0.60
CONC_P_EASY_MIN = 0.70
DEFAULT_POOL_SAMPLE_CAP = 50


def _subtlex_log_safety_belt(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Within-subtype rows whose log10(SUBTLEX+1) percentile lies in [SUBTLEX_LOG_PCT_LO, SUBTLEX_LOG_PCT_HI]."""
    if not items:
        return []
    logs = [math.log10(float(r["subtlex"]) + 1.0) for r in items]
    pcts = _rank_percentile_ascending(logs)
    out: List[Dict[str, Any]] = []
    for r, p in zip(items, pcts):
        if SUBTLEX_LOG_PCT_LO <= p <= SUBTLEX_LOG_PCT_HI:
            out.append(dict(r))
    return out


def _conc_percentile_tier_slice(belt_rows: List[Dict[str, Any]], tier: str) -> List[Dict[str, Any]]:
    """Partition belt_rows by ascending Conc.M rank percentiles (within belt only)."""
    if not belt_rows:
        return []
    concs = [float(r["conc_m"]) for r in belt_rows]
    pcts = _rank_percentile_ascending(concs)
    out: List[Dict[str, Any]] = []
    for r, p in zip(belt_rows, pcts):
        if tier == "hard" and p <= CONC_P_HARD_MAX:
            out.append(dict(r))
        elif tier == "mid" and CONC_P_MID_LO <= p <= CONC_P_MID_HI:
            out.append(dict(r))
        elif tier == "easy" and p >= CONC_P_EASY_MIN:
            out.append(dict(r))
    return out


def build_task_difficulty_pools_by_subtype(
    all_rows: Sequence[Dict[str, Any]],
    subtypes: Sequence[str],
    sample_cap: int = DEFAULT_POOL_SAMPLE_CAP,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, List[Dict[str, Any]]]], int]:
    """
    Per task_subtype: SUBTLEX log belt (20–85% within subtype), then Conc.M tiers on the belt,
    disjoint hard / mid / easy. Up to ``sample_cap`` random lemmas per pool.
    """
    rng = random.Random(seed)
    by_st: Dict[str, List[Dict[str, Any]]] = {st: [] for st in subtypes}
    raw_usable = _usable_rows_for_subtype(all_rows)
    dropped_total = len(all_rows) - len(raw_usable)

    for x in raw_usable:
        st = x["task_subtype"]
        if st in by_st:
            by_st[st].append(x)

    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}

    for st in subtypes:
        items = list(by_st.get(st) or [])
        belt = _subtlex_log_safety_belt(items)
        pools: Dict[str, List[Dict[str, Any]]] = {}
        for tier in DIFFICULTY_TIER_KEYS:
            tier_rows = _conc_percentile_tier_slice(belt, tier)
            rng.shuffle(tier_rows)
            if len(tier_rows) > sample_cap:
                tier_rows = rng.sample(tier_rows, sample_cap)
            pools[tier] = tier_rows
        out[st] = pools

    return out, dropped_total


# After LLM: 6 subtypes × 20 = 120 tasks
FINAL_PER_SUBTYPE = 20
TIER_QUOTAS_PER_SUBTYPE = {"hard": 7, "mid": 7, "easy": 6}  # sum = 20
