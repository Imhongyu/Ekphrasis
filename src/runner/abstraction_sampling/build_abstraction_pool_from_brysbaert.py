"""
Build `abstraction_task_input_template.xlsx` from Brysbaert norms + label column:
stratify by Conc.M bands, oversample, LLM curates 20 lemmas per subcategory (dedupe families).
"""
from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import yaml
from openpyxl import load_workbook
from tqdm import tqdm

from prompts.abstraction_sampling.abstraction_pool_curate import (
    CURATOR_SYSTEM,
    SUBCATEGORY_TITLES,
    build_curator_user,
)
from src.runner.abstraction_sampling.concreteness_bands import conc_m_band
from src.clients.llm_gateway import LLMGateway

# Short Brysbaert `label` → template `task_subtype` (matches enums in abstraction_task_input_template.xlsx)
LABEL_TO_TASK_SUBTYPE: Dict[str, str] = {
    "emotional": "emotional_psychological",
    "relational": "relational_structural",
    "process": "process_temporal",
    "mathematical": "mathematical_logical",
    "perceptual": "perceptual_qualia",
    "metaphysical": "metaphysical",
}

# Brysbaert `label` column may use short slugs (new) or long task_subtype-style (legacy runs).
LEGACY_LABEL_TO_SHORT: Dict[str, str] = {
    "emotional_psychological": "emotional",
    "relational_structural": "relational",
    "process_temporal": "process",
    "mathematical_logical": "mathematical",
    "perceptual_qualia": "perceptual",
    "metaphysical": "metaphysical",
}


def _normalize_subcategory_label(raw: str) -> Optional[str]:
    s = raw.strip().lower()
    if s in LEGACY_LABEL_TO_SHORT:
        s = LEGACY_LABEL_TO_SHORT[s]
    if s in LABEL_TO_TASK_SUBTYPE:
        return s
    return None

SUBCAT_ORDER: Tuple[str, ...] = (
    "emotional",
    "relational",
    "process",
    "mathematical",
    "perceptual",
    "metaphysical",
)

# Final pool: 20% low-band, 40% medium, 40% high — expressed as counts out of 20
BAND_QUOTAS_FINAL = {"low": 4, "medium": 8, "high": 8}


def _load_model_config(models_config_path: Path, model_name: str) -> Dict[str, Any]:
    with models_config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    for m in data.get("models", []):
        if (m.get("name") or m.get("model_id")) == model_name:
            cfg = dict(m)
            params = dict(cfg.get("params") or {})
            r = params.get("reasoning")
            if isinstance(r, dict):
                r = dict(r)
                r["enabled"] = False
                params["reasoning"] = r
            params.setdefault("temperature", 0.2)
            params.setdefault("max_tokens", 4096)
            cfg["params"] = params
            return cfg
    raise ValueError(f"Model not found in config: {model_name}")


def load_brysbaert_rows(
    xlsx_path: Path,
    sheet_name: str = "Sheet1",
) -> List[Dict[str, Any]]:
    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(f"Sheet {sheet_name!r} not in {wb.sheetnames}")
    ws = wb[sheet_name]
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    try:
        wi = headers.index("Word") + 1
        ci = headers.index("Conc.M") + 1
        li = headers.index("label") + 1
    except ValueError as e:
        wb.close()
        raise ValueError(f"Need columns Word, Conc.M, label — got {headers}") from e

    rows: List[Dict[str, Any]] = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        w = row[wi - 1]
        c = row[ci - 1]
        lab = row[li - 1]
        if w is None or str(w).strip() == "":
            continue
        word = str(w).strip()
        try:
            conc = float(c) if c is not None else None
        except (TypeError, ValueError):
            continue
        if conc is None:
            continue
        label = str(lab).strip().lower() if lab is not None else ""
        rows.append({"word": word, "conc_m": conc, "label": label})
    wb.close()
    return rows


def _gather_by_subcat_and_band(
    raw: Sequence[Dict[str, Any]],
) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
    """subcategory slug → band → list of (word, conc_m), dedupe words per (sub,band) keep first."""
    out: Dict[str, Dict[str, List[Tuple[str, float]]]] = {
        s: {"high": [], "medium": [], "low": []} for s in SUBCAT_ORDER
    }
    seen: Set[Tuple[str, str, str]] = set()
    for r in raw:
        norm = _normalize_subcategory_label(r["label"])
        if norm is None:
            continue
        lab = norm
        band = conc_m_band(float(r["conc_m"]))
        if band is None:
            continue
        key = (lab, band, r["word"].lower())
        if key in seen:
            continue
        seen.add(key)
        out[lab][band].append((r["word"], float(r["conc_m"])))
    return out


def _oversample_band(
    items: List[Tuple[str, float]],
    final_quota: int,
    mult: int,
    rng: random.Random,
) -> List[Tuple[str, float]]:
    """Take up to final_quota * mult distinct lemmas."""
    cap = final_quota * mult
    if not items:
        return []
    if len(items) <= cap:
        return list(items)
    idxs = list(range(len(items)))
    rng.shuffle(idxs)
    return [items[i] for i in idxs[:cap]]


def _parse_curator_json(text: str) -> List[str]:
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    data = json.loads(raw)
    sel = data.get("selected")
    if not isinstance(sel, list):
        raise ValueError("missing 'selected' array")
    out = [str(x).strip() for x in sel if str(x).strip()]
    return out


def _curate_one_subcategory(
    sub: str,
    by_band: Dict[str, List[Tuple[str, float]]],
    model_cfg: Dict[str, Any],
    oversample_mult: int,
    seed: int,
) -> Tuple[str, List[str], Optional[str]]:
    """Returns (sub, lemmas, error)."""
    rng = random.Random(seed + SUBCAT_ORDER.index(sub) * 1_000_003)
    cand: Dict[str, List[Tuple[str, float]]] = {}
    for band in ("high", "medium", "low"):
        quota = BAND_QUOTAS_FINAL[band]
        items = by_band.get(band) or []
        cand[band] = _oversample_band(items, quota, oversample_mult, rng)

    user = build_curator_user(sub, SUBCATEGORY_TITLES.get(sub, sub), cand)
    gateway = LLMGateway()
    messages = [
        {"role": "system", "content": CURATOR_SYSTEM},
        {"role": "user", "content": user},
    ]
    last_err: Optional[str] = None
    for attempt in range(2):
        try:
            resp = gateway.chat(model_config=model_cfg, messages=messages)
            text = gateway.extract_text(model_config=model_cfg, response=resp)
            words = _parse_curator_json(text)
            if len(words) != 20:
                raise ValueError(f"expected 20 lemmas, got {len(words)}")
            return (sub, words, None)
        except Exception as e:
            last_err = str(e)
    return (sub, [], last_err)


def _fallback_slice(
    by_band: Dict[str, List[Tuple[str, float]]],
    rng: random.Random,
) -> List[str]:
    """Take 8/8/4 by band (high/medium/low), dedupe case-only; pad to 20 if pools allow."""
    limits = {"high": 8, "medium": 8, "low": 4}
    counts = {"high": 0, "medium": 0, "low": 0}
    out: List[str] = []
    lower_seen: Set[str] = set()

    for band in ("high", "medium", "low"):
        pool = [w for w, _ in (by_band.get(band) or [])]
        rng.shuffle(pool)
        for w in pool:
            if counts[band] >= limits[band]:
                break
            wl = w.lower()
            if wl in lower_seen:
                continue
            out.append(w)
            lower_seen.add(wl)
            counts[band] += 1

    rounds = 0
    while len(out) < 20 and rounds < 10000:
        rounds += 1
        progressed = False
        for band in ("high", "medium", "low"):
            for w, _ in (by_band.get(band) or []):
                wl = w.lower()
                if wl in lower_seen:
                    continue
                out.append(w)
                lower_seen.add(wl)
                progressed = True
                if len(out) >= 20:
                    break
            if len(out) >= 20:
                break
        if not progressed:
            break

    return out[:20]


def run_build_abstraction_pool(
    brysbaert_path: Path,
    template_out_path: Path,
    models_config_path: Path,
    model_name: str = "gpt-5.4-mini-openrouter",
    sheet_name: str = "Sheet1",
    oversample_mult: int = 4,
    max_workers: int = 6,
    seed: int = 42,
    dry_run: bool = False,
    skip_llm: bool = False,
) -> None:
    raw = load_brysbaert_rows(brysbaert_path, sheet_name=sheet_name)
    grouped = _gather_by_subcat_and_band(raw)

    if dry_run:
        print("[dry-run] rows loaded:", len(raw))
        for sub in SUBCAT_ORDER:
            g = grouped[sub]
            print(
                f"  {sub}: high={len(g['high'])} medium={len(g['medium'])} low={len(g['low'])} "
                f"(needed ≥ 8/8/4 with oversample ×{oversample_mult})"
            )
        return

    model_cfg = _load_model_config(models_config_path, model_name)
    gw = LLMGateway()
    if not skip_llm and not gw.supports_model(model_cfg):
        raise ValueError(f"No runtime for model: {model_name}")

    results: Dict[str, List[str]] = {}

    if skip_llm:
        for sub in SUBCAT_ORDER:
            rng_sub = random.Random(seed + SUBCAT_ORDER.index(sub) * 1_000_003)
            results[sub] = _fallback_slice(grouped[sub], rng_sub)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {
                ex.submit(
                    _curate_one_subcategory,
                    sub,
                    grouped[sub],
                    model_cfg,
                    oversample_mult,
                    seed,
                ): sub
                for sub in SUBCAT_ORDER
            }
            for fut in tqdm(as_completed(futs), total=len(futs), desc="curate subcategories", unit="cat"):
                sub, words, err = fut.result()
                rng_sub = random.Random(seed + SUBCAT_ORDER.index(sub) * 1_000_003)
                if err:
                    tqdm.write(f"[curate] {sub} failed: {err}; using fallback slice")
                    results[sub] = _fallback_slice(grouped[sub], rng_sub)
                else:
                    results[sub] = words

    # Write template xlsx
    wb = load_workbook(template_out_path)
    if "abstraction_tasks" not in wb.sheetnames:
        wb.close()
        raise ValueError("template must contain sheet 'abstraction_tasks'")
    ws = wb["abstraction_tasks"]
    ws.delete_rows(1, ws.max_row)
    ws.append(["task_id", "task_type", "task_subtype", "abs_concept", "notes"])

    idx = 1
    for sub in SUBCAT_ORDER:
        lemmas = results.get(sub) or []
        if len(lemmas) != 20:
            print(f"[warn] {sub}: got {len(lemmas)} lemmas (expected 20)")
        task_subtype = LABEL_TO_TASK_SUBTYPE[sub]
        for lemma in lemmas:
            tid = f"abs_{idx:03d}"
            ws.append([tid, "abstraction", task_subtype, lemma, None])
            idx += 1

    wb.save(template_out_path)
    wb.close()
    print(f"[build] wrote {idx - 1} tasks to {template_out_path}")
