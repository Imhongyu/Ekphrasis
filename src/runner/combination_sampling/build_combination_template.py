from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml
from openpyxl import Workbook, load_workbook
from tqdm import tqdm

from src.clients.embeddings import embed_texts
from src.clients.llm_gateway import LLMGateway
from src.runner.abstraction_sampling.brysbaert_noun_tag import parse_is_noun_cell
from src.utils.io import write_json


@dataclass(frozen=True)
class TierSpec:
    name: str
    lo: float
    hi: float
    target: int
    oversample_mult: float


TIER_SPECS: List[TierSpec] = [
    TierSpec(name="near", lo=0.30, hi=0.50, target=8, oversample_mult=5.0),
    TierSpec(name="medium", lo=0.50, hi=0.70, target=15, oversample_mult=4.0),
    TierSpec(name="far", lo=0.70, hi=0.85, target=7, oversample_mult=5.0),
]

# Category-distance centers are sampling priorities (not hard constraints).
# Requested centers: near=0.4, medium=0.6, far=0.78.
TIER_LABEL_CENTER: Dict[str, float] = {
    "near": 0.40,
    "medium": 0.60,
    "far": 0.78,
}


PAIR_TYPES = {
    "cc": ("concrete", "concrete", "concrete_concrete"),
    "ac": ("abstract", "concrete", "abstract_concrete"),
    "aa": ("abstract", "abstract", "abstract_abstract"),
}


def _expected_subtype_name(pair_type: str, tier_name: str) -> str:
    return f"{PAIR_TYPES[pair_type][2]}_{tier_name}"


def _parse_cob_item_pair_key(cob_item: str) -> Optional[Tuple[str, str]]:
    if "|" not in cob_item:
        return None
    a, b = [x.strip().lower() for x in cob_item.split("|", 1)]
    if not a or not b:
        return None
    return tuple(sorted([a, b]))


def _read_existing_combination_xlsx(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int], Dict[str, int], set[Tuple[str, str]]]:
    if not path.exists():
        return [], {}, {}, set()
    wb = load_workbook(path, data_only=True)
    ws = wb["combination_tasks"] if "combination_tasks" in wb.sheetnames else wb.active
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    h = {k: i + 1 for i, k in enumerate(headers)}
    required = ["task_id", "task_type", "task_subtype", "cob_item", "distance", "notes"]
    for rk in required:
        if rk not in h:
            wb.close()
            raise ValueError(f"Existing template missing column {rk!r}: {path}")

    rows: List[Dict[str, Any]] = []
    subtype_counts: Dict[str, int] = {}
    word_usage: Dict[str, int] = {}
    pair_keys: set[Tuple[str, str]] = set()
    for r in range(2, ws.max_row + 1):
        task_id = str(ws.cell(r, h["task_id"]).value or "").strip()
        task_type = str(ws.cell(r, h["task_type"]).value or "").strip()
        task_subtype = str(ws.cell(r, h["task_subtype"]).value or "").strip()
        cob_item = str(ws.cell(r, h["cob_item"]).value or "").strip()
        dist = ws.cell(r, h["distance"]).value
        notes = str(ws.cell(r, h["notes"]).value or "").strip()
        if not task_subtype or not cob_item:
            continue
        rows.append(
            {
                "task_id": task_id,
                "task_type": task_type or "combination",
                "task_subtype": task_subtype,
                "cob_item": cob_item,
                "distance": dist,
                "notes": notes,
            }
        )
        subtype_counts[task_subtype] = subtype_counts.get(task_subtype, 0) + 1
        pk = _parse_cob_item_pair_key(cob_item)
        if pk is not None:
            pair_keys.add(pk)
            word_usage[pk[0]] = word_usage.get(pk[0], 0) + 1
            word_usage[pk[1]] = word_usage.get(pk[1], 0) + 1
    wb.close()
    return rows, subtype_counts, word_usage, pair_keys


def _next_task_id_start(existing_rows: List[Dict[str, Any]]) -> int:
    mx = 0
    for row in existing_rows:
        tid = str(row.get("task_id") or "").strip()
        m = re.match(r"^comb_(\d+)$", tid)
        if m:
            mx = max(mx, int(m.group(1)))
    return mx + 1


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
            params.setdefault("temperature", 0.0)
            params.setdefault("max_tokens", 600)
            cfg["params"] = params
            return cfg
    raise ValueError(f"Model not found in config: {model_name}")


def _parse_llm_json(text: str) -> Dict[str, Any]:
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    return json.loads(raw)


def _parse_float_cell(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _cosine_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = max(float(np.linalg.norm(v1)), 1e-12)
    n2 = max(float(np.linalg.norm(v2)), 1e-12)
    return 1.0 - float(np.dot(v1, v2) / (n1 * n2))


def _embed_texts_batched(
    texts: Sequence[str],
    *,
    models_config_path: Path,
    model_name: str,
    batch_size: int = 256,
) -> List[List[float]]:
    out: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = list(texts[i : i + batch_size])
        last_err: Optional[Exception] = None
        chunk_vecs: List[List[float]] = []
        for attempt in range(4):
            try:
                chunk_vecs = embed_texts(
                    chunk,
                    models_config_path=models_config_path,
                    model_name=model_name,
                )
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise last_err
        if len(chunk_vecs) != len(chunk):
            raise ValueError(
                f"Embedding size mismatch: got {len(chunk_vecs)} for input {len(chunk)} "
                f"(batch {i // batch_size})"
            )
        out.extend(chunk_vecs)
    return out


def _load_taxonomy(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _label_text_map(abstract_taxonomy: Dict[str, Any], concrete_taxonomy: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for st in abstract_taxonomy.get("subtypes", []):
        slug = st["slug"]
        ex = ", ".join(st.get("examples") or [])
        out[f"abstract:{slug}"] = f"{st.get('en', slug)}. Abstract concept category. Examples: {ex}."
    for st in concrete_taxonomy.get("subtypes", []):
        slug = st["slug"]
        ex = ", ".join(st.get("examples") or [])
        g = st.get("group", "")
        sub = st.get("sub", "")
        out[f"concrete:{slug}"] = f"{g}. {sub}. Concrete object category. Examples: {ex}."
    return out


def _read_brysbaert_pool(
    xlsx_path: Path,
    sheet_name: str,
    *,
    word_column: str,
    noun_column: str,
    pool_column: str,
    label_column: str,
) -> Dict[str, List[str]]:
    wb = load_workbook(xlsx_path, data_only=True)
    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(f"Missing sheet {sheet_name!r} in {xlsx_path}")
    ws = wb[sheet_name]
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    hidx = {h: i + 1 for i, h in enumerate(headers)}
    for req in [word_column, noun_column, pool_column, label_column]:
        if req not in hidx:
            wb.close()
            raise ValueError(f"Missing column {req!r} in {xlsx_path}")

    by_key: Dict[str, List[str]] = {}
    seen: set[Tuple[str, str]] = set()
    for r in range(2, ws.max_row + 1):
        word = str(ws.cell(r, hidx[word_column]).value or "").strip()
        if not word:
            continue
        if not parse_is_noun_cell(ws.cell(r, hidx[noun_column]).value):
            continue
        pool = str(ws.cell(r, hidx[pool_column]).value or "").strip().lower()
        label = str(ws.cell(r, hidx[label_column]).value or "").strip().lower()
        if pool not in {"abstract", "concrete"}:
            continue
        if not label or label == "other":
            continue
        k = f"{pool}:{label}"
        p = (k, word.lower())
        if p in seen:
            continue
        seen.add(p)
        by_key.setdefault(k, []).append(word)
    wb.close()
    return by_key


def _all_label_pairs(
    by_key: Dict[str, List[str]],
    label_distance: Dict[Tuple[str, str], float],
    pair_type: str,
) -> List[Tuple[str, str, float]]:
    left_pool, right_pool, _ = PAIR_TYPES[pair_type]
    left = sorted([k for k in by_key if k.startswith(f"{left_pool}:")])
    right = sorted([k for k in by_key if k.startswith(f"{right_pool}:")])
    pairs: List[Tuple[str, str, float]] = []
    if pair_type in {"cc", "aa"}:
        for i in range(len(left)):
            for j in range(i + 1, len(left)):
                a, b = left[i], left[j]
                d = label_distance.get((a, b))
                if d is not None:
                    pairs.append((a, b, d))
    else:
        for a in left:
            for b in right:
                d = label_distance.get((a, b))
                if d is not None:
                    pairs.append((a, b, d))
    return pairs


def _weighted_choice_label_pair(
    rng: random.Random,
    pairs: Sequence[Tuple[str, str, float]],
    center: float,
) -> Tuple[str, str, float]:
    # Distance-to-center weighting: closer label distances are sampled more often,
    # but every label pair remains reachable (priority, not hard constraint).
    weights: List[float] = []
    for _, _, d in pairs:
        delta = abs(d - center)
        weights.append(1.0 / (0.05 + delta))
    total = sum(weights)
    r = rng.random() * total
    acc = 0.0
    for p, w in zip(pairs, weights):
        acc += w
        if acc >= r:
            return p
    return pairs[-1]


def _validator_prompt(
    pair_type_human: str,
    tier: str,
    word_a: str,
    label_a: str,
    word_b: str,
    label_b: str,
    distance: float,
) -> List[Dict[str, str]]:
    sys = (
        "You are screening candidate visual-combination tasks. "
        "Return strict JSON only: "
        '{"keep": true/false, "reason": "<short reason>"}.\n'
        "keep=true only if the pair clearly matches the target pair type and looks usable as a visual-creative task."
    )
    user = (
        f"target_pair_type={pair_type_human}\n"
        f"target_tier={tier}\n"
        f"word_a={word_a} ({label_a})\n"
        f"word_b={word_b} ({label_b})\n"
        f"distance={distance:.4f}\n"
        "Judge semantic fit and creative plausibility."
    )
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def _llm_keep(
    gateway: LLMGateway,
    model_cfg: Dict[str, Any],
    *,
    pair_type_human: str,
    tier: str,
    word_a: str,
    label_a: str,
    word_b: str,
    label_b: str,
    distance: float,
) -> Tuple[bool, str]:
    messages = _validator_prompt(pair_type_human, tier, word_a, label_a, word_b, label_b, distance)
    for _ in range(2):
        try:
            resp = gateway.chat(model_config=model_cfg, messages=messages)
            text = gateway.extract_text(model_config=model_cfg, response=resp)
            obj = _parse_llm_json(text)
            keep = bool(obj.get("keep"))
            reason = str(obj.get("reason") or "")
            return keep, reason
        except Exception:
            continue
    return False, "validator_parse_failed"


def run_build_combination_template(
    *,
    brysbaert_xlsx_path: Path,
    output_xlsx_path: Path,
    models_config_path: Path,
    abstract_taxonomy_path: Path,
    concrete_taxonomy_path: Path,
    embedding_model_name: str = "text-embedding-3-large-openrouter",
    validator_model_name: str = "gpt-4o-mini-20240718-openrouter",
    sheet_name: str = "Sheet1",
    word_column: str = "Word",
    noun_column: str = "is_noun",
    pool_column: str = "combo_pool",
    label_column: str = "combo_label",
    max_word_repeat: int = 2,
    seed: int = 42,
    widen_step: float = 0.03,
    widen_max: float = 0.15,
    backfill: bool = False,
    existing_template_path: Optional[Path] = None,
    calibration_report_path: Optional[Path] = None,
) -> None:
    rng = random.Random(seed)
    by_key = _read_brysbaert_pool(
        brysbaert_xlsx_path,
        sheet_name,
        word_column=word_column,
        noun_column=noun_column,
        pool_column=pool_column,
        label_column=label_column,
    )

    abs_tax = _load_taxonomy(abstract_taxonomy_path)
    con_tax = _load_taxonomy(concrete_taxonomy_path)
    label_text = _label_text_map(abs_tax, con_tax)
    label_keys = sorted([k for k in label_text if k in by_key])
    label_vectors = _embed_texts_batched(
        [label_text[k] for k in label_keys],
        models_config_path=models_config_path,
        model_name=embedding_model_name,
        batch_size=64,
    )
    lv = {k: np.array(v, dtype=np.float64) for k, v in zip(label_keys, label_vectors)}
    label_distance: Dict[Tuple[str, str], float] = {}
    for i in range(len(label_keys)):
        for j in range(i + 1, len(label_keys)):
            a, b = label_keys[i], label_keys[j]
            d = _cosine_distance(lv[a], lv[b])
            label_distance[(a, b)] = d
            label_distance[(b, a)] = d

    gateway = LLMGateway()
    model_cfg = _load_model_config(models_config_path, validator_model_name)
    if not gateway.supports_model(model_cfg):
        raise ValueError(f"No runtime for validator model: {validator_model_name}")

    if backfill:
        existing_path = (existing_template_path or output_xlsx_path).resolve()
        existing_rows, existing_subtype_counts, existing_word_usage, existing_pair_keys = _read_existing_combination_xlsx(
            existing_path
        )
        global_word_usage: Dict[str, int] = dict(existing_word_usage)
        tasks: List[Dict[str, Any]] = list(existing_rows)
        next_task_id = _next_task_id_start(existing_rows)
    else:
        existing_subtype_counts = {}
        existing_pair_keys: set[Tuple[str, str]] = set()
        global_word_usage = {}
        tasks = []
        next_task_id = 1

    report: Dict[str, Any] = {"seed": seed, "backfill": backfill, "pair_types": {}}

    for pair_type in ["cc", "ac", "aa"]:
        left_pool, right_pool, subtype_base = PAIR_TYPES[pair_type]
        all_pairs = _all_label_pairs(by_key, label_distance, pair_type)
        report["pair_types"][pair_type] = {"tiers": {}}
        for tier in TIER_SPECS:
            subtype_name = _expected_subtype_name(pair_type, tier.name)
            existing_count = existing_subtype_counts.get(subtype_name, 0)
            elo, ehi = tier.lo, tier.hi
            center = TIER_LABEL_CENTER.get(tier.name, 0.5 * (elo + ehi))
            base_half_width = 0.5 * (tier.hi - tier.lo)
            keep_need = max(0, tier.target - existing_count)
            used_pairs: set[Tuple[str, str]] = set()
            kept: List[Dict[str, Any]] = []
            widen_used = 0.0
            total_candidates_before_validator = 0
            rounds: List[Dict[str, Any]] = []
            if keep_need == 0:
                report["pair_types"][pair_type]["tiers"][tier.name] = {
                    "base_range": [tier.lo, tier.hi],
                    "effective_range": [elo, ehi],
                    "widen_used": 0.0,
                    "label_sampling_mode": "skipped_already_satisfied",
                    "label_pair_candidates_all": len(all_pairs),
                    "pair_candidates_before_validator": 0,
                    "final_kept": 0,
                    "target": tier.target,
                    "existing_count": existing_count,
                    "missing_before": 0,
                    "rounds": [],
                }
                continue
            while len(kept) < keep_need and widen_used <= widen_max + 1e-9:
                l_lo = max(0.0, center - (base_half_width + widen_used))
                l_hi = min(1.2, center + (base_half_width + widen_used))
                candidate_label_pairs = [p for p in all_pairs if l_lo <= p[2] <= l_hi]
                if not candidate_label_pairs:
                    rounds.append(
                        {
                            "label_window": [l_lo, l_hi],
                            "label_pairs": 0,
                            "raw_sampled": 0,
                            "word_distance_matched": 0,
                            "kept_after_validator": len(kept),
                        }
                    )
                    widen_used += widen_step
                    continue

                remaining_need = keep_need - len(kept)
                preselect_need = max(remaining_need + 3, int(round(remaining_need * tier.oversample_mult)))
                raw_candidate_need = max(preselect_need * 20, preselect_need + 120)
                raw_candidates: List[Dict[str, Any]] = []
                attempts = 0
                max_attempts = raw_candidate_need * 300
                while len(raw_candidates) < raw_candidate_need and attempts < max_attempts:
                    attempts += 1
                    la, lb, ld = _weighted_choice_label_pair(rng, candidate_label_pairs, center)
                    wa = rng.choice(by_key[la])
                    wb = rng.choice(by_key[lb])
                    if wa.lower() == wb.lower():
                        continue
                    pk = tuple(sorted([wa.lower(), wb.lower()]))
                    if pk in used_pairs:
                        continue
                    if pk in existing_pair_keys:
                        continue
                    used_pairs.add(pk)
                    raw_candidates.append(
                        {
                            "word_a": wa,
                            "word_b": wb,
                            "label_a": la,
                            "label_b": lb,
                            "label_distance": ld,
                        }
                    )

                uniq_map: Dict[str, str] = {}
                for c in raw_candidates:
                    uniq_map[c["word_a"].lower()] = c["word_a"]
                    uniq_map[c["word_b"].lower()] = c["word_b"]
                uniq_words = sorted(uniq_map.values())
                if not uniq_words:
                    rounds.append(
                        {
                            "label_window": [l_lo, l_hi],
                            "label_pairs": len(candidate_label_pairs),
                            "raw_sampled": 0,
                            "word_distance_matched": 0,
                            "kept_after_validator": len(kept),
                        }
                    )
                    widen_used += widen_step
                    continue

                word_vectors = _embed_texts_batched(
                    uniq_words,
                    models_config_path=models_config_path,
                    model_name=embedding_model_name,
                    batch_size=256,
                )
                wv = {w.lower(): np.array(v, dtype=np.float64) for w, v in zip(uniq_words, word_vectors)}
                candidates: List[Dict[str, Any]] = []
                for c in raw_candidates:
                    va = wv.get(c["word_a"].lower())
                    vb = wv.get(c["word_b"].lower())
                    if va is None or vb is None:
                        continue
                    d = _cosine_distance(va, vb)
                    if not (elo <= d <= ehi):
                        continue
                    row = dict(c)
                    row["distance"] = d
                    candidates.append(row)
                total_candidates_before_validator += len(candidates)
                candidates.sort(key=lambda x: abs(x["distance"] - center))

                for c in tqdm(candidates, desc=f"validate {pair_type}-{tier.name}", unit="pair", leave=False):
                    ka = global_word_usage.get(c["word_a"].lower(), 0)
                    kb = global_word_usage.get(c["word_b"].lower(), 0)
                    if ka >= max_word_repeat or kb >= max_word_repeat:
                        continue
                    keep, reason = _llm_keep(
                        gateway,
                        model_cfg,
                        pair_type_human=f"{left_pool}-{right_pool}",
                        tier=tier.name,
                        word_a=c["word_a"],
                        label_a=c["label_a"],
                        word_b=c["word_b"],
                        label_b=c["label_b"],
                        distance=c["distance"],
                    )
                    if not keep:
                        continue
                    row = dict(c)
                    row["validator_reason"] = reason
                    kept.append(row)
                    global_word_usage[c["word_a"].lower()] = ka + 1
                    global_word_usage[c["word_b"].lower()] = kb + 1
                    if len(kept) >= keep_need:
                        break

                rounds.append(
                    {
                        "label_window": [l_lo, l_hi],
                        "label_pairs": len(candidate_label_pairs),
                        "raw_sampled": len(raw_candidates),
                        "word_distance_matched": len(candidates),
                        "kept_after_validator": len(kept),
                    }
                )
                if len(kept) >= keep_need:
                    break
                widen_used += widen_step

            report["pair_types"][pair_type]["tiers"][tier.name] = {
                "base_range": [tier.lo, tier.hi],
                "effective_range": [elo, ehi],  # word-distance hard range
                "widen_used": widen_used,
                "label_sampling_mode": "windowed_priority_expand_outward",
                "label_pair_candidates_all": len(all_pairs),
                "pair_candidates_before_validator": total_candidates_before_validator,
                "final_kept": len(kept),
                "target": tier.target,
                "existing_count": existing_count,
                "missing_before": max(0, tier.target - existing_count),
                "rounds": rounds,
            }

            for k in kept:
                pk = _parse_cob_item_pair_key(f"{k['word_a']} | {k['word_b']}")
                if pk is not None:
                    existing_pair_keys.add(pk)
                tasks.append(
                    {
                        "task_type": "combination",
                        "task_subtype": subtype_name,
                        "cob_item": f"{k['word_a']} | {k['word_b']}",
                        "distance": round(float(k["distance"]), 4),
                        "notes": (
                            f"tier={tier.name};labels={k['label_a']}+{k['label_b']};"
                            f"label_distance={k['label_distance']:.4f};validator={k['validator_reason']};"
                            f"backfill_round={len(rounds)}"
                        ),
                    }
                )

    tasks.sort(key=lambda x: (x["task_subtype"], x["distance"]))
    for t in tasks:
        if str(t.get("task_id") or "").strip():
            continue
        t["task_id"] = f"comb_{next_task_id:03d}"
        next_task_id += 1

    wb = Workbook()
    ws = wb.active
    ws.title = "combination_tasks"
    headers = ["task_id", "task_type", "task_subtype", "cob_item", "distance", "notes"]
    for c, h in enumerate(headers, start=1):
        ws.cell(1, c, h)
    for r, t in enumerate(tasks, start=2):
        ws.cell(r, 1, t["task_id"])
        ws.cell(r, 2, t["task_type"])
        ws.cell(r, 3, t["task_subtype"])
        ws.cell(r, 4, t["cob_item"])
        ws.cell(r, 5, t["distance"])
        ws.cell(r, 6, t["notes"])
    output_xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_xlsx_path)
    wb.close()

    if calibration_report_path is None:
        calibration_report_path = output_xlsx_path.with_suffix(".calibration.json")
    report["output_xlsx"] = str(output_xlsx_path)
    report["n_tasks"] = len(tasks)
    write_json(calibration_report_path, report)
    print(f"[combination] wrote {len(tasks)} tasks -> {output_xlsx_path}")
    print(f"[combination] wrote calibration report -> {calibration_report_path}")
