"""
LLM labels for **combination** task prep on Brysbaert sheet.

- Uses existing ``is_noun`` column: non-nouns are **not** sent to the LLM (no combo_label).
- Splits nouns by concreteness (Conc.M):
  - abstract pool: Conc.M ≤ ABSTRACT_THRESHOLD (default 2.5) → abstraction-style slugs
  - concrete pool: Conc.M ≥ CONCRETE_THRESHOLD (default 4.0) → concrete taxonomy slugs
  - mid band: strictly between → ``combo_pool=mid``, no LLM label
- Writes columns ``combo_pool`` and ``combo_label`` (creates headers if missing).
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from openpyxl import load_workbook
from tqdm import tqdm

from prompts.combination_sampling.brysbaert_combo_label import (
    ABSTRACT_LABEL_SLUGS,
    CONCRETE_LABEL_SLUGS,
    SYSTEM_ABSTRACT,
    SYSTEM_CONCRETE,
    build_user_message,
)
from src.clients.llm_gateway import LLMGateway
from src.runner.abstraction_sampling.brysbaert_noun_tag import parse_is_noun_cell
from src.utils.io import write_json

PoolKind = Literal["abstract", "concrete", "mid", "non_noun", "no_conc"]

ABSTRACT_THRESHOLD_DEFAULT = 2.5
CONCRETE_THRESHOLD_DEFAULT = 4.0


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
            params.setdefault("temperature", 0.15)
            params.setdefault("max_tokens", 8192)
            cfg["params"] = params
            return cfg
    raise ValueError(f"Model not found in config: {model_name}")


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


def _parse_labels_json(text: str) -> Dict[str, str]:
    raw = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", raw, re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    data = json.loads(raw)
    labels = data.get("labels")
    if not isinstance(labels, dict):
        raise ValueError("Missing top-level 'labels' object")
    return {str(k): str(v).strip() for k, v in labels.items()}


def _validate_abstract_slug(v: str) -> str:
    s = v.strip().lower().replace(" ", "_").replace("-", "_")
    if s in ABSTRACT_LABEL_SLUGS:
        return s
    legacy = {
        "emotional_psychological": "emotional",
        "relational_structural": "relational",
        "process_temporal": "process",
        "mathematical_logical": "mathematical",
        "perceptual_qualia": "perceptual",
    }
    if s in legacy:
        return legacy[s]
    return "other"


def _validate_concrete_slug(v: str) -> str:
    s = v.strip().lower().replace(" ", "_").replace("-", "_")
    if s in CONCRETE_LABEL_SLUGS:
        return s
    return "other"


def _find_column(headers_norm: List[str], candidates: Tuple[str, ...]) -> int:
    for c in candidates:
        if c in headers_norm:
            return headers_norm.index(c) + 1
    raise ValueError(f"None of {candidates!r} found in sheet headers: {headers_norm[:30]}...")


def _classify_pool(
    is_noun: bool,
    conc: Optional[float],
    abstract_thr: float,
    concrete_thr: float,
) -> PoolKind:
    if not is_noun:
        return "non_noun"
    if conc is None:
        return "no_conc"
    if conc <= abstract_thr:
        return "abstract"
    if conc >= concrete_thr:
        return "concrete"
    return "mid"


def _batch_worker(
    args: Tuple[str, int, List[Tuple[int, str]], Dict[str, Any]],
) -> Tuple[str, int, Dict[int, str], Optional[str]]:
    pool_kind, batch_id, lines, model_cfg = args
    gateway = LLMGateway()
    if not gateway.supports_model(model_cfg):
        return (pool_kind, batch_id, {}, f"unsupported model {model_cfg.get('name')}")

    system = SYSTEM_ABSTRACT if pool_kind == "abstract" else SYSTEM_CONCRETE
    indexed_for_prompt = [(i, w) for i, (_, w) in enumerate(lines)]
    user = build_user_message(indexed_for_prompt)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    last_err: Optional[str] = None
    for _attempt in range(2):
        try:
            resp = gateway.chat(model_config=model_cfg, messages=messages)
            text = gateway.extract_text(model_config=model_cfg, response=resp)
            parsed = _parse_labels_json(text)
            row_map: Dict[int, str] = {}
            for local_i in range(len(lines)):
                key = str(local_i)
                slug = parsed.get(key)
                if slug is None:
                    raise ValueError(f"Missing label for index {key}")
                excel_row = lines[local_i][0]
                if pool_kind == "abstract":
                    row_map[excel_row] = _validate_abstract_slug(slug)
                else:
                    row_map[excel_row] = _validate_concrete_slug(slug)
            return (pool_kind, batch_id, row_map, None)
        except Exception as e:
            last_err = str(e)
    return (pool_kind, batch_id, {}, last_err)


def run_label_brysbaert_combination(
    xlsx_path: Path,
    models_config_path: Path,
    model_name: str = "gpt-4o-mini-20240718-openrouter",
    sheet_name: str = "Sheet1",
    word_column: str = "Word",
    is_noun_column: str = "is_noun",
    conc_column_candidates: Tuple[str, ...] = ("Conc.M", "Conc.M ", "Concreteness"),
    combo_pool_column: str = "combo_pool",
    combo_label_column: str = "combo_label",
    abstract_threshold: float = ABSTRACT_THRESHOLD_DEFAULT,
    concrete_threshold: float = CONCRETE_THRESHOLD_DEFAULT,
    batch_size: int = 50,
    max_workers: int = 8,
    force: bool = False,
    dry_run: bool = False,
    progress: bool = True,
    log_failed_path: Optional[Path] = None,
) -> None:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    if abstract_threshold >= concrete_threshold:
        raise ValueError("abstract_threshold must be < concrete_threshold")

    xlsx_path = xlsx_path.resolve()
    if not xlsx_path.is_file():
        raise FileNotFoundError(xlsx_path)

    wb = load_workbook(xlsx_path)
    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(f"Sheet not found: {sheet_name!r}, have {wb.sheetnames}")
    ws = wb[sheet_name]
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    headers_norm = headers

    word_col_idx = _find_column(headers_norm, (word_column,))
    try:
        noun_col_idx = _find_column(headers_norm, (is_noun_column,))
    except ValueError as e:
        wb.close()
        raise ValueError(
            f"Missing {is_noun_column!r} column. Run noun tagging first (e.g. scripts/tag_brysbaert_is_noun_llm.py)."
        ) from e
    conc_col_idx = _find_column(headers_norm, conc_column_candidates)

    combo_pool_col_idx: Optional[int] = None
    combo_label_col_idx: Optional[int] = None
    if not dry_run:
        if combo_pool_column not in headers_norm:
            combo_pool_col_idx = len(headers_norm) + 1
            ws.cell(row=1, column=combo_pool_col_idx, value=combo_pool_column)
            headers_norm = headers_norm + [combo_pool_column]
        else:
            combo_pool_col_idx = headers_norm.index(combo_pool_column) + 1
        if combo_label_column not in headers_norm:
            combo_label_col_idx = len(headers_norm) + 1
            ws.cell(row=1, column=combo_label_col_idx, value=combo_label_column)
            headers_norm = headers_norm + [combo_label_column]
        else:
            combo_label_col_idx = headers_norm.index(combo_label_column) + 1
    else:
        if combo_label_column in headers_norm:
            combo_label_col_idx = headers_norm.index(combo_label_column) + 1

    rows_abstract: List[Tuple[int, str]] = []
    rows_concrete: List[Tuple[int, str]] = []

    for r in range(2, ws.max_row + 1):
        wcell = ws.cell(row=r, column=word_col_idx).value
        word = str(wcell).strip() if wcell is not None else ""
        if not word:
            continue
        is_noun = parse_is_noun_cell(ws.cell(row=r, column=noun_col_idx).value)
        conc = _parse_float_cell(ws.cell(row=r, column=conc_col_idx).value)
        pool = _classify_pool(is_noun, conc, abstract_threshold, concrete_threshold)

        if not dry_run:
            assert combo_pool_col_idx is not None and combo_label_col_idx is not None
            ws.cell(row=r, column=combo_pool_col_idx, value=pool)

        existing_label = None
        if combo_label_col_idx is not None:
            existing_label = ws.cell(row=r, column=combo_label_col_idx).value

        if pool in ("non_noun", "mid", "no_conc") and not dry_run:
            assert combo_label_col_idx is not None
            ws.cell(row=r, column=combo_label_col_idx, value=None)

        if not force and existing_label is not None and str(existing_label).strip() != "":
            continue

        if pool == "abstract":
            rows_abstract.append((r, word))
        elif pool == "concrete":
            rows_concrete.append((r, word))

    n_abs = len(rows_abstract)
    n_con = len(rows_concrete)
    if dry_run:
        wb.close()
        n_batches = (n_abs + batch_size - 1) // batch_size + (n_con + batch_size - 1) // batch_size
        print(
            f"[dry-run] abstract-pool noun rows to label: {n_abs}, concrete-pool: {n_con}, "
            f"batches (~{batch_size}): {n_batches}, workers: {max_workers}"
        )
        return

    wb.save(xlsx_path)
    wb.close()

    if n_abs == 0 and n_con == 0:
        print("Nothing to LLM-label (no abstract/concrete nouns needing combo_label). Use --force to relabel.")
        return

    model_cfg = _load_model_config(models_config_path, model_name)
    gw = LLMGateway()
    if not gw.supports_model(model_cfg):
        raise ValueError(f"No runtime for model: {model_name}")

    batches_abs: List[List[Tuple[int, str]]] = [rows_abstract[i : i + batch_size] for i in range(0, n_abs, batch_size)]
    batches_con: List[List[Tuple[int, str]]] = [rows_concrete[i : i + batch_size] for i in range(0, n_con, batch_size)]

    worker_args: List[Tuple[str, int, List[Tuple[int, str]], Dict[str, Any]]] = []
    for bid, batch in enumerate(batches_abs):
        worker_args.append(("abstract", bid, batch, model_cfg))
    for bid, batch in enumerate(batches_con):
        worker_args.append(("concrete", bid, batch, model_cfg))

    results: Dict[int, str] = {}
    errors: List[Dict[str, Any]] = []

    desc = f"combo label [{model_name}]"
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_batch_worker, a): a for a in worker_args}
        it = as_completed(futures)
        pbar = tqdm(it, total=len(futures), desc=desc, unit="batch") if progress else it
        for fut in pbar:
            pool_kind, batch_id, row_map, err = fut.result()
            if err:
                errors.append({"pool": pool_kind, "batch_id": batch_id, "error": err})
                if progress:
                    tqdm.write(f"[combo label] {pool_kind} batch {batch_id} failed: {err}")
            else:
                for row_idx, slug in row_map.items():
                    results[row_idx] = slug

    wb = load_workbook(xlsx_path)
    ws = wb[sheet_name]
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    if combo_label_column not in headers:
        combo_label_col_idx = len(headers) + 1
        ws.cell(row=1, column=combo_label_col_idx, value=combo_label_column)
    else:
        combo_label_col_idx = headers.index(combo_label_column) + 1

    for row_idx, slug in sorted(results.items()):
        ws.cell(row=row_idx, column=combo_label_col_idx, value=slug)

    wb.save(xlsx_path)
    wb.close()

    print(f"[combo label] wrote {len(results)} labels to column {combo_label_column!r} in {xlsx_path}")
    if errors:
        print(
            f"[combo label] {len(errors)} batch(es) failed; file updated with successful batches only. "
            "Re-run with --force to fill gaps."
        )
    if log_failed_path and errors:
        write_json(
            log_failed_path,
            {"errors": errors, "model": model_name, "xlsx": str(xlsx_path)},
        )
