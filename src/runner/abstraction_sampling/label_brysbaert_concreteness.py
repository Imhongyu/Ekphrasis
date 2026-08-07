"""
LLM batch-labeling for Brysbaert concreteness norms sheet: add column `label` (category slug).

Intended as a task-prep step before building abstraction (or related) benchmarks.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from openpyxl import load_workbook
from tqdm import tqdm

from prompts.abstraction_sampling.brysbaert_concreteness_label import LABEL_SLUGS, SYSTEM, build_user_message
from src.clients.llm_gateway import LLMGateway
from src.utils.io import write_json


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


def _validate_slug(v: str) -> str:
    s = v.strip().lower().replace(" ", "_").replace("-", "_")
    # Short slugs (current)
    if s in LABEL_SLUGS:
        return s
    # Legacy long slugs from earlier runs / model drift
    legacy = {
        "emotional_psychological": "emotional",
        "relational_structural": "relational",
        "process_temporal": "process",
        "mathematical_logical": "mathematical",
        "perceptual_qualia": "perceptual",
        "emotionalpsychological": "emotional",
        "relationalstructural": "relational",
        "processtemporal": "process",
        "mathematicallogical": "mathematical",
        "perceptualqualia": "perceptual",
    }
    if s in legacy:
        return legacy[s]
    return "other"


def _batch_worker(
    args: Tuple[int, List[Tuple[int, str]], Dict[str, Any]],
) -> Tuple[int, Dict[int, str], Optional[str]]:
    batch_id, lines, model_cfg = args
    gateway = LLMGateway()
    if not gateway.supports_model(model_cfg):
        return (batch_id, {}, f"unsupported model {model_cfg.get('name')}")

    indexed_for_prompt = [(i, w) for i, (_, w) in enumerate(lines)]
    user = build_user_message(indexed_for_prompt)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]

    last_err: Optional[str] = None
    for attempt in range(2):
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
                row_map[excel_row] = _validate_slug(slug)
            return (batch_id, row_map, None)
        except Exception as e:
            last_err = str(e)
    return (batch_id, {}, last_err)


def run_label_brysbaert_concreteness(
    xlsx_path: Path,
    models_config_path: Path,
    model_name: str = "gpt-5.4-mini-openrouter",
    sheet_name: str = "Sheet1",
    word_column: str = "Word",
    label_column: str = "label",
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

    xlsx_path = xlsx_path.resolve()
    if not xlsx_path.is_file():
        raise FileNotFoundError(xlsx_path)

    wb = load_workbook(xlsx_path)
    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(f"Sheet not found: {sheet_name!r}, have {wb.sheetnames}")
    ws = wb[sheet_name]
    headers = [c.value for c in ws[1]]
    headers_norm = [str(h).strip() if h is not None else "" for h in headers]
    try:
        word_col_idx = headers_norm.index(word_column) + 1
    except ValueError:
        wb.close()
        raise ValueError(f"Column {word_column!r} not in first row: {headers_norm}")

    if label_column in headers_norm:
        label_col_idx = headers_norm.index(label_column) + 1
    else:
        label_col_idx = len(headers_norm) + 1

    rows_to_fill: List[Tuple[int, str]] = []
    for r in range(2, ws.max_row + 1):
        wcell = ws.cell(row=r, column=word_col_idx).value
        word = str(wcell).strip() if wcell is not None else ""
        if not word:
            continue
        existing = ws.cell(row=r, column=label_col_idx).value
        if not force and existing is not None and str(existing).strip() != "":
            continue
        rows_to_fill.append((r, word))

    wb.close()

    total = len(rows_to_fill)
    n_batches = (total + batch_size - 1) // batch_size if total else 0

    if dry_run:
        print(
            f"[dry-run] rows to label: {total}, batches (~{batch_size}): {n_batches}, parallel workers: {max_workers}"
        )
        return

    if total == 0:
        print("Nothing to label (all rows have label or empty words). Use --force to relabel.")
        return

    model_cfg = _load_model_config(models_config_path, model_name)
    gateway = LLMGateway()
    if not gateway.supports_model(model_cfg):
        raise ValueError(f"No runtime for model: {model_name}")

    batches: List[List[Tuple[int, str]]] = [rows_to_fill[i : i + batch_size] for i in range(0, total, batch_size)]
    worker_args = [(bid, batch, model_cfg) for bid, batch in enumerate(batches)]

    results: Dict[int, str] = {}
    errors: List[Dict[str, Any]] = []

    desc = f"label [{model_name}] batches"
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_batch_worker, a): a[0] for a in worker_args}
        it = as_completed(futures)
        pbar = tqdm(it, total=len(futures), desc=desc, unit="batch") if progress else it
        for fut in pbar:
            batch_id, row_map, err = fut.result()
            if err:
                errors.append({"batch_id": batch_id, "error": err})
                if progress:
                    tqdm.write(f"[label] batch {batch_id} failed: {err}")
            else:
                for row_idx, slug in row_map.items():
                    results[row_idx] = slug

    if errors and log_failed_path:
        write_json(log_failed_path, {"errors": errors, "model": model_name, "xlsx": str(xlsx_path)})

    wb = load_workbook(xlsx_path)
    ws = wb[sheet_name]
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    if label_column not in headers:
        label_col_idx = len(headers) + 1
        ws.cell(row=1, column=label_col_idx, value=label_column)
    else:
        label_col_idx = headers.index(label_column) + 1

    for row_idx, slug in sorted(results.items()):
        ws.cell(row=row_idx, column=label_col_idx, value=slug)

    wb.save(xlsx_path)
    wb.close()

    print(f"[label] wrote {len(results)} labels to column {label_column!r} in {xlsx_path}")
    if errors:
        print(
            f"[label] {len(errors)} batch(es) failed; file updated with successful batches only. "
            "Re-run with --force to fill gaps or fix errors. Use --log-failed for JSON details."
        )
