"""
Update `notes` with `conc_band=high|medium|low` from Brysbaert Conc.M.

Lexical SUBTLEX tier stays in column `difficulty` (`hard|mid|easy`) from the rebuild
script; this helper only writes concreteness strata for analysis/plots. It does not
overwrite `difficulty`.

Bands (same as pool builder):
  high   — 1.0 ≤ Conc.M ≤ 1.5   (high-abstract)
  medium — 1.5 < Conc.M < 2.0
  low    — 2.0 ≤ Conc.M ≤ 2.5   (low-abstract / 具象抽象)
Values outside [1.0, 2.5] or missing word → `unknown`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Optional

from openpyxl import load_workbook

from src.runner.abstraction_sampling.concreteness_bands import conc_m_band


def _load_word_conc_map(brysbaert_path: Path, sheet_name: str = "Sheet1") -> Dict[str, float]:
    """First occurrence of each lemma lowercased → Conc.M (needs Word + Conc.M only)."""
    wb = load_workbook(brysbaert_path, read_only=True, data_only=True)
    if sheet_name not in wb.sheetnames:
        wb.close()
        raise ValueError(f"Sheet {sheet_name!r} not in {wb.sheetnames}")
    ws = wb[sheet_name]
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    wi = headers.index("Word") + 1
    ci = headers.index("Conc.M") + 1
    out: Dict[str, float] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        w = row[wi - 1]
        c = row[ci - 1]
        if w is None or str(w).strip() == "":
            continue
        try:
            conc = float(c) if c is not None else None
        except (TypeError, ValueError):
            continue
        if conc is None:
            continue
        key = str(w).strip().lower()
        if key not in out:
            out[key] = conc
    wb.close()
    return out


def _merge_conc_band_into_notes(existing: Optional[str], band: str) -> str:
    token = f"conc_band={band}"
    text = str(existing or "").strip()
    if re.search(r"conc_band\s*=\s*\S+", text, flags=re.I):
        text = re.sub(r"conc_band\s*=\s*\S+", token, text, count=1, flags=re.I)
    else:
        text = f"{token}; {text}".strip() if text else token
    return text


def _lookup_conc(abs_concept: str, mmap: Dict[str, float]) -> Optional[float]:
    k = abs_concept.strip().lower()
    if k in mmap:
        return mmap[k]
    if " " in k:
        first = k.split()[0]
        if first in mmap:
            return mmap[first]
    return None


def run_annotate_abstraction_difficulty(
    template_path: Path,
    brysbaert_path: Path,
    sheet_tasks: str = "abstraction_tasks",
    brys_sheet: str = "Sheet1",
) -> None:
    mmap = _load_word_conc_map(brysbaert_path.resolve(), sheet_name=brys_sheet)

    wb = load_workbook(template_path)
    if sheet_tasks not in wb.sheetnames:
        wb.close()
        raise ValueError(f"Missing sheet {sheet_tasks!r}")
    ws = wb[sheet_tasks]
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    try:
        ai = headers.index("abs_concept") + 1
    except ValueError:
        wb.close()
        raise ValueError("Column abs_concept not found")

    if "notes" not in headers:
        nc = ws.max_column + 1
        ws.cell(row=1, column=nc, value="notes")
        notes_col = nc
    else:
        notes_col = headers.index("notes") + 1

    for r in range(2, ws.max_row + 1):
        cell = ws.cell(row=r, column=ai).value
        concept = str(cell).strip() if cell is not None else ""
        prev_notes = ws.cell(row=r, column=notes_col).value
        if not concept:
            ws.cell(
                row=r,
                column=notes_col,
                value=_merge_conc_band_into_notes(
                    str(prev_notes) if prev_notes is not None else None, "unknown"
                ),
            )
            continue
        conc = _lookup_conc(concept, mmap)
        if conc is None:
            ws.cell(
                row=r,
                column=notes_col,
                value=_merge_conc_band_into_notes(
                    str(prev_notes) if prev_notes is not None else None, "unknown"
                ),
            )
            continue
        band = conc_m_band(conc)
        label = band if band else "unknown"
        ws.cell(
            row=r,
            column=notes_col,
            value=_merge_conc_band_into_notes(
                str(prev_notes) if prev_notes is not None else None, label
            ),
        )

    wb.save(template_path)
    wb.close()
    print(f"[annotate] merged conc_band into notes in {template_path}")
