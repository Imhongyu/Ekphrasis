"""Read per-task labels from the abstraction task Excel sheet."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from openpyxl import load_workbook


def load_task_difficulties(
    xlsx_path: Path,
    sheet_name: str = "abstraction_tasks",
    limit: Optional[int] = None,
) -> Tuple[List[str], Dict[str, str]]:
    """Return (ordered task_ids, task_id -> difficulty label: hard / mid / easy / unknown)."""
    wb = load_workbook(xlsx_path, data_only=True)
    ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.active
    headers = [str(c.value).strip() if c.value is not None else "" for c in ws[1]]
    hi = {name: i for i, name in enumerate(headers)}
    tid_i = hi.get("task_id", 0)
    diff_i = hi.get("difficulty", 4)
    ordered: List[str] = []
    mapping: Dict[str, str] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        tid = row[tid_i] if tid_i < len(row) else None
        if not tid:
            continue
        tid_s = str(tid).strip()
        d = row[diff_i] if diff_i < len(row) else None
        mapping[tid_s] = str(d).strip().lower() if d is not None and str(d).strip() else "unknown"
        ordered.append(tid_s)
        if limit is not None and len(ordered) >= limit:
            break
    return ordered, mapping
