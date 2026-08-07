"""Inject profile-derived cliché checklist items into task files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.io import read_json, write_json


METHOD = "typed_idea_graph_hierarchical_leiden_v1"


def inject_profile_into_task(
    *,
    task_path: Path,
    profile_path: Path,
) -> bool:
    task = read_json(task_path)
    profile = read_json(profile_path)
    checklist_first_item = str(profile.get("checklist_first_item") or "").strip()
    if not checklist_first_item:
        raise ValueError(f"Missing checklist_first_item: {profile_path}")

    checklists = task.setdefault("checklists", {})
    novelty = checklists.setdefault("novelty", {})
    items = novelty.setdefault("novelty_checklist", [])
    if len(items) < 3:
        raise ValueError(f"Novelty checklist must have at least 3 items before injection: {task_path}")
    changed = items[0] != checklist_first_item
    items[0] = checklist_first_item
    task["cliche_profile"] = {
        "profile_path": str(profile_path),
        "replaced_item_index": 0,
        "method": METHOD,
        "ranked_cliches": profile.get("ranked_cliches", [])[:6],
    }
    write_json(task_path, task)
    return changed


def inject_profiles_for_run(
    *,
    run_dir: Path,
    task_types: list[str],
) -> dict[str, Any]:
    changed = 0
    total = 0
    missing: list[str] = []
    for task_type in task_types:
        task_dir = run_dir / "tasks_with_checklists" / task_type
        profile_dir = run_dir / "cliche_profiles" / task_type
        for task_path in sorted(task_dir.glob("*.json")):
            if task_path.name == "summary.json":
                continue
            total += 1
            profile_path = profile_dir / task_path.name
            if not profile_path.exists():
                missing.append(str(profile_path))
                continue
            if inject_profile_into_task(task_path=task_path, profile_path=profile_path):
                changed += 1
    return {"total": total, "changed": changed, "missing": missing}
