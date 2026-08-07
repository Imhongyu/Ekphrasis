import json
from pathlib import Path
from typing import Any, Dict, List


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list_task_files(tasks_root: Path, task_type: str) -> List[Path]:
    task_dir = tasks_root / task_type
    if not task_dir.exists():
        return []
    return sorted(task_dir.glob("*.json"))
