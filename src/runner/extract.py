import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

from src.utils.io import read_json, write_json


def _clean_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = value.strip()
    return text if text else None


def _extract_field(raw_output: str, labels: list[str]) -> Optional[str]:
    for label in labels:
        pattern = rf"(?is){label}\s*:?\s*(.+?)(?=\n\s*(?:###\s*)?(?:\d+\.\s*)?(?:Core\s*Idea|Idea|Visual\s*Description)\b|\Z)"
        match = re.search(pattern, raw_output)
        if match:
            return _clean_text(match.group(1))
    return None


def extract_from_raw_output(raw_output: str) -> Dict[str, Optional[str]]:
    idea = _extract_field(
        raw_output,
        [r"1\.\s*Core\s*Idea", r"###\s*Core\s*Idea", r"Core\s*Idea", r"Idea"],
    )
    visual_description = _extract_field(
        raw_output,
        [r"2\.\s*Visual\s*Description", r"###\s*Visual\s*Description", r"Visual\s*Description"],
    )
    return {"idea": idea, "visual_description": visual_description}


def run_extract(
    raw_outputs_root: str = "data/raw_outputs",
    extracted_root: str = "data/extracted",
) -> None:
    raw_root = Path(raw_outputs_root)
    if not raw_root.exists():
        print(f"No raw outputs directory: {raw_outputs_root}")
        return

    jobs: List[Tuple[Path, Path]] = []
    for model_dir in sorted([p for p in raw_root.iterdir() if p.is_dir()]):
        for raw_file in sorted(model_dir.glob("*.json")):
            jobs.append((model_dir, raw_file))

    bar = tqdm(jobs, desc="extract", unit="file", leave=True)
    for model_dir, raw_file in bar:
        model_name = model_dir.name
        raw_record = read_json(raw_file)
        task_id = raw_record.get("task_id", raw_file.stem)
        bar.set_postfix_str(f"{model_name}/{task_id}", refresh=False)
        model_id = raw_record.get("model_id", model_name)
        raw_output = raw_record.get("raw_output", "")

        parsed = extract_from_raw_output(raw_output)
        extracted_record = {
            "task_id": task_id,
            "model_id": model_id,
            "task_input": raw_record.get("task_input"),
            "raw_output": raw_output,
            "idea": parsed.get("idea"),
            "visual_description": parsed.get("visual_description"),
        }
        rid = raw_record.get("run_id")
        if rid:
            extracted_record["run_id"] = rid

        out_path = Path(extracted_root) / model_name / f"{task_id}.json"
        write_json(out_path, extracted_record)
