#!/usr/bin/env python3
"""Validate the public Ekphrasis benchmark release package."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "final_complete_experiment_clean_data"


REQUIRED_PATHS = [
    "README.md",
    "requirements.txt",
    "src",
    "prompts",
    "config/full400_shards_v2_singlepass/manifest.yaml",
    "data/runs/20260503_0320_full/tasks_with_checklists_en",
    "final_complete_experiment_clean_data/clean_data_manifest.json",
    "final_complete_experiment_clean_data/official_extracted_all.jsonl",
    "final_complete_experiment_clean_data/clean_generation_dataset.xlsx",
    "final_complete_experiment_clean_data/data/runs/final_primary_activebt_400/primary_activebt_model_scores.csv",
    "analysis/data_driven_figures_tables_20260525/figures/fig_main_scores_data.png",
    "analysis/data_driven_figures_tables_20260525/source_data/source_data_primary_activebt_model_scores.csv",
    "analysis/figures/token_length_distributions_20260524/final_complete_clean_data/token_lengths_official_extracted_all.csv",
    "outputs/four_category_task_image_sample_20260526/contact_sheet.png",
    "outputs/text_tig_annotation_package_20260525/package_summary.json",
    "outputs/cross_modal_annotation_package_20260525/package_summary.json",
    "paper/figures",
    "paper/figures/source_data_main_results_figures.csv",
    "paper/figures/source_data_dimension_coupling.csv",
    "paper/figures/source_data_task_family_residuals.csv",
]


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def fail(message: str) -> None:
    print(f"FAIL: {message}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    missing = [rel for rel in REQUIRED_PATHS if not (ROOT / rel).exists()]
    if missing:
        fail("Missing required paths:\n  " + "\n  ".join(missing))

    manifest = json.loads((CLEAN / "clean_data_manifest.json").read_text(encoding="utf-8"))
    expected = {
        "unique tasks": (manifest.get("tasks") or {}).get("unique"),
        "model count": manifest.get("model_count"),
        "valid idea samples": (manifest.get("idea_samples") or {}).get("valid_total"),
        "valid raw outputs": (manifest.get("raw_outputs") or {}).get("valid_total"),
        "valid official extracted": (manifest.get("official_extracted") or {}).get("valid_total"),
    }
    required_values = {
        "unique tasks": 400,
        "model count": 14,
        "valid idea samples": 16800,
        "valid raw outputs": 5600,
        "valid official extracted": 5600,
    }
    for key, value in required_values.items():
        if expected.get(key) != value:
            fail(f"{key} expected {value}, got {expected.get(key)}")

    official_lines = count_jsonl(CLEAN / "official_extracted_all.jsonl")
    if official_lines != 5600:
        fail(f"official_extracted_all.jsonl expected 5600 rows, got {official_lines}")

    score_rows = count_csv_rows(
        CLEAN / "data" / "runs" / "final_primary_activebt_400" / "primary_activebt_model_scores.csv"
    )
    if score_rows != 14:
        fail(f"primary_activebt_model_scores.csv expected 14 model rows, got {score_rows}")

    demo_rows = count_csv_rows(ROOT / "outputs" / "four_category_task_image_sample_20260526" / "manifest.csv")
    if demo_rows != 12:
        fail(f"demo manifest expected 12 rows, got {demo_rows}")

    print("OK: public Ekphrasis release package validated")
    print(f"Root: {ROOT}")
    print("Core counts: 400 tasks, 14 models, 16,800 samples, 5,600 official outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
