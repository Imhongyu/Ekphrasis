# Combination Sampling Pipeline

This folder contains the full data-prep and sampling pipeline for `combination` tasks.

## File Layout

- `label_brysbaert_combination.py`
  - Input: `tasks/Brysbaert concreteness norms.xlsx`
  - Writes `combo_pool` and `combo_label`
  - Uses noun filter + concreteness thresholds and taxonomy prompts
- `build_combination_template.py`
  - Builds `tasks/combination_task_input_template.xlsx`
  - Supports normal full build and `backfill` mode
  - Uses:
    - label-distance for category sampling priority
    - word-distance as hard tier condition
    - validator LLM for final keep/drop
- `__init__.py`
  - Exposes:
    - `run_label_brysbaert_combination`
    - `run_build_combination_template`

## End-to-End Workflow

1) Label source words (one-time or refresh)
- Keep nouns only and assign combination labels by concrete/abstract pool.

```bash
python scripts/run_label_brysbaert_combination.py --workers 8
```

2) Build initial template
- Sample three pair types: `concrete_concrete`, `abstract_concrete`, `abstract_abstract`.
- For each, target tiers:
  - near: distance `[0.3, 0.5]`
  - medium: `[0.5, 0.7]`
  - far: `[0.7, 0.85]`

```bash
python scripts/run_build_combination_template.py
```

3) Backfill missing quotas (recommended)
- Read existing template and only sample missing subtype tiers.
- Keep existing rows; append new accepted rows only.

```bash
python scripts/run_build_combination_template.py \
  --backfill \
  --input-existing tasks/combination_task_input_template.xlsx \
  --out tasks/combination_task_input_template.xlsx \
  --report-out tasks/combination_task_input_template.backfill.json
```

## Sampling Logic Summary

- Category-distance centers (priority):
  - near center `0.40`
  - medium center `0.60`
  - far center `0.78`
- Expansion:
  - start around center with base half-width from tier
  - expand by `widen_step` until enough accepted samples or `widen_max`
- Candidate generation:
  - sample label pairs by center-weighted probability
  - sample word pairs under those label pairs
  - embed only sampled words (batched + retry)
- Hard filters:
  - word distance must be in the target tier range
  - no duplicate word pair (`cob_item`)
  - global max per-word repeat (`--max-word-repeat`, default `2`)
  - validator model (default `gpt-4o-mini-20240718-openrouter`) must keep

## Outputs

- Template xlsx:
  - `tasks/combination_task_input_template.xlsx`
  - columns: `task_id, task_type, task_subtype, cob_item, distance, notes`
- Reports:
  - full run: `tasks/combination_task_input_template.calibration.json`
  - backfill run: `tasks/combination_task_input_template.backfill.json`

Each report includes per-tier rounds:
- label sampling windows
- raw sampled counts
- word-distance matched counts
- kept-after-validator counts
