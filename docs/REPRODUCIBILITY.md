# Reproducibility guide

Ekphrasis separates inspection, deterministic regeneration, and paid model
calls so readers can start with the least expensive path.

## Level 1: inspect the released results

No API key or extra model call is required. The official package contains 400
tasks, 14 subject models, 16,800 idea samples, and 5,600 official extracted
outputs.

```bash
python3 scripts/validate_final_release.py
```

Useful entry points:

| Artifact | Path |
|---|---|
| Official extracted records | `final_complete_experiment_clean_data/official_extracted_all.jsonl` |
| Model scores | `final_complete_experiment_clean_data/data/runs/final_primary_activebt_400/primary_activebt_model_scores.csv` |
| Reliability diagnostics | `final_complete_experiment_clean_data/data/runs/final_primary_activebt_400/reliability_diagnostics_report.json` |
| Figure source data | `analysis/data_driven_figures_tables_20260525/source_data/` |
| Twelve rendered examples | `outputs/four_category_task_image_sample_20260526/` |

## Level 2: regenerate figures and tables

Install the Python dependencies, then run the plotting target. This uses the
released local data and does not call a model API.

```bash
make setup
.venv/bin/python scripts/plot_data_driven_figures_and_tables.py
```

Generated figures, tables, and source-data exports are written under
`analysis/data_driven_figures_tables_20260525/`. Paper-facing figure copies are
written to `paper/figures/`.

## Level 3: rerun generation or pairwise evaluation

Copy the environment template and add your own provider credentials:

```bash
cp .env.example .env
```

Full generation:

```bash
.venv/bin/python scripts/run_generation_only_shards.py \
  --manifest config/full400_shards_v2_singlepass/manifest.yaml \
  --models-config config/models.yaml \
  --shards 1-20
```

Primary active Bradley-Terry evaluation:

```bash
.venv/bin/python scripts/run_primary_activebt_400.py \
  --clean-root final_complete_experiment_clean_data \
  --task-source-root data/runs/20260503_0320_full/tasks_with_checklists_en
```

These stages make external model calls and can incur substantial cost. Review
the model lists, worker counts, and output directories before launching a full
run. Large raw logs and complete TIG caches are intentionally excluded from the
compact public release.

## Paper

The non-anonymous paper source is in `paper/`.

```bash
make paper
```

The build requires a LaTeX distribution with `latexmk` and the packages used by
the ACL template.
