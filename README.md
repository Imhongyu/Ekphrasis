# Ekphrasis: Measuring Visual Creative Ideation in Text-Only LLMs

Ekphrasis is a 400-task benchmark for asking a focused question: can a
text-only language model originate a useful, visually concrete, and genuinely
non-clichéd idea before any image is rendered?

The benchmark evaluates visual plans along three dimensions: Usefulness,
Expressiveness, and population-anchored Novelty. It covers four task families,
14 language models, checklist-guided pairwise judgments, active
Bradley-Terry ranking, and Typed Idea Graph novelty anchors.

![Ekphrasis benchmark overview](assets/overview.png)

## Quick start

Python 3.10 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make check
```

`make check` is offline and does not require an API key. It validates the
release structure and official counts, runs the release tests, and
compile-checks the Python source.

To regenerate the main figures and tables from the released data:

```bash
make figures
```

See [the reproducibility guide](docs/REPRODUCIBILITY.md) for the full set of
inspection, plotting, generation, evaluation, and paper commands.

## What is measured

| Dimension | Question |
|---|---|
| Usefulness | Does the visual plan satisfy the brief and its constraints? |
| Expressiveness | Does it specify a concrete, communicable image rather than polished but empty prose? |
| Novelty | Does it avoid or transform recurring visual clichés in the comparison population? |

The four task families are Abstraction, Combination, Transformation, and
Adaptation. Historical task identifiers and code paths use the spelling
`adaption`; this is preserved for compatibility with released artifacts.

![Ekphrasis judgment pipeline](assets/method.png)

## Released data

| Item | Count |
|---|---:|
| Unique tasks | 400 |
| Task families | 4 |
| Subject models | 14 |
| Generated idea samples | 16,800 |
| Official raw outputs | 5,600 |
| Official extracted outputs | 5,600 |
| Bad or missing official records | 0 |

The compact release includes the complete official extracted dataset, final
score summaries, reliability diagnostics, source data for manuscript figures,
human annotation materials, and selected rendered examples. Multi-gigabyte raw
pairwise logs and complete TIG caches are intentionally excluded.

## Main results

![Official active-BT model scores](analysis/data_driven_figures_tables_20260525/figures/fig_main_scores_data.png)

The leaderboard is available as a machine-readable CSV at
`final_complete_experiment_clean_data/data/runs/final_primary_activebt_400/primary_activebt_model_scores.csv`.
The results are multidimensional: similar overall VCI scores can arise from
different Usefulness, Expressiveness, and Novelty profiles.

## Visual examples

The repository includes a balanced twelve-image sample with three rendered
examples from each task family. Its manifest links each image back to the
corresponding task and visual plan.

![Balanced examples from four Ekphrasis task families](outputs/four_category_task_image_sample_20260526/contact_sheet.png)

## Repository layout

```text
.
├── src/                         Core runners, model clients, schemas, utilities
├── prompts/                     Generation, extraction, checklist, evaluation prompts
├── scripts/                     Validation, generation, evaluation, plotting entry points
├── config/                      Model definitions and full-run shard manifests
├── data/                        Released 400-task checklist inputs
├── final_complete_experiment_clean_data/
│   └── ...                      Official extracted data and final score artifacts
├── analysis/                    Figure outputs, tables, and source data
├── annotation/                  Human annotation workbooks and summaries
├── outputs/                     Compact visual and cross-modal demonstrations
├── paper/                       Non-anonymous arXiv-ready LaTeX source
├── docs/                        Reproducibility guide and release decisions
└── tests/                       Public release integrity tests
```

## Common commands

| Command | Purpose | API key |
|---|---|---|
| `make check` | Validate counts, paths, tests, and Python syntax | No |
| `make figures` | Regenerate main figures and tables | No |
| `make paper` | Compile `paper/main.tex` | No |
| `python scripts/run_generation_only_shards.py ...` | Regenerate model outputs | Yes |
| `python scripts/run_primary_activebt_400.py ...` | Rerun active-BT evaluation | Yes |

## Credentials and costs

Real credentials belong only in ignored `.env` files. Start from
`.env.example` or `.env.openrouter-image2.example`; never commit a populated
copy. Inspecting released results and regenerating figures are local. Full
generation, pairwise judging, and image rendering call external providers and
can incur substantial cost.

## Paper and citation

The complete non-anonymous source is in `paper/`. Until an arXiv identifier is
assigned, use the following provisional citation:

```bibtex
@misc{luo2026ekphrasis,
  title  = {Can Language Models Imagine Without Seeing? Ekphrasis: Measuring Visual Creative Ideation in Text-Only LLMs},
  author = {Hongyu Luo and He Wang and Huihao Jing and Hong Ting Tsang and Yuxuan Liu and Wuganjing Song and Yauwai Yim and Chunyang Li and Yangqiu Song},
  year   = {2026},
  note   = {arXiv preprint}
}
```

GitHub citation metadata is also provided in `CITATION.cff`.

## License

Project-authored software, scripts, prompts, and configuration are licensed
under the [Apache License 2.0](LICENSE). Benchmark data, author-created
annotations, documentation, paper source, figures, and project-authored media
are licensed under [CC BY 4.0](LICENSE-DATA).

See [LICENSE_SCOPE.md](LICENSE_SCOPE.md) for the exact scope and exclusions.
Individual model-generated outputs, generated images, ACL style files, cited
source datasets, and other third-party material may remain subject to their
original terms.
