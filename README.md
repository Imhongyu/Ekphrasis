# Ekphrasis Benchmark

[Paper](https://arxiv.org/abs/2608.06967) · [Leaderboard](results/leaderboard.csv) · [Citation](CITATION.cff)

Ekphrasis evaluates how well text-only language models turn a brief into a visual plan. Each plan pairs a core idea with a description of a single image. The benchmark covers 120 abstraction, 90 combination, 90 transformation and 100 adaptation tasks.

## Data

| Resource | Records | Contents |
| :--- | ---: | :--- |
| [Tasks](data/tasks.jsonl) | 400 | Generation prompts, constraints, task families and subtypes |
| [Checklists](data/checklists.jsonl) | 400 | Usefulness of the core idea and expressiveness of the visual description |
| [Novelty references](data/tig/novelty.jsonl.gz) | 36,400 | Task-specific clichés for all 91 model pairs per task |
| [Official responses](data/responses.jsonl) | 5,600 | One evaluated plan per task and model |
| [Candidate index and text](data/tig/candidates.csv) | 16,800 | Three plans per task and model for graph construction |
| [Typed Idea Graphs](data/tig/graphs.jsonl.gz) | 400 | Atoms, provenance, edges and ranked clusters |
| [Pairwise judgments](results/judgments.csv) | 60,000 | Presentation order, winner, confidence and repeat index |
| [Scores](results/leaderboard.csv) · [Reliability](results/reliability.json) | 14 models | Bradley–Terry skills, scores, ranks and diagnostic statistics |

Join tasks by `task_id` and responses by `task_id` and `model_id`. The data uses `adaption` for adaptation. Each atom's `response_id` links to the candidate text. Official responses use the evaluated extraction of sample 0, which can differ from the text used to build the graph.

## Recompute the leaderboard

Run from this directory with Python 3.10 or later. All commands work offline with the standard library.

```bash
python3 evaluation/score.py --check
python3 evaluation/score.py
```

The first command checks the released scores and ranks. The second prints the recomputed CSV. Each task has 50 judgments per dimension. A and B refer to `presented_a` and `presented_b`. The fit weights decisive outcomes by confidence and keeps ties for diagnostics. Retain repeated judgments.

Each dimension score is the expected win percentage against the other 13 models. The original run ranks the mean of these scores (`overall_vci`, `overall_rank`). The paper standardizes each dimension across the 14 models, then averages the three z-scores per model (`overall_z`). Ranking this mean (`overall_z_rank`) switches DeepSeek-R1 and Grok 4.3 at positions 6 and 7.

## Inspect a comparison

```bash
python3 -m evaluation.pairwise tfm_con_024 deepseek-r1-openrouter claude-opus-4.7-openrouter
```

The default output is the novelty checklist. Use `--dimension usefulness` or `--dimension expressiveness` for the other checklists. Add `--show prompt` to see the anonymized judge input.

For novelty, [leave-two-models-out code](evaluation/tig.py) filters both models from atom provenance, leaving 36 plans from 12 models. It recomputes coverage and retains graph centrality and convergence. The release includes the original model-generated references so that checklist assembly needs no API calls. Use `--show clusters` or `--show summary-prompt` to inspect the inputs to that step. One separately clustered profile includes its original clusters and falls outside the primary novelty judgments.

The [evaluation rules](evaluation/prompts.py) and code use [Apache 2.0](LICENSE). Project-authored data uses [CC BY 4.0](LICENSE-DATA). See [license scope](LICENSE_SCOPE.md) for model outputs.
