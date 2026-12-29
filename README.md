<p align="center">
  <img src="assets/ekphrasis.svg" width="100%" alt="Ekphrasis. Can Language Models Imagine Without Seeing? Accepted at AAAI-27 (Main Technical Track).">
</p>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2608.06967">Paper</a></strong> ·
  <a href="#four-ways-to-imagine-a-scene">Examples</a> ·
  <a href="#results">Results</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#data-and-code">Data</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#citation">Citation</a>
</p>

**Ekphrasis** measures visual creative ideation in text-only language models. We asked **14 models** to write a visual plan for each of **[400 briefs](data/tasks.jsonl)** and compared their usefulness, expressiveness and novelty before rendering.

**How would you draw a [crosscurrent](assets/examples/README.md#crosscurrent)?** GPT-5.4 imagined paper boats drifting in opposite directions along a narrow canal. Kimi K2.6 pictured two schools of carp weaving through the same submerged branch.

## Four ways to imagine a scene

Select a rendering to read the brief and the model’s original visual plan.

<table>
  <tr>
    <td align="center" valign="top" width="50%">
      <a href="assets/examples/README.md#ceasefire">
        <img src="assets/examples/abs_032__gpt-5.4-openrouter.jpg" width="100%" alt="A white bandage ties the muzzles of two opposing cannons together"><br>
        <strong>Abstraction</strong><br>Ceasefire
      </a>
    </td>
    <td align="center" valign="top" width="50%">
      <a href="assets/examples/README.md#north-and-thunderstorm">
        <img src="assets/examples/comb_078__gemini-3.1-pro-preview-openrouter.jpg" width="100%" alt="A lightning bolt forms the north-pointing needle of a brass compass"><br>
        <strong>Combination</strong><br>North + thunderstorm
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="50%">
      <a href="assets/examples/README.md#an-axe-made-of-refraction">
        <img src="assets/examples/tfm_mat_024__gpt-5.4-openrouter.jpg" width="100%" alt="The transparent blade of an axe refracts the tree line behind it"><br>
        <strong>Transformation</strong><br>Axe made of refraction
      </a>
    </td>
    <td align="center" valign="top" width="50%">
      <a href="assets/examples/README.md#airport-wayfinding">
        <img src="assets/examples/adp_0186__gemini-3.1-pro-preview-openrouter.jpg" width="100%" alt="One continuous metal ribbon supports an airport map and a directional sign"><br>
        <strong>Adaptation</strong><br>Airport wayfinding
      </a>
    </td>
  </tr>
</table>

<p align="center">
  <a href="assets/examples/README.md">Visual plans</a> ·
  <a href="assets/coverage.png">Task coverage</a> ·
  <a href="assets/task-families.png">Image details</a>
</p>

## Results

**Gemini 3.1 Pro** ranked first overall. GPT-5.4 led in usefulness, Claude Opus 4.7 in expressiveness and Kimi K2.6 in novelty.

![Visual creative ideation scores for all 14 models and their ranks in usefulness and novelty](assets/scorecard.png)

<p align="center">
  <a href="results/leaderboard.csv">Full leaderboard</a> ·
  <a href="results/judgments.csv">60,000 judgments</a> ·
  <a href="results/reliability.json">Reliability checks</a>
</p>

<details>
<summary>How are the scores and ranks calculated?</summary>

For each task, the judge makes 50 comparisons per dimension. A and B refer to `presented_a` and `presented_b`. The [Bradley–Terry fit](evaluation/score.py) keeps repeated comparisons, weights decisive outcomes by confidence and uses ties for diagnostics.

A dimension score is the expected win percentage against the other 13 models. The [leaderboard](results/leaderboard.csv) reports two ways to combine these scores.

| Columns | Calculation |
| :--- | :--- |
| `overall_z`, `overall_z_rank` | Standardize each dimension across the 14 models, then average the three z-scores per model. The figure above uses this ranking. |
| `overall_vci`, `overall_rank` | Average the three expected win percentages per model. The CSV follows this ranking. |

</details>

## Evaluation

Each plan has a core idea and a visual description. A judge compares two anonymized plans for the same brief. We fit Bradley–Terry models to the pairwise judgments.

| Dimension | What the judge checks |
| :--- | :--- |
| Usefulness | Does the core idea meet the brief and its constraints? |
| Expressiveness | Can readers picture the same scene from the description? |
| Novelty | Does the idea avoid visual clichés common in other answers to this brief? |

![From the brief to the core idea, visual description and evaluation](assets/overview.png)

<details>
<summary>Pairwise evaluation and Typed Idea Graphs</summary>

![Checklist-guided comparisons, active sampling and score aggregation](assets/method.png)

What makes a visual idea familiar? For the brief *desperateness*, one plan shows a fraying rope about to snap. Another shows a glass sphere cracking around a clock. Both capture the same instant just before something breaks.

To identify recurring patterns, we set aside the two models being compared. The other 12 models contribute three plans each. A Typed Idea Graph (TIG) connects motifs and mechanisms across these plans. The novelty checklist asks whether each idea repeats, transforms or avoids those patterns.

<p align="center">
  <img src="assets/tig.png" width="560" alt="A Typed Idea Graph groups recurring motifs and mechanisms across 36 reference plans.">
</p>

The [leave-two-models-out code](evaluation/tig.py) filters both models from atom provenance, recomputes coverage and retains graph centrality and convergence. One independently clustered profile includes its original clusters and falls outside the primary novelty judgments.

</details>

## Data and code

The 400 briefs cover **120** abstraction, **90** combination, **90** transformation and **100** adaptation tasks.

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

<details>
<summary>How do the files fit together?</summary>

- Join briefs and checklists by `task_id`. The adaptation family uses `adaption` in the data.
- Join official plans by `task_id` and `model_id`. Each plan contains the core idea and visual description extracted from sample 0 for scoring.
- Use `response_id` in an atom’s provenance to find the original candidate text used for the graph. Each novelty reference identifies a task and its two excluded models.

</details>

## Quick start

Run these commands from the repository root with Python 3.10 or later. They run offline using the standard library.

**Recompute the leaderboard.** The first command checks all scores and ranks against the released table. The second prints the recomputed CSV.

```bash
python3 evaluation/score.py --check
python3 evaluation/score.py
```

**Inspect a comparison.** See which motifs the novelty checklist uses when comparing DeepSeek-R1 and Claude Opus 4.7 on *desperateness*.

```bash
python3 -m evaluation.pairwise abs_001 deepseek-r1-openrouter claude-opus-4.7-openrouter
```

Use `--dimension usefulness` or `--dimension expressiveness` for the other checklists. Add `--show prompt` to see the anonymized judge input. For novelty, `--show clusters` and `--show summary-prompt` expose the inputs to the [checklist generation step](evaluation/prompts.py).

## Citation

Accepted at **AAAI-27 (Main Technical Track)**. [Preprint PDF](https://arxiv.org/pdf/2608.06967) · [Software citation](CITATION.cff)

```bibtex
@misc{luo2026ekphrasis,
  title         = {Can Language Models Imagine Without Seeing? {Ekphrasis}: Measuring Visual Creative Ideation in Text-Only {LLMs}},
  author        = {Hongyu Luo and He Wang and Huihao Jing and Hong Ting Tsang and
                   Yuxuan Liu and Wuganjing Song and Yauwai Yim and Chunyang Li and Yangqiu Song},
  year          = {2026},
  eprint        = {2608.06967},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  note          = {Accepted at AAAI-27 (Main Technical Track)},
  url           = {https://arxiv.org/abs/2608.06967}
}
```

## License

[Apache 2.0](LICENSE) covers the code and prompts. [CC BY 4.0](LICENSE-DATA) covers project-authored data and documentation. See [license scope and exclusions](LICENSE_SCOPE.md) for model outputs, generated images and third-party materials.
