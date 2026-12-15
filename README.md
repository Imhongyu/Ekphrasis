<p align="center">
  <img src="assets/ekphrasis.svg" width="100%" alt="Ekphrasis · Can Language Models Imagine Without Seeing? · AAAI 2027 Main Track">
</p>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2608.06967">Paper</a></strong> &nbsp; · &nbsp;
  <strong><a href="#data-and-code">Data</a></strong> &nbsp; · &nbsp;
  <strong><a href="#results">Results</a></strong> &nbsp; · &nbsp;
  <strong><a href="#quick-start">Quick start</a></strong> &nbsp; · &nbsp;
  <strong><a href="#citation">Citation</a></strong>
</p>

**How would you draw a [crosscurrent][crosscurrent]?** GPT-5.4 imagined paper boats drifting in opposite directions along a narrow canal. Kimi K2.6 pictured two schools of carp weaving through the same submerged branch.

**Ekphrasis** measures visual creative ideation before rendering. We asked **14 language models** to turn the same [400 briefs][tasks] into written plans for a single image. We judged each plan on how well it fits the brief, how clearly it evokes a scene, and how far it departs from familiar solutions to that brief.

## Four ways to imagine a scene

<table>
  <tr>
    <th align="center" width="25%">Abstraction</th>
    <th align="center" width="25%">Combination</th>
    <th align="center" width="25%">Transformation</th>
    <th align="center" width="25%">Adaptation</th>
  </tr>
  <tr>
    <td align="center" width="25%">
      <a href="outputs/four_category_task_image_sample_20260526/prompts/abstraction/abs_095__gpt-5.4-openrouter.txt">
        <img src="outputs/four_category_task_image_sample_20260526/images/abstraction/abs_095__gpt-5.4-openrouter.png" width="100%" alt="A brittle leaf splinters between two fingertips"><br>
        Crispiness
      </a>
    </td>
    <td align="center" width="25%">
      <a href="outputs/four_category_task_image_sample_20260526/prompts/combination/comb_065__gpt-5.4-openrouter.txt">
        <img src="outputs/four_category_task_image_sample_20260526/images/combination/comb_065__gpt-5.4-openrouter.png" width="100%" alt="A Gothic spire rises out of broken asphalt"><br>
        Pothole + spire
      </a>
    </td>
    <td align="center" width="25%">
      <a href="outputs/four_category_task_image_sample_20260526/prompts/transformation/tfm_tem_012__gpt-5.4-openrouter.txt">
        <img src="outputs/four_category_task_image_sample_20260526/images/transformation/tfm_tem_012__gpt-5.4-openrouter.png" width="100%" alt="A wooden nightstand with a split drawer and peeling veneer"><br>
        A worn nightstand
      </a>
    </td>
    <td align="center" width="25%">
      <a href="outputs/four_category_task_image_sample_20260526/prompts/adaption/adp_0384__gpt-5.4-openrouter.txt">
        <img src="outputs/four_category_task_image_sample_20260526/images/adaption/adp_0384__gpt-5.4-openrouter.png" width="100%" alt="A family crosses a bridge of interlocking hands"><br>
        A path out of poverty
      </a>
    </td>
  </tr>
</table>

Select an image to compare its written plan with the rendering.

[All 12 examples][gallery] · [Sample manifest][manifest]

## Results

Gemini 3.1 Pro ranked first overall, but a different model led each dimension. Kimi K2.6 ranked **first in Novelty** and **ninth in both Usefulness and Expressiveness**.

| Model | Overall VCI | Usefulness | Expressiveness | Novelty |
| :--- | ---: | ---: | ---: | ---: |
| Gemini 3.1 Pro | **+0.96** | +0.61 | +1.19 | +1.08 |
| GPT-5.4 | +0.92 | **+1.53** | +0.65 | +0.60 |
| Claude Opus 4.7 | +0.73 | +0.59 | **+1.20** | +0.39 |
| DeepSeek V4 Pro | +0.70 | +0.49 | +0.70 | +0.90 |
| Kimi K2.6 | +0.68 | +0.13 | +0.26 | **+1.66** |

Top five by Overall VCI, with scores standardized across all 14 models. Bold marks the best score in each column.

[All 14 models (CSV)][scores] · [Bradley–Terry scores][bt] · [Reliability checks][reliability]

<details>
<summary><strong>View the full leaderboard and dimension trade-offs</strong></summary>

![All 14 models, dimension scores and the relationship between Usefulness and Novelty](analysis/data_driven_figures_tables_20260525/figures/fig_main_scores_data.png)

This plot uses the [original score scale][bt]. The table above uses the [standardized scores][scores] reported in the paper.

</details>

<details>
<summary><strong>How does Ekphrasis judge an idea?</strong></summary>

For each brief, a judge compares two anonymized plans using separate checklists.

- **Usefulness** asks whether the core idea satisfies the brief and its constraints.
- **Expressiveness** asks whether the description gives the reader enough detail to picture one scene.
- **Novelty** asks whether the core idea repeats a solution common among other models answering the same brief.

![Overview of the four task families, visual plans and evaluation dimensions](assets/overview.png)

For Novelty, we hold out both competing models. Three responses from each of the other 12 models give us 36 reference plans. Typed Idea Graphs group recurring solutions across those plans. For example, a fraying thread and a splintering matchstick can both depict [desperateness][desperateness] through the same idea of a breaking point.

![Checklist comparisons, graph construction and active Bradley–Terry ranking](assets/method.png)

We aggregate the pairwise judgments with Bradley–Terry models. [Evaluation prompts](prompts/) · [Human annotation materials](annotation/)

</details>

## Quick start

With Python 3.10+ and Make, you can check the release offline after cloning. This step needs no API key or third-party Python packages.

```bash
git clone https://github.com/Imhongyu/Ekphrasis.git
cd Ekphrasis
make check
```

To regenerate figures and tables from the released records, install the dependencies and use the virtual environment's Python.

```bash
make setup
make figures PYTHON=.venv/bin/python
```

Run `make paper` with `latexmk` installed to compile the [preprint source](paper/).

The commands above run without model calls. Generating new plans, judging them, and rendering images can incur charges. See the [reproducibility guide](docs/REPRODUCIBILITY.md) for these steps and keep credentials in an ignored `.env` file.

## Data and code

| Resource | Contents |
| :--- | :--- |
| [Task briefs and checklists][tasks] | 120 Abstraction, 90 Combination, 90 Transformation and 100 Adaptation tasks |
| [Official plans (JSONL)][plans] · [Spreadsheet][spreadsheet] | 5,600 plans, one per model and task |
| [Sample index][samples] | 16,800 generated ideas, three per model and task |
| [Figure data][figure-data] · [Annotations](annotation/) | Source tables, human judgments and validation materials |
| [Source](src/) · [Scripts](scripts/) · [Prompts](prompts/) · [Configuration](config/) | Generation, extraction, evaluation and plotting |

The [compact release](final_complete_experiment_clean_data/) omits raw pairwise logs and full graph caches. Task IDs and paths retain the original spelling `adaption` for compatibility.

## Citation

**Accepted at AAAI 2027, Main Technical Track.** [Read the paper](https://arxiv.org/abs/2608.06967) · [Download PDF](https://arxiv.org/pdf/2608.06967) · [Software citation](CITATION.cff)

```bibtex
@misc{luo2026ekphrasis,
  title         = {Can Language Models Imagine Without Seeing? {Ekphrasis}: Measuring Visual Creative Ideation in Text-Only {LLMs}},
  author        = {Hongyu Luo and He Wang and Huihao Jing and Hong Ting Tsang and
                   Yuxuan Liu and Wuganjing Song and Yauwai Yim and Chunyang Li and Yangqiu Song},
  year          = {2026},
  eprint        = {2608.06967},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  note          = {Accepted at AAAI 2027, Main Technical Track},
  url           = {https://arxiv.org/abs/2608.06967}
}
```

## License

Project code, scripts, prompts and configuration use [Apache 2.0](LICENSE). Project-authored data, annotations, documentation, paper source and figures use [CC BY 4.0](LICENSE-DATA). See [license scope and exclusions](LICENSE_SCOPE.md) for model outputs, generated images and third-party materials.

[crosscurrent]: data/runs/20260503_0320_full/tasks_with_checklists_en/abstraction/abs_031.json
[desperateness]: data/runs/20260503_0320_full/tasks_with_checklists_en/abstraction/abs_001.json
[tasks]: data/runs/20260503_0320_full/tasks_with_checklists_en/
[gallery]: outputs/four_category_task_image_sample_20260526/contact_sheet.png
[manifest]: outputs/four_category_task_image_sample_20260526/manifest.csv
[scores]: paper/figures/source_data_main_results_figures.csv
[bt]: final_complete_experiment_clean_data/data/runs/final_primary_activebt_400/primary_activebt_model_scores.csv
[reliability]: final_complete_experiment_clean_data/data/runs/final_primary_activebt_400/reliability_diagnostics_report.json
[plans]: final_complete_experiment_clean_data/official_extracted_all.jsonl
[spreadsheet]: final_complete_experiment_clean_data/clean_generation_dataset.xlsx
[samples]: final_complete_experiment_clean_data/idea_samples_index.csv
[figure-data]: analysis/data_driven_figures_tables_20260525/source_data/
