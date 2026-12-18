<p align="center">
  <img src="assets/ekphrasis.svg" width="100%" alt="Ekphrasis · Can Language Models Imagine Without Seeing?">
</p>

<p align="center"><strong>Accepted at AAAI-27 (Main Technical Track).</strong></p>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2608.06967">Paper</a></strong> &nbsp; · &nbsp;
  <strong><a href="#four-ways-to-imagine-a-scene">Examples</a></strong> &nbsp; · &nbsp;
  <strong><a href="#results">Results</a></strong> &nbsp; · &nbsp;
  <strong><a href="#evaluation">Evaluation</a></strong> &nbsp; · &nbsp;
  <strong><a href="#quick-start">Quick start</a></strong> &nbsp; · &nbsp;
  <strong><a href="#data-and-code">Data</a></strong> &nbsp; · &nbsp;
  <strong><a href="#citation">Citation</a></strong>
</p>

**How would you draw a [crosscurrent][crosscurrent]?** GPT-5.4 imagined paper boats drifting in opposite directions along a narrow canal. Kimi K2.6 pictured two schools of carp weaving through the same submerged branch.

**Ekphrasis** measures visual creative ideation before rendering. We asked **14 language models** to turn the same [400 briefs][tasks] into written plans for a single image. We judged each plan on how well it fits the brief, how clearly it evokes a scene, and how far it departs from familiar solutions to that brief.

![Ekphrasis turns a brief into a core idea and a visual description, then evaluates the plan before rendering](assets/overview.png)

## Four ways to imagine a scene

Select an image to read the brief and the model’s visual plan.

<table>
  <tr>
    <th align="center" width="25%">Abstraction</th>
    <th align="center" width="25%">Combination</th>
    <th align="center" width="25%">Transformation</th>
    <th align="center" width="25%">Adaptation</th>
  </tr>
  <tr>
    <td align="center" width="25%">
      <a href="outputs/cross_modal_grounding_20260525/prompts/abstraction/abs_036/gpt-5.4-openrouter.txt">
        <img src="assets/examples/abs_036__gpt-5.4-openrouter.jpg" width="100%" alt="A white bandage ties the muzzles of two opposing cannons together"><br>
        Ceasefire
      </a>
    </td>
    <td align="center" width="25%">
      <a href="outputs/cross_modal_grounding_20260525/prompts/combination/comb_076/gemini-3.1-pro-preview-openrouter.txt">
        <img src="assets/examples/comb_076__gemini-3.1-pro-preview-openrouter.jpg" width="100%" alt="A lightning bolt forms the north-pointing needle of a brass compass"><br>
        North + thunderstorm
      </a>
    </td>
    <td align="center" width="25%">
      <a href="outputs/cross_modal_grounding_20260525/prompts/transformation/tfm_mat_024/gpt-5.4-openrouter.txt">
        <img src="assets/examples/tfm_mat_024__gpt-5.4-openrouter.jpg" width="100%" alt="The transparent blade of an axe refracts the tree line behind it"><br>
        Axe made of refraction
      </a>
    </td>
    <td align="center" width="25%">
      <a href="outputs/cross_modal_grounding_20260525/prompts/adaption/adp_0186/gemini-3.1-pro-preview-openrouter.txt">
        <img src="assets/examples/adp_0186__gemini-3.1-pro-preview-openrouter.jpg" width="100%" alt="One continuous metal ribbon supports an airport map and a directional sign"><br>
        Airport wayfinding
      </a>
    </td>
  </tr>
</table>

<details>
<summary><strong>Explore the task families and the details in each image</strong></summary>

<p align="center">
  <a href="assets/coverage.png"><img src="assets/coverage.png" width="52%" alt="The inner ring shows the three evaluation dimensions, the middle ring shows the four task families, and the outer ring shows their subtypes"></a>
  <a href="assets/task-families.png"><img src="assets/task-families.png" width="45%" alt="Close-ups show the knot, lightning needle, refracted trees and folded sign that fulfill the four briefs"></a>
</p>

</details>

[12-image gallery][gallery] · [Sample manifest][manifest]

## Results

Gemini 3.1 Pro ranked first overall, but a different model led each dimension. Kimi K2.6 ranked **first in Novelty** and **ninth in both Usefulness and Expressiveness**.

![Standardized VCI scores for all 14 models and their relative ranks in Usefulness and Novelty](assets/scorecard.png)

[All 14 models (CSV)][scores] · [Bradley–Terry scores][bt] · [Reliability checks][reliability]

<details>
<summary><strong>Top five models by Overall VCI</strong></summary>

| Model | Overall VCI | Usefulness | Expressiveness | Novelty |
| :--- | ---: | ---: | ---: | ---: |
| Gemini 3.1 Pro | **+0.96** | +0.61 | +1.19 | +1.08 |
| GPT-5.4 | +0.92 | **+1.53** | +0.65 | +0.60 |
| Claude Opus 4.7 | +0.73 | +0.59 | **+1.20** | +0.39 |
| DeepSeek V4 Pro | +0.70 | +0.49 | +0.70 | +0.90 |
| Kimi K2.6 | +0.68 | +0.13 | +0.26 | **+1.66** |

Bold marks the best score in each column. To reproduce the chart order, sort the [standardized scores][scores] by `overall_z` before rounding.

</details>

<details>
<summary><strong>Do people prefer the images from higher-ranked models?</strong></summary>

In 142 of 147 decisive comparisons, people preferred the image from the model with the higher text score. When we pooled judgments by model pair, all 15 pairs favored the higher-ranked model.

<p align="center">
  <img src="assets/preference-agreement.png" width="640" alt="Larger gaps in text scores correspond to stronger image preferences across 15 model pairs, with a Spearman correlation of 0.73">
</p>

</details>

## Evaluation

For each brief, a judge compares two anonymized plans using separate checklists.

- **Usefulness** asks whether the core idea satisfies the brief and its constraints.
- **Expressiveness** asks whether the description gives the reader enough detail to picture one scene.
- **Novelty** asks whether the core idea repeats a solution common among other models answering the same brief.

![Paired visual plans, dimension-specific checklists, active Bradley–Terry sampling and score aggregation](assets/method.png)

We aggregate the pairwise judgments with Bradley–Terry models. [Evaluation prompts](prompts/) · [Human annotation materials](annotation/)

<details>
<summary><strong>How do Typed Idea Graphs identify recurring ideas?</strong></summary>

For Novelty, we hold out both competing models. Three responses from each of the other 12 models give us 36 reference plans. Typed Idea Graphs group recurring solutions across those plans. For example, a fraying thread and a splintering matchstick can both depict [desperateness][desperateness] through the same idea of a breaking point.

<p align="center">
  <img src="assets/tig.png" width="560" alt="The graph connects concepts, motifs, mechanisms, purposes and audiences from 36 reference plans to identify recurring ideas for the Novelty checklist">
</p>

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

[Read the paper](https://arxiv.org/abs/2608.06967) · [Download PDF](https://arxiv.org/pdf/2608.06967) · [Software citation](CITATION.cff)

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
