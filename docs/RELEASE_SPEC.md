# Release specification

## Objective

Publish a compact, non-anonymous Ekphrasis repository that lets readers inspect
the official 400-task results without credentials, regenerate the main figures
from released data, compile the paper, and rerun API-backed stages when they
provide their own credentials.

## Technical stack

Python 3.10 or newer, YAML configuration, JSON and JSONL experiment artifacts,
spreadsheet annotations, Matplotlib figures, and PDFLaTeX paper sources.

## Commands

```bash
make setup
make check
make figures
make paper
```

## Project structure

`src/` contains the benchmark implementation. `prompts/` contains prompt
templates. `config/` contains model and run definitions. `data/` and
`final_complete_experiment_clean_data/` contain the compact public data needed
for inspection and figure regeneration. `analysis/` and `outputs/` contain
paper-facing results and visual examples. `paper/` contains the non-anonymous
LaTeX source. `tests/` checks release integrity.

## Code style

Keep runnable entry points in `scripts/`, reusable implementation in `src/`,
and provider configuration in YAML. Preserve the historical spelling
`adaption` in task identifiers and paths because existing artifacts depend on
it. User-facing prose should use `Adaptation`.

## Testing strategy

The release validator checks required paths and official dataset counts. The
unit test suite checks the public paper identity and release-safe output paths.
Python byte compilation catches syntax errors without making API calls.

## Boundaries

Always keep credentials in ignored `.env` files and keep generated outputs
inside the repository. Ask before changing dataset or code licensing. Never
commit real API keys, local virtual environments, caches, or multi-gigabyte raw
run trees.

## Success criteria

1. `make check` passes without network access or API credentials.
2. The public README embeds the benchmark overview, method, results, and image
   examples.
3. The released paper source contains the full author list and compiles.
4. No file in the release exceeds GitHub's 100 MB per-file limit.
5. The original experiment and paper directories remain unchanged.

## License policy

Project-authored software is released under Apache 2.0. Copyrightable
project-authored research materials are released under CC BY 4.0. The root
`LICENSE_SCOPE.md` defines the boundary between these licenses and identifies
model-generated and third-party material that retains separate terms.
