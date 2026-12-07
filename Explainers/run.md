# Running the study

Run these from the repository root.

## Setup

Install [uv](https://docs.astral.sh/uv/) once, then:

```
uv sync
uv run pytest
```

`uv sync` installs Python 3.12 from `.python-version` and the locked dependencies, including the dev group. Pyarrow is in that install because the committed parquet fixture needs it. `uv run pytest` is the check that the environment is the one the study uses.

Two extras stay off the default install:

```
uv sync --extra embed
uv sync --extra data
```

`embed` is sentence-transformers and PyTorch, for a one-time MiniLM encoding. `data` is the Hugging Face download client. The frozen study uses character TF-IDF, so a normal run needs neither. This machine already has the RouterBench pickle.

## Everything at once

`experiments/run_final.py` runs the whole study in order and stops at the first failure:

```
uv run python experiments/run_final.py --source fixture            # 5k sample, about 20 minutes
uv run python experiments/run_final.py --source full --jobs 2      # full release
uv run python experiments/run_final.py --list                      # show the steps
```

The steps are tests, the fixture feature ablation (scores refreshed, frozen configs kept), RQ1-RQ3, tables, figures, the onboarding study and its report, and `check_results.py`. `--ablations` adds the onboarding inner-policy ablation (`configs/onboarding_policies.yaml`). `--only` and `--skip` take comma-separated step names. The log goes to `results/<source>/final_run.log`.

Without `--force` the run resumes. RQ1-RQ3 drop only the cells computed under older code or settings (`run_all.py --prune-stale`) and reuse the rest. Onboarding runs are cached by a hash of their settings. If a step fails or the machine sleeps, run the same command again.

`check_results.py` is the last step, and it can also run on its own. It checks that `meta.json` is current, and that every declared policy appears exactly once for every lambda, scenario, logger, target, estimator and seed. The declared sets are `RQ1_POLICIES`, `RQ2_POLICIES` and `RQ3_TARGETS` in `run_all.py`, and every cell asserts them as it runs. It also checks that the tables, figures and onboarding studies are complete. It writes `results/<source>/coverage.md` and exits 1 on any failure.

On the 5k sample, LaTeX tables go to `results/fixture/tables/`. Only the full release writes `report/tables/`, so a test run cannot overwrite the report.

## Fixture run

The fixture is the 5,000-row subsample at `data/fixtures/rb0_sample5k.parquet`. It writes `results/fixture/`.

PowerShell:

```
$env:RB_SOURCE = "fixture"
uv run python experiments/run_all.py --force
```

bash:

```
RB_SOURCE=fixture uv run python experiments/run_all.py --force
```

`results/fixture/meta.json` does not match the current stamp. It has no `metrics` field, so the first fixture run on this branch has to pass `--force`.

`RB_SOURCE` selects the data file and the results folder for `experiments/run_all.py`, `experiments/make_tables.py`, and `experiments/make_figures.py`. The PowerShell assignment lasts for the rest of that session. Clear it with `Remove-Item Env:RB_SOURCE` before a full run. The bash prefix applies to that one command only.

## Full run

With `RB_SOURCE` unset, the source is `full`. The loader looks for `data/raw/**/routerbench_0shot.pkl`.

```
uv run python experiments/run_all.py
uv run python experiments/make_tables.py
uv run python experiments/make_figures.py
```

`run_all.py` writes `results/full/rq1.csv`, `rq2.csv`, and `rq3.csv`. Each finished `(experiment, setting, seed)` cell is also saved under `results/full/cells/`. Those cell files are gitignored. A later run skips a cell only when that cell carries the current stamp. A cell with no stamp, or an older one, stops the run the same way a stale `meta.json` does. `--force` recomputes. A name limits the run:

```
uv run python experiments/run_all.py --force rq1 rq2
uv run python experiments/run_all.py rq3
```

`make_tables.py` reads the CSVs for the active source and writes LaTeX to `report/tables/`. `make_figures.py` writes PDF and PNG to `results/<source>/figures`. The default source puts figures in `results/full/figures`.

`results/fixture/` is the same layout for the 5,000-row run.

## Download

This machine already has `data/raw/routerbench_0shot.pkl`. If that file is missing, a full run stops and prints the download command. Install the data extra first, then fetch the official artefact:

```
uv sync --extra data
uv run hf download withmartian/routerbench --repo-type dataset --include "routerbench_0shot.pkl" --local-dir data/raw
```

That command is the one `src/router_bandit/data/loaders.py` raises when the path is absent. `pandas.read_pickle` executes code while unpickling, so the path should be that official `withmartian/routerbench` file. The full release is about 36,497 rows. A file that cleans down below 30,000 usable queries is rejected.

## Numbers already in the tree

`results/full` predates two changes: the per-round discount fix, and the `all-bandits` stamp that adds LinTS and PILOT-style to RQ2 and every bandit to the RQ3 targets. `run_final.py --source full` prunes those cells and recomputes them. The notes below describe the per-round discount fix.

### Before the per-round discount fix

`results/full` and `report/tables` were produced before the per-round discount fix. RQ1 and RQ2 both build discounted LinUCB inside the cached cell, so those two experiments have to be rerun with `--force` on this branch before those D-LinUCB numbers are used in the report. The other policies' rows are still from that same committed run. RQ3 does not use this policy.

The cell stamp in `experiments/common.py` now records `per-round-discount`. `experiments/run_all.py` compares that stamp with `results/<source>/meta.json` for whichever source is active. `results/full/meta.json` still has the old stamp, without `per-round-discount`. `results/fixture/meta.json` has no `metrics` field. Both stop until `--force`, instead of mixing the old D-LinUCB cells into the new update. Figures are written to `results/full/figures` or `results/fixture/figures`.

## Onboarding study

Runs after setup, independently of RQ1-RQ3. It does not read or write their cells or `meta.json`.

```
uv run python experiments/run_onboarding.py --jobs 2
uv run python experiments/onboarding_report.py
```

The first command writes `results/<source>/onboarding/onboarding.csv`. The second writes the summary CSVs, `report/tables/res_onboarding.tex` (`res_onboarding_fixture.tex` on the 5k sample) and `results/<source>/figures/onboarding_*`. Runs are cached per (newcomer, policy, strategy, seed) under `results/<source>/onboarding/cells/`, which is gitignored. See [onboarding.md](onboarding.md) for the design, flags and how to add a study.

