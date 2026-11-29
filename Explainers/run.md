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

`results/full`, `results/figures`, and `report/tables` were produced before the per-round discount fix. RQ1 and RQ2 both build discounted LinUCB inside the cached cell, so those two experiments have to be rerun with `--force` on this branch before those D-LinUCB numbers are used in the report. The other policies' rows are still from that same committed run. RQ3 does not use this policy.

The cell stamp in `experiments/common.py` now records `per-round-discount`. `experiments/run_all.py` compares that stamp with `results/<source>/meta.json` for whichever source is active. `results/full/meta.json` still has the old stamp, without `per-round-discount`. `results/fixture/meta.json` has no `metrics` field. Both stop until `--force`, instead of mixing the old D-LinUCB cells into the new update. `results/figures` is an older subsample figure set. Current figure output goes to `results/full/figures` or `results/fixture/figures`.
