<h1 align="center">Adaptive Model Selection for LLMs<br>Using Contextual Bandits</h1>

<p align="center">
  <a href="report/paper/MSML635_Final_Paper.pdf"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="https://ameyhengle.github.io/MSML635-Project/"><b>Live demo</b></a> &nbsp;·&nbsp;
  <a href="notebooks/reproduce.ipynb"><b>Reproduce notebook</b></a> &nbsp;·&nbsp;
  <a href="https://umd0-my.sharepoint.com/:p:/g/personal/ameyhen_umd_edu/cQqbqUN6DYenT4seVeiuzuqVEgUBF1OQVzNVzVvzs4SFYes33w"><b>Slides</b></a>
</p>

<p align="center">
  MSML635 final project · Group 13 · University of Maryland, Fall 2026<br>
  Amey Hengle · Sawyer Byrd · Sujeet Madihalli
</p>

A router picks one LLM for each query and, in deployment, only learns how *that* model did. We
replay RouterBench (36,417 queries, 11 LLMs) as a stream with this one-reward feedback and test
how close bandit routers come to a router trained on every model's answer, how they handle a
model that fails, changes price or joins mid-stream, and whether logged decisions can rank
routers. The paper has the full study; this README covers setup and reproduction.

## System

<p align="center"><img src="assets/architecture.png" width="100%" alt="Pipeline. RouterBench is split by task family into calibration, stream and held-out rows and turned into TF-IDF features. The simulator replays the stream; in each round the router selects a model and receives only that model's reward. The full reward table stays hidden in env.truth and is read only by the evaluator, for regret, held-out replay and off-policy ground truth. A decision log records each choice with its selection probability."></p>

The simulator returns one reward per query; every model's reward stays in `env.truth`, which
only the evaluator reads. Shifts S1–S4 (new model, price ×5, query mix, silent failure) are
applied halfway through the 25,491-query stream.

## Main result

Stationary routing at cost penalty λ = 10 on the held-out split, mean over five seeds (Table 1
of the paper). Reward is quality − 10 × cost ÷ the largest per-query cost.

| Router | Reward | % of supervised | Quality | Cost (10⁻⁴ $/query) |
|---|---:|---:|---:|---:|
| Per-query oracle (upper bound) | 0.866 | 139.7 | 0.907 | 1.44 |
| Supervised, trained on all 11 labels | 0.620 | 100.0 | 0.687 | 2.37 |
| **LinTS** (bandit) | 0.615 | 99.2 | 0.662 | 1.67 |
| Discounted LinUCB (bandit) | 0.608 | 98.2 | 0.665 | 1.97 |
| LinUCB (bandit) | 0.597 | 96.3 | 0.643 | 1.64 |
| ε-greedy (bandit) | 0.582 | 93.9 | 0.656 | 2.57 |
| PILOT-style (bandit) | 0.580 | 93.5 | 0.619 | 1.38 |
| ParetoBandit, warm start (published) | 0.568 | 91.7 | 0.626 | 2.03 |
| ParetoBandit, cold start (published) | 0.555 | 89.5 | 0.624 | 2.43 |
| Zero Router (no query features) | 0.540 | 87.2 | 0.584 | 1.52 |
| Always GPT-4 | −0.150 | – | 0.781 | 32.59 |

Learning from one reward per query, LinTS reaches 99% of the fully supervised router's reward,
and 85% of GPT-4's quality at 5% of its cost. The shift, off-policy and onboarding results are
in the paper and the notebook.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AmeyHengle/MSML635-Project.git
cd MSML635-Project
uv sync --all-extras     # the package, tests, notebook, data download and the two baselines
uv run pytest            # 120 tests, under a minute
```

## Reproduce

### With the notebook (recommended)

```bash
uv run jupyter lab notebooks/reproduce.ipynb
```

Run all cells. By default it takes about a minute: it checks that the committed results in
`results/full/` are complete and current, rebuilds every table and figure of the paper from them
and confirms the tables match the paper's, shows the main results, and runs a small demo. Set
`FULL_RERUN = True` in the first cell to rerun the whole study from scratch first (about 80
minutes on a laptop); it downloads RouterBench on the way.

### From the command line

| Step | Command | Time |
|---|---|---|
| Download RouterBench (1 file) | `uv run hf download withmartian/routerbench --repo-type dataset --include routerbench_0shot.pkl --local-dir data/raw` | 1 min |
| Main study: tests, RQ1–RQ3, onboarding and its ablation, coverage check | `uv run python experiments/run_final.py --source full --jobs 4 --ablations` | ~70 min |
| Published baseline: ParetoBandit | `uv run python experiments/run_cited.py pareto --jobs 4` | ~3 min |
| Published baseline: RouteLLM (downloads a 1 GB model) | `uv run python experiments/run_cited.py routellm --jobs 4` | ~5 min |
| Paper tables and figures | `uv run python report/paper/scripts/build_assets.py --results results/full --out report/paper` | 10 s |
| Paper PDF | `cd report/paper && latexmk -pdf main.tex` | 30 s |

Every experiment caches finished work, so an interrupted command resumes when rerun;
`run_final.py --list` shows its steps and `--force` recomputes everything. Without the download,
`--source fixture` runs the whole study on the 5,000-query sample that ships with the repo
(about 20 minutes). The live demo is rebuilt with `uv run python demo/build_demo.py --reuse-page`
(see [`demo/`](demo/README.md)).

## Repository layout

```
src/router_bandit/   the package: data, simulator and shifts, routers, baselines, evaluation, onboarding
experiments/         run_final.py (the whole study), run_cited.py (published baselines), checks
configs/             experiment settings
tests/               unit, verification and pipeline tests (run in CI on every push)
results/full/        every result of the paper, as CSVs and figures; results/fixture/ for the sample
report/paper/        the paper: LaTeX source, generated tables and figures, PDF
notebooks/           reproduce.ipynb, and data exploration
demo/, docs/         source of the live demo and the built page (GitHub Pages)
data/fixtures/       the 5,000-query sample (the full release goes in data/raw/, not tracked)
```

## Data and acknowledgments

The data is [RouterBench](https://huggingface.co/datasets/withmartian/routerbench) (Hu et al.,
2024). The baselines are [ParetoBandit](https://pypi.org/project/paretobandit/)
(Taberner-Miller, 2026) and [RouteLLM](https://github.com/lm-sys/RouteLLM)'s pretrained router
(Ong et al., 2025). The paper lists all references.
