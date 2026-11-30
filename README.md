<h1 align="center">Adaptive Model Selection for LLMs<br>Using Contextual Bandits</h1>

<p align="center">
  Which LLM should answer each request? We treat the choice as a contextual bandit and test how well
  routers learn from the one answer they get to see, and how they cope when the models change.
</p>

<p align="center">
  <a href="https://ameyhengle.github.io/MSML635-Project/"><b>Live demo</b></a> &nbsp;·&nbsp;
  <a href="#key-findings">Key findings</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#reproduce">Reproduce</a>
</p>

<p align="center">
  MSML635 final project · Group 13 · Fall 2026<br>
  Amey Hengle · Sawyer Byrd · Sujeet Madihalli
</p>

<p align="center">
  <img src="assets/architecture.png" width="100%" alt="Architecture. RouterBench is split into calibration, stream and held-out rows. The simulator replays the stream one query at a time; each query becomes a TF-IDF feature vector, the router picks one of 11 models and sees only that model's reward, quality minus lambda times cost. The evaluator uses all 11 hidden rewards to compute regret against the oracle and the error of off-policy estimates. Shifts S1 to S4 are injected mid-stream.">
</p>

## Overview

Every request has to go to one model. Small models are cheap but miss hard requests; large models
are accurate but cost more. A router has to learn which model suits which request, yet in
deployment it only sees the outcome of the model it picked (bandit feedback), and the models keep
changing while it runs.

We replay [RouterBench](https://arxiv.org/abs/2403.12031), 36,497 prompts each answered, scored and
priced by 11 LLMs, as a stream of queries. The router sees one reward per query, but the simulator
keeps all eleven, so regret and the error of off-policy estimates can be measured exactly. This is
not a new algorithm: it is a controlled test of existing ones under bandit feedback and change.

For each query the router picks one model and observes only that model's reward: answer quality
minus its cost. Costs are scaled by the largest per-query cost, and λ sets how much they matter.

```math
r_t = q_t(a_t) - \lambda\,\frac{c_t(a_t)}{c_{\max}}, \qquad \lambda = 10
```

Regret adds up the reward lost against the best model for each query, in hindsight:

```math
\mathrm{Regret}_T = \sum_{t=1}^{T} \Big[\max_{a}\, r_t(a) - r_t(a_t)\Big]
```

## Key findings

| | Finding | Evidence |
|---|---|---|
| **RQ1**<br>no shift | One outcome per query is almost enough | LinUCB reaches **98%** of the reward of a supervised router trained on all 11 outcomes (LinTS: 97%). |
| **RQ2**<br>shifts | Adapt when models change, not when users do | When a model silently degrades (S4), discounted LinUCB adds **128** extra regret against **339** for the frozen supervised router: 62% less. When the query mix shifts (S3), the frozen router stays best. |
| **RQ3**<br>off-policy evaluation | Logs can't rank routers unless they explore | On realistic logs (ε = 0.1), the estimation error for the bandits (0.07–0.09) is about 4× the true gap between them (≈ 0.02). |
| **Onboarding**<br>beyond the proposal | New models need a fair start | LinUCB gives a newly added model almost no traffic. Starting it as the average model saves the most regret (**+119**) and is better for 9 of 11 newcomers. |

In short, a router can learn from only what it picks, as long as it keeps exploring, forgets what
is out of date, and gives new models a fair start.

The numbers come from a 5,000-prompt sample of RouterBench (5 seeds, λ = 10), the setting of our
presentation. [Reproduce](#reproduce) shows how to run the sample or the full release.

## Live demo

<a href="https://ameyhengle.github.io/MSML635-Project/"><img src="assets/demo.png" width="100%" alt="The live router demo, scene II: Yi 34B silently degrades at query 600. The frozen router still sends it 35% of its traffic, while discounted LinUCB has moved off it."></a>

**[ameyhengle.github.io/MSML635-Project](https://ameyhengle.github.io/MSML635-Project/)** replays
1,200 real RouterBench queries in the browser. Three routers pick models as you watch, and the page
tracks their regret and where they send traffic.

| Scene | What happens |
|---|---|
| I · Learning | No shift. The frozen router was trained on every label; the bandits start from nothing and learn from their own picks. |
| II · A model breaks (S4) | Halfway through, Yi 34B, the frozen router's favourite, silently starts failing. The frozen router keeps sending it traffic; discounted LinUCB moves off it. |
| III · A model joins (S1) | Yi 34B joins mid-stream. LinUCB with a zero prior never tries it; the average-model prior does. |

Keys: `Space` play · `1` `2` `3` scenes · `T` jump to the shift · `R` show the rewards the routers
never see. Every number is computed in the page from real rows. The demo uses the study's routers
and reward, with a sharper shift so it shows within 1,200 queries; see [`demo/`](demo/README.md).

## How we test routers

**Data.** The RouterBench 0-shot release: 36,497 prompts × 11 models, each answer scored for quality
and priced. Splits are stratified by task family:

| Split | Share | Used for |
|---|---|---|
| Calibration | 15% | Fit the query features and train the supervised router (all 11 outcomes per row) |
| Stream | 70% | Replayed to the bandits, which learn online from one outcome per row |
| Held-out | 15% | Final scores for every router, with 95% CIs over 5 seeds |

**Features.** TF-IDF reduced to 32 dimensions by SVD, fit on calibration rows only and chosen by a
feature ablation.

**Routers.**

| Router | How it learns |
|---|---|
| Supervised router (best baseline) | Ridge regression on all 11 outcomes of every calibration query, then frozen |
| LinUCB | Exploration bonus |
| LinTS | Posterior (Thompson) sampling |
| Discounted LinUCB | LinUCB that forgets old data |
| PILOT-style | Exploration bonus plus a cost cap |
| ε-greedy | Random exploration |
| Zero Router · cascade · oracle | Reference points: ignores the query · a judge checks each answer · best model in hindsight |

**Shifts (RQ2).** Each run injects one shift halfway through the stream:

| Shift | What changes |
|---|---|
| S1 | A new model joins the pool |
| S2 | A model's price changes |
| S3 | The query mix shifts |
| S4 | A model silently degrades. RouterBench quality is fixed per query and model, so this one is synthetic: some of its correct answers become failures |

**Evaluation.** Regret against the oracle (RQ1, RQ2), held-out reward with 95% CIs (RQ1), and IPS,
SNIPS and doubly robust (DR) estimates checked against the true policy value, which the simulator
knows (RQ3).

## Results

### RQ1: no shift

| Router | Feedback it learns from | Reward (% of supervised) ↑ |
|---|---|---:|
| Supervised router | All 11 outcomes, offline | 100 |
| **LinUCB** | 1 outcome per query, online | **98** |
| LinTS | 1 outcome per query, online | 97 |
| Discounted LinUCB | 1 outcome, online, forgets | 95 |
| PILOT-style | 1 outcome, online, cost cap | 95 |
| Cascade, perfect judge* | A judge checks each answer | 104 |
| Zero Router | None: ignores the query | 88 |
| Oracle (upper bound) | All 11 outcomes, in hindsight | 138 |

λ = 10, held-out split, mean over 5 seeds. Held-out 95% CIs are about ±0.03, so the supervised
router, LinUCB and LinTS overlap. The 38% gap to the oracle comes from how little the features say
about each query, not from the learning algorithm.<br>
\* About 3.5× the supervised router's cost; it falls below LinUCB at a 10% judge error.

### RQ2: one shift at mid-stream

<img src="assets/rq2_shifts.png" width="100%" alt="Extra regret after the shift for the frozen supervised router and discounted LinUCB. S1 new model: 0 and -15. S2 price change: 95 and 78. S3 query mix: -2 and 68, the frozen router is best. S4 model degrades: 339 and 128, 62% less extra regret.">

<details>
<summary>All routers: extra regret after the shift (mean ± SD over 5 seeds; lower is better)</summary>

| Router | Adapts by | S1 new model | S2 price change | S3 query mix | S4 model degrades |
|---|---|---:|---:|---:|---:|
| Supervised (frozen) | Never updates | 0 ± 0 | 95 ± 5 | **−2 ± 12** | 339 ± 8 |
| LinUCB | Exploration bonus | 34 ± 34 | 147 ± 31 | 83 ± 41 | 354 ± 119 |
| LinTS | Posterior sampling | 33 ± 46 | 122 ± 18 | 26 ± 40 | 282 ± 37 |
| Discounted LinUCB | Forgetting old data | **−15 ± 56** | **78 ± 82** | 68 ± 43 | **128 ± 148** |
| PILOT-style | Bonus + cost cap | −5 ± 58 | 86 ± 22 | 16 ± 35 | 173 ± 54 |
| ε-greedy | Random exploration | 5 ± 37 | 85 ± 32 | 2 ± 28 | 160 ± 102 |

Extra regret is a router's regret after the shift minus its regret on the same stream without it.
Bold: lowest in each column.
</details>

Forgetting pays off when a model degrades. Plain LinUCB does worst under S4: as its confidence
grows it stops exploring, so it never notices the degraded model. When the query mix shifts, the
frozen router is still the most robust. The S1 and S2 differences sit within seed noise.

### RQ3: off-policy evaluation

Can logs from one router predict how another would do? Error (RMSE) of each estimator against the
true policy value, over 5 seeds:

| Logging policy | IPS | SNIPS | DR |
|---|---:|---:|---:|
| Uniform random | 0.017–0.031 | 0.017–0.031 | 0.017–0.031 |
| ε-greedy, ε = 0.3 | ≈ 0.02 | ≈ 0.02 | ≈ 0.02 |
| ε-greedy, ε = 0.1 | 0.110 | **0.075** | 0.078 |

On ε = 0.1 logs, the error for the bandit routers (0.07–0.09) is about 4× the true reward gap
between them (≈ 0.02), so the logs can't rank them. DR never beats SNIPS because its linear reward
model is misspecified.

### Onboarding new models

When a model joins mid-stream, LinUCB starts it at zero predicted reward. The models it already
knows earn about 0.5 and the exploration bonus is only about 0.36, so it rarely tries the
newcomer: Yi 34B gets 35% of the traffic when it is there from the start, but 0.1% when it arrives
mid-stream. We compared ways to bring a new model on board:

<img src="assets/onboarding.png" width="100%" alt="Regret saved against today's LinUCB, summed over the 11 new models: average-model prior +119, price-aware probe budget +107, ignore the new model -8, fixed probes -384, forced traffic -542. The average-model prior recovers 83% of a new model's value against 19% for today's LinUCB, and is better for 9 of 11 new models.">

Starting the newcomer at the average of the models the router already knows, minus its known
price, recovers 83% of its value against 19% today. Fixed probes and forced traffic cost more
than they save.

## Reproduce

### Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/AmeyHengle/MSML635-Project.git
cd MSML635-Project
uv sync --extra dev    # the package plus test and lint tools
uv run pytest -q
```

**Data.** The 5,000-prompt sample ships with the repo (`data/fixtures/rb0_sample5k.parquet`), so
everything runs without a download. For the full release, download `routerbench_0shot.pkl` from the
[RouterBench dataset](https://huggingface.co/datasets/withmartian/routerbench) and put it in
`data/raw/`.

### Run the study

```bash
uv run python experiments/run_final.py --source fixture          # 5,000-prompt sample, about 20 min
uv run python experiments/run_final.py --source full --jobs 2    # full release, about 1–1.5 h
```

One command runs the tests, RQ1–RQ3, the onboarding study, the tables and figures, and a coverage
check that fails if any declared experiment is missing or stale. If it stops, run the same command
again: finished work is reused. Results and the log (`final_run.log`) go to `results/<source>/`;
only the full run writes the report's tables in `report/tables/`.

| Option | Effect |
|---|---|
| `--list` | Show the steps without running them |
| `--only rq` | Run only the listed steps (here RQ1–RQ3) |
| `--skip tests` | Skip the listed steps |
| `--ablations` | Also run the onboarding ablation across LinUCB, LinTS, ε-greedy and discounted LinUCB |
| `--force` | Recompute everything instead of resuming |

### Rebuild the demo

```bash
uv run python demo/build_demo.py    # needs data/raw/routerbench_0shot.pkl; writes docs/index.html
```

GitHub Pages serves `docs/`. See [`demo/README.md`](demo/README.md) for the settings and checks.

## Repository layout

```
src/router_bandit/   the package: data, envs (simulator and shifts S1–S4), policies, baselines,
                     evaluation, logs, onboarding
experiments/         run_final.py (the whole study), RQ1–RQ3, onboarding, tables, figures, checks
configs/             experiment settings, such as the onboarding study and model cards
tests/               unit and pipeline tests
data/fixtures/       the 5,000-prompt sample (the full pickle goes in data/raw/, not tracked)
results/             tables, figures and logs, per data source
report/              the LaTeX report and its tables
notebooks/           data exploration
Explainers/          design notes
demo/                source of the live demo; docs/ holds the built page
assets/              images for this README
```

## Limitations and future work

| Limitation | Why it matters | Next step |
|---|---|---|
| Replayed, not live | Fixed answers from 2024-era models; S4's drift is injected by us | An online pilot with current models, real prices and latency |
| Shallow query features | TF-IDF (d = 32) leaves 38% headroom to the oracle | Learned difficulty features; neural or kernel bandits |
| One fixed cost weight | λ = 10 for every user, though a wrong answer can cost more than a few cents | Budget- and user-aware objectives, such as knapsack bandits |
| Coarse adaptation | One forgetting rate; the S1 and S2 effects sit within seed noise | Change detection, tuned forgetting, more seeds on the full data |

## Acknowledgments

Built for MSML635 (Fall 2026). The data is [RouterBench](https://github.com/withmartian/routerbench)
by Hu et al. (2024). The project builds on Wei et al. (2025), on learning to route from bandit
feedback, and Taberner-Miller (2026), on ParetoBandit for non-stationary serving.

```bibtex
@article{hu2024routerbench,
  title   = {ROUTERBENCH: A Benchmark for Multi-LLM Routing System},
  author  = {Qitian Jason Hu and Jacob Bieker and Xiuyu Li and Nan Jiang and Benjamin Keigwin and
             Gaurav Ranganath and Kurt Keutzer and Shriyash Kaustubh Upadhyay},
  year    = {2024},
  journal = {arXiv preprint arXiv:2403.12031}
}
```
