# Onboarding: bringing a new model on board

Scenario S1 adds a model halfway through the stream. This study asks what a router should do at that moment.

## Why it matters

A linear bandit starts a model it has never seen at zero: a zero mean and `ridge * I` precision. At lambda 10, the models it already knows earn about 0.5 reward, and LinUCB's bonus for a fresh arm is about `0.3 * |x| ≈ 0.36`. So a zero mean plus the bonus rarely beats the models it already knows, and the newcomer is almost never tried.

On the 5k fixture, a stationary LinUCB sends 35% of traffic to Yi-34B. Add Yi-34B at mid-stream instead, and LinUCB sends it 0.1% of traffic afterwards, while the oracle would send it 15%. The full RQ2 run shows the same thing for S1's newcomer: LinUCB sends it 0.1% of post-arrival traffic. LinTS is less affected, because sampling explores the newcomer on its own.

## How it is built

Every strategy comes down to the newcomer's starting belief: a Gaussian prior `N(mean, precision^-1)` on its ridge regression. Two optional extras sit on top: forced pulls, and hiding the model.

| Piece | File | Role |
|---|---|---|
| `set_arm_prior` | `policies/linear.py` | Sets one arm's prior on LinUCB, discounted LinUCB, LinTS and epsilon-greedy. Conditioning the default prior on observations reproduces having pulled them exactly (tested). |
| Model cards | `configs/model_cards.yaml`, `onboarding/cards.py` | Public facts per model: size, open or closed weights, code tuning, provider, release month. `attribute_matrix` standardises them over the models already in the pool. Benchmark scores are left out on purpose, because RouterBench is built from those benchmarks. |
| Priors | `onboarding/priors.py` | Pure functions: zero, optimistic, attribute (a ridge map from attributes to the pool's weights), and conditioning on probe observations. |
| Probes | `onboarding/probes.py` | Calibration queries the router can pay to run the newcomer on before it serves traffic. Draws are stratified by task family. Spend is reported in reward units, `lam * normalised cost`. |
| Strategy | `onboarding/strategy.py` | One frozen dataclass per strategy, plus the YAML grid expansion. |
| Wrapper | `onboarding/policy.py` | `Onboarding(inner, strategy, knowledge)` notices when a model first appears, applies the strategy, and otherwise passes calls straight through. |
| Metrics | `onboarding/metrics.py`, `onboarding/analysis.py` | Per-run windowed regret, adoption and newcomer value, and the summaries across strategies. |

Two design rules hold throughout:

* **Before the arrival, the wrapper is invisible.** Every strategy sees the same pre-arrival history for a given seed, so comparisons are paired (tested).
* **The wrapper never sees the truth.** It receives `Knowledge`: what a deployed router has without bandit feedback. That is the list prices, the model cards, `E[x x']` over calibration contexts, optional calibration fits, and the probe bank. Probes are a deliberate, costed purchase of full information for one arm on calibration queries, which are disjoint from the stream and the held-out split.

Price is treated as known. Priors are built for quality, and the newcomer's known cost is subtracted on the intercept.

## Strategies

| Field | Meaning |
|---|---|
| `prior: zero` | Today's behaviour. |
| `prior: optimistic` | Assumes quality `best_quality` (default 1) at the known price. |
| `prior: attributes` | Predicts the newcomer's quality weights from the pool through model-card attributes. `attributes: [const]` is the average model. `source: bandit` uses the policy's own estimates, weighted `n / (n + d)`. `source: calibration` uses ridge fits on the calibration split, the offline data the supervised router trains on. |
| `strength` | Pseudo-observations behind a non-zero prior mean: `precision = ridge * I + strength * E[x x']`. |
| `probes` | Calibration queries to run first. `all` is the informed reference. |
| `probe_budget` | Probe spend in reward units instead of a count, so cheap models get more queries. |
| `forced` | Live queries routed to the newcomer right after it arrives. |
| `ignore` | Never route to the newcomer. |

## Metrics

Each run records regret from the arrival round over windows (`w250`, `w1000`, `w4000`, `all`). It also records the newcomer's traffic share against the oracle's, rounds until the first pull, probe spend, the prior's error on the held-out split, and the newcomer's value: oracle reward with it minus without it. Binned curves (`share_b*`, `cumreg_b*`) feed the adoption figure.

The report uses two summaries:

* **Saved (net):** regret saved against `zero`, minus probe spend, summed over newcomers; plus the number of newcomers where it is positive. This is the headline, because it needs no upper reference to behave.
* **Captured:** `(regret(ignore) - regret(s)) / (regret(ignore) - regret(informed))`, pooled over newcomers and seeds. With a linear policy, `informed` does not always beat `ignore`: knowing a mediocre newcomer well can still lure LinUCB away from a better habit. So treat this one as secondary.

## Running it

```
uv run python experiments/run_onboarding.py --jobs 2
uv run python experiments/onboarding_report.py
```

Add `RB_SOURCE=fixture` (bash) or `$env:RB_SOURCE = "fixture"` (PowerShell) for the 5k sample. The default grid is 11 newcomers × 21 strategies × 5 seeds = 1,155 runs: about 2 minutes on the fixture with 2 workers, and an estimated 20-40 minutes on the full release. Each worker process reads the full RouterBench file once, so memory grows with `--jobs`. Start with 2 on a laptop.

Useful flags:

```
--newcomers yi-34b,gpt-4     # a subset of newcomers
--strategies zero,budget-1   # a subset of strategies (names after expansion)
--seeds 0,1                  # a subset of seeds
--config configs/x.yaml      # another study; results go to <config name>.csv
--dry-run                    # print the grid and stop
--force                      # recompute the selected runs
```

A filtered run writes `<config name>.subset.csv`, so it never replaces the table the report reads. Its runs still land in the cache, so the full run reuses them.

Each run is cached under `results/<source>/onboarding/cells/`, keyed by a hash of everything that affects it. Edit one strategy and only its runs are recomputed. Change the model cards and only attribute-prior runs are. Bump `VERSION` in `run_onboarding.py` when the metrics change.

To add an experiment, copy `configs/onboarding.yaml`, edit the lists, and pass `--config`. For example, to sweep prior strength:

```yaml
strategies:
  - {name: ignore, ignore: true}
  - {name: zero}
  - {name: informed, probes: all}
  - {name: "pooled-s{strength}", prior: attributes, attributes: [const], strength: [1, 5, 20]}
```

The report needs `ignore`, `zero` and `informed` in every study.

`configs/onboarding_policies.yaml` is a ready-made ablation. It runs eight strategies under every linear policy (LinUCB, LinTS, epsilon-greedy and discounted LinUCB), to test whether the cold start is a LinUCB problem. Its LinUCB runs come from the cache when the main study already ran them. Run it with `run_final.py --ablations` or directly with `--config`. The report adds `res_onboarding_policies_by_policy.tex`, with strategies in rows and policies in columns.

## Fixture results (5k sample, LinUCB, 5 seeds)

These are not final numbers. The fixture's post-arrival segment is only 1,743 rounds, so probe spend weighs more here than it will on the full release (12,746 rounds after arrival).

* Today's zero prior recovers about 19% of the value at stake.
* The simplest fix is the best: start the newcomer at the pool's average (`pooled-bandit`). It saves 119 regret units net and beats `zero` for 9 of 11 newcomers.
* Model cards add nothing over the average. Size and the code flag hurt, as in the leave-one-model-out check: llama-2-70b is weak for its size and Yi-34B is strong for its price.
* A fixed probe count backfires on expensive models: 25 gpt-4 probes cost about 22 reward units. A fixed budget fixes this (`budget-1`: +107, against +41 for `probe-25`).
* Forced pulls on live traffic lose money.

Figures: `results/<source>/figures/onboarding_*.png`. Table: `report/tables/res_onboarding[_fixture].tex`.
