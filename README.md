# Adaptive Model Selection for LLMs Using Contextual Bandits

MSML635 Group 13 - University of Maryland, College Park
Amey Hengle, Sawyer Byrd, Sujeet Madihalli

Routing as a contextual bandit: the router observes only the reward of the
model it chose, while models, prices, and query traffic keep changing.
This repo provides a RouterBench-based stream simulator with scripted
distribution shifts, bandit and supervised routers, and an off-policy
evaluation study validated against simulator ground truth.

## Running the whole study

    uv run python experiments/run_final.py --source fixture         # 5k sample, ~20 min
    uv run python experiments/run_final.py --source full --jobs 2   # full release

One command runs tests, RQ1-RQ3, the onboarding study, tables, figures, and a
coverage check that fails if any declared experiment is missing or stale. It
resumes if interrupted.

## Setup

Setup, the fixture run, and the full run are in
[Explainers/run.md](Explainers/run.md). That file is the one to follow:
`uv sync`, `uv run pytest`, then the study scripts.

## Optional dependency groups

The core install is deliberately light: no PyTorch, no CUDA. Heavy
dependencies are only needed for one-time offline jobs.

    uv sync --extra embed    # compute query embeddings once, then cached
    uv sync --extra data     # download RouterBench from HuggingFace

Run the embedding job once, commit the cached vectors, and no other
collaborator ever installs PyTorch.

## Layout

    src/router_bandit/
      data/         RouterBench loader, TF-IDF features, stream, synthetic bandit
      envs/         bandit feedback, arm registry, costs, shift scheduler
      policies/     epsilon-greedy, LinUCB, LinTS, discounted LinUCB, PILOT-style
      baselines/    oracle, Zero Router, supervised ridge, cascade
      evaluation/   regret, frontier, recovery, OPE (IPS / SNIPS / DR)
      onboarding/   priors, probes and strategies for a model that joins mid-stream
      logs/         decision logger with propensities
    configs/        frozen YAML per research question, onboarding grid, model cards
    experiments/    run_all.py, run_onboarding.py, feature ablation, tables, figures
    notebooks/      data_exploration.ipynb, the dataset figures and pool tables
    tests/          verification tests from the proposal
    Explainers/     how to run the study, and how each piece behaves
    report/         interim report and the LaTeX tables it inputs
    data/fixtures/  5,000-row subsample; the full pickle is downloaded, not committed
    results/full/   full-study CSVs and figures
    results/fixture/  fixture-run CSVs, including the feature-ablation table

## Onboarding study

How should a router bring a newly released model on board? Today's LinUCB
almost never tries a model that joins mid-stream. `run_onboarding.py`
compares priors (optimistic, pool average, model cards), probe queries, and
forced pulls from one YAML grid. See
[Explainers/onboarding.md](Explainers/onboarding.md).

    uv run python experiments/run_onboarding.py --jobs 2
    uv run python experiments/onboarding_report.py

## Data

RouterBench (~1.47 GB) is not committed. Tests run against a small
committed fixture, so a fresh clone needs no download.

## Estimators

IPS, SNIPS, and doubly robust are implemented in
`src/router_bandit/evaluation/ope.py`.
`test_ope_matches_known_value_on_uniform_logs` checks them against a known
policy value on uniform logs.
