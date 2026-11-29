# Adaptive Model Selection for LLMs Using Contextual Bandits

MSML635 Group 13 - University of Maryland, College Park
Amey Hengle, Sawyer Byrd, Sujeet Madihalli

Routing as a contextual bandit: the router observes only the reward of the
model it chose, while models, prices, and query traffic keep changing.
This repo provides a RouterBench-based stream simulator with scripted
distribution shifts, bandit and supervised routers, and an off-policy
evaluation study validated against simulator ground truth.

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
      logs/         decision logger with propensities
    configs/        frozen YAML, one file per research question
    experiments/    run_all.py, feature ablation, tables, figures
    notebooks/      data_exploration.ipynb, the dataset figures and pool tables
    tests/          verification tests from the proposal
    Explainers/     how to run the study, and how each piece behaves
    report/         interim report and the LaTeX tables it inputs
    data/fixtures/  5,000-row subsample; the full pickle is downloaded, not committed
    results/full/   full-study CSVs and figures
    results/fixture/  fixture-run CSVs, including the feature-ablation table

## Data

RouterBench (~1.47 GB) is not committed. Tests run against a small
committed fixture, so a fresh clone needs no download.

## Estimators

IPS, SNIPS, and doubly robust are implemented in
`src/router_bandit/evaluation/ope.py`.
`test_ope_matches_known_value_on_uniform_logs` checks them against a known
policy value on uniform logs.
