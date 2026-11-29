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
      data/         stream protocol: RouterBench loader + synthetic generator
      envs/         bandit environment, shift scheduler, arm registry, costs
      policies/     epsilon-greedy, LinUCB, LinTS, discounted LinUCB
      baselines/    oracle, Zero Router, supervised, cascade
      evaluation/   regret, cost-quality frontier, OPE (IPS / SNIPS / DR)
      logs/         decision logger with propensities
    configs/        YAML experiment configs, one per research question
    tests/          verification tests
    Explainers/     how to run the study, and short notes on the pipeline
    data/           gitignored; small fixture committed under data/fixtures
    results/full/       committed full-study run
    results/fixture/    committed fixture run
    results/figures/    older subsample figure set

## Data

RouterBench (~1.47 GB) is not committed. Tests run against a small
committed fixture, so a fresh clone needs no download.

## Estimators

IPS, SNIPS, and doubly robust are implemented in
`src/router_bandit/evaluation/ope.py`.
`test_ope_matches_known_value_on_uniform_logs` checks them against a known
policy value on uniform logs.
