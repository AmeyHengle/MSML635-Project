"""Onboarding: how a router should bring a newly released model on board.

Scenario S1 adds a model mid-stream. A linear bandit that starts the newcomer
at zero predicts it earns nothing, while the models it already knows earn
about 0.5, so it rarely tries the newcomer at all. This package compares ways
to fix that, all expressed as a prior on the newcomer's ridge regression plus
optional forced pulls:

* :mod:`.cards`     model cards and the attribute matrix built from them
* :mod:`.priors`    zero, optimistic, attribute and probe-conditioned priors
* :mod:`.probes`    calibration queries the router can pay to test a newcomer on
* :mod:`.strategy`  strategy definitions and the YAML grid that expands into them
* :mod:`.policy`    the :class:`Onboarding` wrapper that applies a strategy
* :mod:`.metrics`   post-arrival regret, adoption and newcomer value
* :mod:`.analysis`  share of the newcomer's value each strategy captures

``experiments/run_onboarding.py`` runs the study from ``configs/onboarding.yaml``.
"""

from .analysis import PAIR_KEYS, add_captured, add_saved, per_newcomer, summary_table
from .cards import ATTRIBUTES, ModelCard, attribute_matrix, load_cards
from .metrics import newcomer_value, onboarding_summary, window_labels
from .policy import Arrival, Knowledge, Onboarding
from .priors import (
    GaussianPrior,
    attribute_mean,
    optimistic_mean,
    pseudo_count_precision,
    ridge_prior,
    to_quality_space,
    to_reward_space,
    with_observations,
)
from .probes import ProbeBank, ProbeBatch
from .strategy import PRIORS, SOURCES, Strategy, expand_grid

__all__ = [
    "ATTRIBUTES",
    "PAIR_KEYS",
    "PRIORS",
    "SOURCES",
    "Arrival",
    "GaussianPrior",
    "Knowledge",
    "ModelCard",
    "Onboarding",
    "ProbeBank",
    "ProbeBatch",
    "Strategy",
    "add_captured",
    "add_saved",
    "attribute_matrix",
    "attribute_mean",
    "expand_grid",
    "load_cards",
    "newcomer_value",
    "onboarding_summary",
    "optimistic_mean",
    "per_newcomer",
    "pseudo_count_precision",
    "ridge_prior",
    "summary_table",
    "to_quality_space",
    "to_reward_space",
    "window_labels",
    "with_observations",
]
