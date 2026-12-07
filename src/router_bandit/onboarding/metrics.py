"""Onboarding metrics: how well did the router absorb the newcomer?

All per-run quantities are measured from the arrival round ``t0`` over a set
of windows (the first ``w`` post-arrival rounds, plus the whole remainder,
labelled ``all``).

``regret``
    Cumulative regret against the oracle over the full pool, newcomer
    included. The headline.
``share`` / ``oracle_share``
    Fraction of rounds routed to the newcomer, by the policy and by the oracle.
``first_pull``
    Rounds after arrival until the newcomer is first chosen; NaN if never.
``value``
    How much the newcomer is worth: the oracle's reward with it minus the
    oracle's reward without it. A property of the newcomer and the stream,
    identical for every strategy.

The binned curves (``cumreg_b*``, ``share_b*``) split the post-arrival
segment into equal bins, for plotting adoption over time without storing
every round.

Cross-strategy summaries, such as the share of the newcomer's value a
strategy captures, are computed by the report script from these rows.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..evaluation.runner import RunResult

__all__ = ["newcomer_value", "onboarding_summary", "window_labels"]


def window_labels(windows: Sequence[int]) -> list[str]:
    return [f"w{int(w)}" for w in windows] + ["all"]


def _spans(t0: int, n_rounds: int, windows: Sequence[int]) -> list[tuple[str, int, int]]:
    spans = [(f"w{int(w)}", t0, min(t0 + int(w), n_rounds)) for w in windows]
    spans.append(("all", t0, n_rounds))
    return spans


def newcomer_value(
    rewards: np.ndarray, arm: int, t0: int, windows: Sequence[int]
) -> dict[str, float]:
    """Oracle reward with the newcomer minus without it, per window.

    ``rewards`` is the ``(n_rounds, n_arms)`` full reward matrix in stream
    order, with no arm masked.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    others = np.delete(rewards, arm, axis=1)
    gain = rewards.max(axis=1) - others.max(axis=1)
    return {
        f"value_{label}": float(gain[a:b].sum())
        for label, a, b in _spans(t0, rewards.shape[0], windows)
    }


def onboarding_summary(
    res: RunResult,
    arm: int,
    t0: int,
    windows: Sequence[int],
    *,
    bins: int = 20,
) -> dict[str, float]:
    """Per-run onboarding metrics for newcomer ``arm`` arriving at ``t0``."""
    n = res.actions.size
    if not 0 < t0 < n:
        raise ValueError(f"arrival round {t0} must lie strictly inside the {n}-round run")
    regret = res.instant_regret
    picked = res.actions == arm
    oracle_picked = res.oracle_actions == arm

    out: dict[str, float] = {"pre_regret": float(regret[:t0].sum())}
    for label, a, b in _spans(t0, n, windows):
        out[f"regret_{label}"] = float(regret[a:b].sum())
        out[f"share_{label}"] = float(picked[a:b].mean()) if b > a else np.nan
        out[f"oracle_share_{label}"] = float(oracle_picked[a:b].mean()) if b > a else np.nan
        out[f"rounds_{label}"] = float(b - a)

    post = np.flatnonzero(picked[t0:])
    out["first_pull"] = float(post[0]) if post.size else np.nan
    out["pulls_post"] = float(post.size)

    edges = np.linspace(t0, n, bins + 1).round().astype(int)
    cum = np.concatenate([[0.0], np.cumsum(regret[t0:])])
    for i in range(bins):
        a, b = edges[i], edges[i + 1]
        out[f"cumreg_b{i:02d}"] = float(cum[b - t0])
        out[f"share_b{i:02d}"] = float(picked[a:b].mean()) if b > a else np.nan
        out[f"oracle_share_b{i:02d}"] = float(oracle_picked[a:b].mean()) if b > a else np.nan
    return out
