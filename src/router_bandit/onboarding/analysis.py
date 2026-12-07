"""Cross-strategy summaries of onboarding results.

Raw rows (one per newcomer, policy, strategy and seed) carry absolute regret.
Absolute regret is hard to compare across newcomers: adding gpt-4 is worth far
less than adding a cheap model the oracle uses on a third of queries. So each
row is placed between two references run on the same newcomer, policy and
seed:

* ``ignore``: the newcomer never serves, so all its value is lost;
* ``informed``: the newcomer starts from a fit on the whole calibration split.

``gap = regret(ignore) - regret(informed)`` is the value at stake, and

``captured = (regret(ignore) - regret(s)) / gap``

is the share of it strategy ``s`` recovers: 0 is as bad as ignoring the
model, 1 is as good as knowing it well. It can leave ``[0, 1]``: a strategy
can do worse than ignoring a bad model, and online learning can beat the
informed start. ``captured_net`` also charges the probe spend, which is paid
up front and so counts in every window.

Means of per-row ratios are unstable when a gap is small, so summaries also
report the pooled ratio, sum of numerators over sum of gaps, which weights
each newcomer by how much it was worth.

The ratio needs ``informed`` to beat ``ignore``, and with a linear policy it
often does not: knowing a mediocre newcomer well can still lure the policy
away from a better habit. :func:`add_saved` gives the plainer comparison:
regret saved against today's behaviour (``zero``), net of probe spend, in
reward units. Summing it over newcomers, and counting the newcomers where it
is positive, needs no reference to behave.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = ["PAIR_KEYS", "add_captured", "add_saved", "per_newcomer", "summary_table"]


def _reference(df: pd.DataFrame, strategy: str, column: str) -> np.ndarray:
    """``column`` of ``strategy``'s row with the same pair keys, aligned to ``df``."""
    keys = list(PAIR_KEYS)
    ref = df.loc[df["strategy"] == strategy, [*keys, column]].rename(columns={column: "_ref"})
    if ref.duplicated(keys).any():
        raise ValueError(f"more than one {strategy!r} row per {keys}")
    return df[keys].merge(ref, on=keys, how="left")["_ref"].to_numpy()


def add_saved(df: pd.DataFrame, windows: Sequence[str], *, baseline: str = "zero") -> pd.DataFrame:
    """Add ``saved_*`` and ``saved_net_*``: regret saved against ``baseline``.

    Positive is better than the baseline. The net version subtracts this
    strategy's probe spend and adds back the baseline's.
    """
    if baseline not in set(df["strategy"]):
        raise ValueError(f"baseline strategy {baseline!r} is not in the results")
    out = df.copy()
    base_cost = _reference(df, baseline, "probe_cost")
    for w in windows:
        saved = _reference(df, baseline, f"regret_{w}") - out[f"regret_{w}"].to_numpy()
        out[f"saved_{w}"] = saved
        out[f"saved_net_{w}"] = saved - out["probe_cost"].to_numpy() + base_cost
    return out

#: Rows with the same values here share a pre-arrival history.
PAIR_KEYS = ("newcomer", "policy", "seed")


def add_captured(
    df: pd.DataFrame,
    windows: Sequence[str],
    *,
    low: str = "ignore",
    high: str = "informed",
) -> pd.DataFrame:
    """Add ``gap_*``, ``captured_*`` and ``captured_net_*`` columns per window."""
    missing = {low, high} - set(df["strategy"])
    if missing:
        raise ValueError(f"reference strategies {sorted(missing)} are not in the results")
    out = df.copy()
    keys = list(PAIR_KEYS)
    for w in windows:
        col = f"regret_{w}"
        ref = (
            df[df["strategy"].isin([low, high])]
            .pivot_table(index=keys, columns="strategy", values=col, aggfunc="first")
            .rename(columns={low: "_low", high: "_high"})
            .reset_index()
        )
        merged = out[keys].merge(ref, on=keys, how="left")
        low_r, high_r = merged["_low"].to_numpy(), merged["_high"].to_numpy()
        gain = low_r - out[col].to_numpy()
        gap = low_r - high_r
        out[f"gain_{w}"] = gain
        out[f"gain_net_{w}"] = gain - out["probe_cost"].to_numpy()
        out[f"gap_{w}"] = gap
        with np.errstate(divide="ignore", invalid="ignore"):
            out[f"captured_{w}"] = np.where(gap > 0, gain / gap, np.nan)
            out[f"captured_net_{w}"] = np.where(
                gap > 0, out[f"gain_net_{w}"].to_numpy() / gap, np.nan
            )
    return out


def _pooled(frame: pd.DataFrame, num: str, gap: str) -> float:
    ok = frame[gap] > 0
    denom = float(frame.loc[ok, gap].sum())
    return float(frame.loc[ok, num].sum()) / denom if denom > 0 else np.nan


def summary_table(df: pd.DataFrame, window: str, *, order: Sequence[str] | None = None) -> pd.DataFrame:
    """One row per (policy, strategy) at ``window``.

    Needs :func:`add_captured`; the ``saved`` columns appear when
    :func:`add_saved` has run too. ``saved_net_total`` sums, over newcomers,
    the seed-mean regret saved; ``wins`` counts newcomers where it is positive.
    """
    rows = []
    has_saved = f"saved_net_{window}" in df.columns
    for (policy, strategy), g in df.groupby(["policy", "strategy"], sort=False):
        extra = {}
        if has_saved:
            by_newcomer = g.groupby("newcomer")[f"saved_net_{window}"].mean()
            extra = {
                "saved_net_total": float(by_newcomer.sum()),
                "wins": int((by_newcomer > 0).sum()),
                "losses": int((by_newcomer < 0).sum()),
                "newcomers": int(by_newcomer.size),
            }
        rows.append({
            "policy": policy,
            "strategy": strategy,
            **extra,
            "captured_pooled": _pooled(g, f"gain_{window}", f"gap_{window}"),
            "captured_net_pooled": _pooled(g, f"gain_net_{window}", f"gap_{window}"),
            "captured_median": float(g[f"captured_{window}"].median()),
            "regret": float(g[f"regret_{window}"].mean()),
            "regret_sd": float(g[f"regret_{window}"].std(ddof=1)) if len(g) > 1 else np.nan,
            "share": float(g[f"share_{window}"].mean()),
            "oracle_share": float(g[f"oracle_share_{window}"].mean()),
            "first_pull_median": float(g["first_pull"].median()),
            "never_pulled": float(g["first_pull"].isna().mean()),
            "probe_cost": float(g["probe_cost"].mean()),
            "prior_rmse": float(g["prior_rmse"].mean()),
            "prior_bias": float(g["prior_bias"].mean()),
            "n": len(g),
        })
    table = pd.DataFrame(rows)
    if order is not None:
        rank = {name: i for i, name in enumerate(order)}
        table = table.sort_values(
            ["policy", "strategy"], key=lambda s: s.map(rank) if s.name == "strategy" else s
        )
    return table.reset_index(drop=True)


def per_newcomer(
    df: pd.DataFrame, window: str, *, metric: str = "saved_net"
) -> pd.DataFrame:
    """Newcomer (rows) by strategy (columns) for one policy's rows.

    ``metric`` is ``saved_net`` or ``saved`` (seed mean, needs
    :func:`add_saved`), or ``captured_net`` or ``captured`` (pooled over
    seeds, needs :func:`add_captured`).
    """
    if df["policy"].nunique() > 1:
        raise ValueError("per_newcomer mixes policies; filter to one first")
    groups = df.groupby(["newcomer_name", "strategy"], sort=False)
    if metric in {"saved", "saved_net"}:
        cells = {key: float(g[f"{metric}_{window}"].mean()) for key, g in groups}
    elif metric in {"captured", "captured_net"}:
        num = f"gain_net_{window}" if metric == "captured_net" else f"gain_{window}"
        cells = {key: _pooled(g, num, f"gap_{window}") for key, g in groups}
    else:
        raise ValueError(f"unknown metric {metric!r}")
    return pd.Series(cells).unstack()
