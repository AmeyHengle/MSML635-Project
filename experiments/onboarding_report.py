"""Tables and figures for the onboarding study.

    uv run python experiments/onboarding_report.py
    uv run python experiments/onboarding_report.py --config configs/my_sweep.yaml
    uv run python experiments/onboarding_report.py --featured zero,pooled-bandit,budget-1
    RB_SOURCE=fixture uv run python experiments/onboarding_report.py

Reads ``results/<source>/onboarding/<config name>.csv`` written by
``run_onboarding.py`` and writes:

* ``<config name>_summary.csv``      one row per policy, strategy and window
* ``<config name>_by_newcomer.csv``  regret saved per newcomer and strategy
* ``res_<config name>.tex``          strategy table for the featured policy
* ``res_<config name>_by_policy.tex`` strategies by inner policy, when there are several
* figures ``<config name>_*.{pdf,png}`` in ``results/<source>/figures/``

LaTeX goes to ``report/tables/`` on the full release and to
``results/fixture/tables/`` on the 5k sample, so a test run never overwrites
the report. Figures and the per-newcomer table use one policy, the first in
the results unless ``--policy`` names another.

The headline metric is regret saved against ``zero`` (today's LinUCB), net of
probe spend, summed over newcomers. See ``router_bandit.onboarding.analysis``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import FIGDIR, REPO, RESULTS, SOURCE
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from run_onboarding import DEFAULT_CONFIG, OUT, load_config, policy_slug

from router_bandit.data import registry as R
from router_bandit.onboarding import (
    add_captured,
    add_saved,
    per_newcomer,
    summary_table,
)

# --------------------------------------------------------------------------- #
# Style: validated categorical slots (dataviz reference palette, light mode),
# recessive chrome, text in text inks. Colour follows the strategy *family*
# in every figure, so a reader who learns "aqua = probe budget" keeps it.
# --------------------------------------------------------------------------- #
INK, INK_2 = "#191919", "#666666"
GRID, BASELINE = "#e7e7e7", "#c2c2c2"
REFERENCE = "#9c9c9c"
FAMILY_COLORS = {
    "reference": REFERENCE,
    "prior": "#257de0",          # slot 1
    "probe count": "#f47230",    # slot 2
    "probe budget": "#00b894",   # slot 3
    "prior + probes": "#f2a600", # slot 4
    "forced pulls": "#ee7fac",   # slot 5
}
DIVERGING = LinearSegmentedColormap.from_list(
    "saved", ["#b3292a", "#ec4647", "#efefef", "#338ced", "#1757ac"]
)
REFERENCES = ("ignore", "zero", "informed")

mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "sans-serif", "font.size": 9,
    "axes.edgecolor": BASELINE, "axes.linewidth": 0.8, "axes.labelcolor": INK_2,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8,
})


def family(row: pd.Series) -> str:
    if row["strategy"] in REFERENCES:
        return "reference"
    if row["forced"] > 0:
        return "forced pulls"
    probing = row["probe_budget"] > 0 or str(row["probes"]) not in {"0", "0.0"}
    if row["prior"] != "zero" and probing:
        return "prior + probes"
    if row["probe_budget"] > 0:
        return "probe budget"
    if probing:
        return "probe count"
    return "prior"


def _save(fig, name: str) -> list[str]:
    FIGDIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = FIGDIR / f"{name}.{ext}"
        fig.savefig(path)
        paths.append(str(path.relative_to(REPO)))
    plt.close(fig)
    return paths


def _end_labels(ax, x: float, items: list[tuple[str, float, str]], min_gap: float = 0.055) -> None:
    """Direct labels at the right end of lines, nudged apart so none overlap.

    ``items`` are ``(text, y, color)``; ``min_gap`` is a fraction of the y-span.
    """
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = min_gap * (hi - lo)
    items = sorted(items, key=lambda it: it[1])
    placed: list[float] = []
    for _, y, _ in items:
        placed.append(y if not placed else max(y, placed[-1] + gap))
    for (text, _, _), y in zip(items, placed, strict=True):
        ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points",
                    fontsize=7.5, color=INK_2, va="center", annotation_clip=False)


def _note(ax, text: str) -> None:
    ax.text(0.0, 1.02, text, transform=ax.transAxes, color=INK_2, fontsize=8, va="bottom")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def fig_saved(table: pd.DataFrame, families: dict[str, str], n_newcomers: int, window: str):
    """Ranked bars: regret saved against zero, net of probe spend."""
    shown = table[table["strategy"] != "informed"].sort_values("saved_net_total")
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(shown) + 1.4))
    y = np.arange(len(shown))
    colors = [FAMILY_COLORS[families[s]] for s in shown["strategy"]]
    ax.barh(y, shown["saved_net_total"], height=0.62, color=colors, edgecolor="white",
            linewidth=1.0)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_yticks(y, shown["strategy"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    span = float(np.ptp(shown["saved_net_total"])) or 1.0
    for yi, (_, row) in zip(y, shown.iterrows(), strict=True):
        v = row["saved_net_total"]
        label = f"{v:+.0f}  ({row['wins']}/{row['newcomers']})"
        ax.text(v + (0.01 if v >= 0 else -0.01) * span, yi, label, va="center",
                ha="left" if v >= 0 else "right", fontsize=7.5, color=INK_2)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo - 0.12 * span, hi + 0.12 * span)
    ax.set_xlabel("regret saved vs. zero prior, net of probe spend (reward units)")
    ax.set_title("Bringing a new model on board: which strategy pays?", loc="left", pad=34)
    informed = table.loc[table["strategy"] == "informed", "saved_net_total"]
    extra = f" 'informed' (probes every calibration query) not shown: {informed.iloc[0]:+,.0f}." \
        if len(informed) else ""
    _note(ax, f"Summed over {n_newcomers} newcomers, mean of seeds; window '{window}'.\n"
              f"In brackets: newcomers where it beats zero.{extra}")
    used = [f for f in FAMILY_COLORS if f in {families[s] for s in shown["strategy"]}]
    ax.legend(handles=[Patch(color=FAMILY_COLORS[f], label=f) for f in used],
              loc="lower right", ncol=1)
    return fig


def fig_heatmap(by_newcomer: pd.DataFrame, oracle_share: pd.Series, window: str):
    """Newcomer by strategy: where each strategy gains and loses."""
    data = by_newcomer.to_numpy(dtype=float)
    vmax = float(np.nanpercentile(np.abs(data), 90)) or 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    fig, ax = plt.subplots(figsize=(0.62 * data.shape[1] + 2.6, 0.42 * data.shape[0] + 2.0))
    im = ax.imshow(data, cmap=DIVERGING, norm=norm, aspect="auto")
    ax.set_xticks(range(data.shape[1]), by_newcomer.columns, rotation=40, ha="right")
    rows = [f"{name}  ·  oracle {oracle_share.get(name, np.nan):.0%}" for name in by_newcomer.index]
    ax.set_yticks(range(data.shape[0]), rows)
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                continue
            strong = abs(v) > 0.6 * vmax
            ax.text(j, i, f"{v:+.0f}" if abs(v) >= 1 else f"{v:+.1f}", ha="center",
                    va="center", fontsize=7, color="white" if strong else INK)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, extend="both")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=INK_2, length=0)
    cbar.set_label("regret saved vs. zero, net (blue = better)", color=INK_2)
    ax.set_title("Regret saved by newcomer", loc="left", pad=24)
    _note(ax, f"Mean of seeds, window '{window}'. Rows run cheapest to priciest; "
              "'oracle' is the newcomer's share of the oracle's choices.")
    return fig


def fig_probe_tradeoff(table: pd.DataFrame, families: dict[str, str], window: str):
    """Regret saved against what the probes cost: fixed count vs fixed budget."""
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.margins(x=0.06, y=0.1)  # room for labels at the extremes
    plotted = []
    for fam, marker in (("probe count", "o"), ("probe budget", "s")):
        rows = table[table["strategy"].map(families) == fam].sort_values("probe_cost")
        if rows.empty:
            continue
        color = FAMILY_COLORS[fam]
        ax.plot(rows["probe_cost"], rows["saved_net_total"], color=color, linewidth=2,
                marker=marker, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
        # Counts labelled below-left, budgets above-right, so the two series'
        # labels never meet where the lines cross.
        offset, ha = ((-6, -12), "right") if fam == "probe count" else ((6, 5), "left")
        for _, r in rows.iterrows():
            ax.annotate(r["strategy"], (r["probe_cost"], r["saved_net_total"]),
                        textcoords="offset points", xytext=offset, ha=ha, fontsize=7,
                        color=INK_2)
        plotted.append(Line2D([], [], color=color, marker=marker, linewidth=2, label=fam))
    ref = table.loc[table["strategy"] == "pooled-bandit", "saved_net_total"]
    if len(ref):
        ax.axhline(ref.iloc[0], color=REFERENCE, linewidth=1)
        ax.annotate("pooled prior, no probes", (1.0, ref.iloc[0]),
                    xycoords=("axes fraction", "data"), xytext=(-2, 4),
                    textcoords="offset points", ha="right", fontsize=7.5, color=INK_2)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("mean probe spend per newcomer (reward units)")
    ax.set_ylabel("regret saved vs. zero, net, summed")
    ax.set_title("Probing: a fixed budget beats a fixed count", loc="left", pad=24)
    _note(ax, f"Window '{window}'. A budget buys many queries of a cheap model and few of an "
              "expensive one.")
    ax.legend(handles=plotted, loc="lower left")
    return fig


def fig_adoption(df: pd.DataFrame, newcomer: str, featured: list[str],
                 families: dict[str, str]):
    """Traffic share and regret saved over time after one newcomer arrives."""
    g = df[df["newcomer_name"] == newcomer]
    bins = sorted(int(c.split("_b")[1]) for c in g.columns if c.startswith("share_b"))
    t0, n_rounds = int(g["t0"].iloc[0]), int(g["n_rounds"].iloc[0])
    edges = np.linspace(0, n_rounds - t0, len(bins) + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    ends = edges[1:]
    ignore = g[g["strategy"] == "ignore"][[f"cumreg_b{b:02d}" for b in bins]].mean().to_numpy()

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    oracle = g[[f"oracle_share_b{i:02d}" for i in bins]].mean().to_numpy()
    a.plot(mids, oracle, color=INK, linewidth=1)
    a.annotate("oracle", (mids[-1], oracle[-1]), textcoords="offset points", xytext=(4, 0),
               fontsize=7.5, color=INK, va="center")
    handles, ends_right = [], []
    for name in featured:
        rows = g[g["strategy"] == name]
        if rows.empty:
            continue
        color = FAMILY_COLORS[families[name]]
        share = rows[[f"share_b{i:02d}" for i in bins]].mean().to_numpy()
        saved = ignore - rows[[f"cumreg_b{i:02d}" for i in bins]].mean().to_numpy()
        a.plot(mids, share, color=color, linewidth=2)
        b.plot(ends, saved, color=color, linewidth=2)
        ends_right.append((name, float(saved[-1]), color))
        handles.append(Line2D([], [], color=color, linewidth=2, label=name))
    for ax in (a, b):
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("rounds since the newcomer arrived")
    b.axhline(0, color=INK_2, linewidth=0.8)
    a.set_ylabel(f"share of traffic routed to {newcomer}")
    a.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0, decimals=0))
    b.set_ylabel("cumulative regret saved vs. ignoring it")
    a.set_title(f"Adoption of {newcomer}", loc="left")
    b.set_title("Value captured over time", loc="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    _end_labels(b, float(ends[-1]), ends_right)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1.0))
    return fig


# --------------------------------------------------------------------------- #
def latex_policies(summary: pd.DataFrame, order: list[str], window: str) -> str:
    """Strategies (rows) by inner policy (columns): net regret saved and wins."""
    sub = summary[summary["window"] == window]
    policies = list(dict.fromkeys(sub["policy"]))
    lines = [
        r"\begin{tabular}{l" + "r" * len(policies) + "}",
        r"\toprule",
        "Strategy & " + " & ".join(p.split("(")[0] for p in policies) + r" \\",
        r"\midrule",
    ]
    for strategy in order:
        cells = []
        for policy in policies:
            row = sub[(sub["policy"] == policy) & (sub["strategy"] == strategy)]
            cells.append(
                "--" if row.empty else
                f"{row['saved_net_total'].iloc[0]:+.1f} ({row['wins'].iloc[0]}/"
                f"{row['newcomers'].iloc[0]})"
            )
        lines.append(f"{strategy.replace('_', chr(92) + '_')} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def latex_table(table: pd.DataFrame, families: dict[str, str]) -> str:
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        (
            r"Strategy & Family & Saved (net) & Wins & Captured (net) & Share & Never tried"
            r" & Probe cost \\"
        ),
        r"\midrule",
    ]
    for _, r in table.iterrows():
        name = r["strategy"].replace("_", r"\_")
        lines.append(
            f"{name} & {families[r['strategy']]} & {r['saved_net_total']:+.1f} & "
            f"{r['wins']}/{r['newcomers']} & {r['captured_net_pooled']:.2f} & "
            f"{r['share']:.3f} & {r['never_pulled']:.0%} & {r['probe_cost']:.1f} \\\\"
            .replace("%", r"\%")
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Onboarding tables and figures")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--policy", help="policy label (default: the first in the results)")
    ap.add_argument("--window", default="all", help="metric window, e.g. all or w1000")
    ap.add_argument("--newcomer", help="newcomer for the adoption figure "
                                       "(default: the one with the most value at stake)")
    ap.add_argument("--featured", default="zero,pooled-bandit,probe-25,budget-1,forced-50",
                    help="strategies drawn in the adoption figure")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    cfg = load_config(Path(args.config).resolve())
    path = OUT / f"{cfg.stem}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found; run experiments/run_onboarding.py first")
    raw = pd.read_csv(path)
    # Config order, not the CSV's alphabetical order: the first listed policy
    # is the featured one.
    listed = [policy_slug(p) for p in cfg.policies]
    policies = [p for p in listed if p in set(raw["policy"])]
    policies += [p for p in dict.fromkeys(raw["policy"]) if p not in policies]
    policy = args.policy or policies[0]
    if policy not in policies:
        raise SystemExit(f"policy {policy!r} not in results; have {policies}")

    windows = [c.removeprefix("regret_") for c in raw.columns if c.startswith("regret_w")]
    windows.append("all")
    if args.window not in windows:
        raise SystemExit(f"window must be one of {windows}")
    everything = add_saved(add_captured(raw, windows), windows)
    order = [s.name for s in cfg.strategies if s.name in set(everything["strategy"])]
    summaries = pd.concat(
        [summary_table(everything, w, order=order).assign(window=w) for w in windows],
        ignore_index=True,
    )
    rank = {p: i for i, p in enumerate(policies)}
    summaries = summaries.sort_values(
        ["window", "policy"], key=lambda c: c.map(rank) if c.name == "policy" else c,
        kind="stable",
    ).reset_index(drop=True)
    summaries.to_csv(OUT / f"{cfg.stem}_summary.csv", index=False)

    df = everything[everything["policy"] == policy]
    families = {s: family(df[df["strategy"] == s].iloc[0]) for s in order}
    table = summaries[
        (summaries["window"] == args.window) & (summaries["policy"] == policy)
    ].reset_index(drop=True)

    by_newcomer = per_newcomer(df, args.window, metric="saved_net")
    by_newcomer = by_newcomer.reindex(
        index=[n for n in R.short_names() if n in by_newcomer.index],
        columns=[s for s in order if s in by_newcomer.columns],
    )
    by_newcomer.to_csv(OUT / f"{cfg.stem}_by_newcomer.csv")

    tabdir = REPO / "report" / "tables" if SOURCE == "full" else RESULTS / "tables"
    tabdir.mkdir(parents=True, exist_ok=True)
    tex = tabdir / f"res_{cfg.stem}.tex"
    tex.write_text(latex_table(table, families), encoding="utf-8")
    written_tex = [tex]
    if len(policies) > 1:
        multi = tabdir / f"res_{cfg.stem}_by_policy.tex"
        multi.write_text(latex_policies(summaries, order, args.window), encoding="utf-8")
        written_tex.append(multi)

    oracle_share = df.groupby("newcomer_name")[f"oracle_share_{args.window}"].mean()
    stake = df[df["strategy"] == "ignore"].groupby("newcomer_name")[f"gap_{args.window}"].mean()
    newcomer = args.newcomer or str(stake.idxmax())
    featured = [s for s in args.featured.split(",") if s in families]

    heat_cols = [s for s in by_newcomer.columns if s not in REFERENCES]
    written = []
    stem = cfg.stem
    written += _save(fig_saved(table, families, df["newcomer"].nunique(), args.window),
                     f"{stem}_saved")
    written += _save(fig_heatmap(by_newcomer[heat_cols], oracle_share, args.window),
                     f"{stem}_by_newcomer")
    if {"probe count", "probe budget"} & set(families.values()):
        written += _save(fig_probe_tradeoff(table, families, args.window), f"{stem}_probes")
    written += _save(fig_adoption(df, newcomer, featured, families),
                     f"{stem}_adoption_{newcomer}")

    cols = ["strategy", "saved_net_total", "wins", "newcomers", "captured_net_pooled",
            "share", "oracle_share", "never_pulled", "first_pull_median", "probe_cost"]
    with pd.option_context("display.width", 200):
        for pol in policies:
            print(f"\npolicy {pol}, window {args.window}, source {SOURCE}")
            sub = summaries[(summaries["window"] == args.window) & (summaries["policy"] == pol)]
            print(sub[cols].round(3).to_string(index=False))
    print("\nwrote:")
    for p in [str((OUT / f"{cfg.stem}_summary.csv").relative_to(REPO)),
              str((OUT / f"{cfg.stem}_by_newcomer.csv").relative_to(REPO)),
              *(str(t.relative_to(REPO)) for t in written_tex), *written]:
        print(f"  {p}")


if __name__ == "__main__":
    main()
