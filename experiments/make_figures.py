"""Build the paper figures for the active source.

Data figures (pool, lambda, reward structure) are drawn from the loaded
RouterBench file. RQ figures are drawn from ``results/<source>/rq*.csv``.

    uv run python experiments/make_figures.py
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import FIGDIR, LAMBDA_GRID, LAMBDA_REF, RESULTS, data_path, is_frontier

from router_bandit.baselines import non_decreasing_convex_hull
from router_bandit.data import load, short_names

mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})

PALETTE = {
    "Oracle": "#1a202c",
    "Supervised(ridge)": "#2f855a",
    "LinUCB(a=0.3)": "#2b6cb0",
    "D-LinUCB(a=0.3,g=0.9995)": "#805ad5",
    "LinTS(v=0.2)": "#dd6b20",
    "PILOT": "#975a16",
    "eps-greedy(e=0.1)": "#d53f8c",
    "ZeroRouter": "#718096",
    "Cascade": "#6b46c1",
    "Random": "#a0aec0",
    "always-cheapest": "#b7791f",
    "always-premium": "#c53030",
}


LABELS = {
    "Supervised(ridge)": "Supervised (full info)",
    "LinUCB(a=0.3)": "LinUCB",
    "D-LinUCB(a=0.3,g=0.9995)": "Discounted LinUCB",
    "LinTS(v=0.2)": "LinTS",
    "PILOT(a=0.3)": "PILOT-style",
    "eps-greedy(e=0.1)": "epsilon-greedy",
}


def colour(name: str) -> str:
    for key, value in PALETTE.items():
        if name.startswith(key.split("(")[0]):
            return value
    return "#4a5568"


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}")
    print(f"saved -> {FIGDIR / name}.pdf")


def figure_pool(data) -> None:
    """Cost-quality plane and per-family quality. Writes fig1."""
    quality, cost = data.quality, data.cost
    names = short_names()
    mean_cost, mean_quality = cost.mean(0), quality.mean(0)
    hull = non_decreasing_convex_hull(mean_cost, mean_quality)
    oracle = data.oracle(LAMBDA_REF)
    rows = np.arange(data.n_queries)
    oracle_quality = float(quality[rows, oracle].mean())
    oracle_cost = float(cost[rows, oracle].mean())

    families = data.meta["family"].value_counts().index.tolist()
    by_family = np.zeros((len(families), data.n_arms))
    for row, family in enumerate(families):
        mask = (data.meta["family"] == family).to_numpy()
        by_family[row] = quality[mask].mean(0)

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(11.0, 4.0), gridspec_kw={"width_ratios": [1.0, 1.25]}
    )
    ax_left.scatter(mean_cost, mean_quality, s=46, c="#2b6cb0", zorder=3, label="individual LLMs")
    ax_left.plot(
        mean_cost[hull], mean_quality[hull], "-", lw=1.6, c="#2b6cb0",
        alpha=0.75, zorder=2, label="Zero Router (NDCH)",
    )
    ax_left.scatter(
        [oracle_cost], [oracle_quality], marker="*", s=240, c="#c53030", zorder=4,
        label=f"per-query oracle (λ={LAMBDA_REF:g})",
    )
    best_fixed = int(np.argmax(mean_quality))
    ax_left.annotate(
        "", xy=(oracle_cost, oracle_quality), xytext=(oracle_cost, mean_quality[best_fixed]),
        arrowprops={"arrowstyle": "<->", "color": "#c53030", "lw": 1.1},
    )
    ax_left.text(
        oracle_cost * 1.25, (oracle_quality + mean_quality[best_fixed]) / 2,
        f"headroom\n{oracle_quality - mean_quality[best_fixed]:+.3f}",
        color="#c53030", fontsize=8, va="center",
    )
    for i, name in enumerate(names):
        ax_left.annotate(
            name, (mean_cost[i], mean_quality[i]), fontsize=6.5,
            xytext=(4, -6 if i % 2 else 4), textcoords="offset points", alpha=0.85,
        )
    ax_left.set_xscale("log")
    ax_left.set_xlabel("mean cost per query (USD, log scale)")
    ax_left.set_ylabel("mean quality")
    ax_left.set_title("(a) Cost-quality plane")
    ax_left.legend(loc="lower right", frameon=False)

    image = ax_right.imshow(by_family, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax_right.set_xticks(range(data.n_arms))
    ax_right.set_xticklabels(names, rotation=45, ha="right")
    ax_right.set_yticks(range(len(families)))
    ax_right.set_yticklabels(families)
    ax_right.set_title("(b) Mean quality by family")
    ax_right.grid(False)
    for row in range(len(families)):
        best = int(np.argmax(by_family[row]))
        for col in range(data.n_arms):
            value = by_family[row, col]
            ax_right.text(
                col, row, f"{value:.2f}", ha="center", va="center", fontsize=5.6,
                color="white" if value > 0.60 else "black",
                fontweight="bold" if col == best else "normal",
            )
    fig.colorbar(image, ax=ax_right, fraction=0.035, pad=0.02, label="mean quality")
    fig.tight_layout()
    save(fig, "fig1_pool_and_oracle")
    plt.close(fig)


def figure_lambda(data) -> None:
    """Oracle quality and cost as lambda grows. Writes fig2."""
    quality, cost = data.quality, data.cost
    rows = np.arange(data.n_queries)
    points = []
    for lam in list(LAMBDA_GRID) + [75.0, 100.0]:
        chosen = data.rewards(lam).argmax(1)
        points.append({
            "lam": lam,
            "oracle_quality": float(quality[rows, chosen].mean()),
            "oracle_cost": float(cost[rows, chosen].mean()),
        })
    frame = pd.DataFrame(points)
    lam = frame["lam"].to_numpy()
    q = frame["oracle_quality"].to_numpy()
    cost_ratio = frame["oracle_cost"].to_numpy() / frame["oracle_cost"].to_numpy()[0]

    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    ax.axvspan(2, 30, color="#f6ad55", alpha=0.16, zorder=0)
    quality_line, = ax.plot(lam, q, "o-", ms=4.5, lw=1.6, c="#2b6cb0", label="oracle quality (left)")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel(r"$\lambda$  (cost penalty; cost normalised by max per-query cost)")
    ax.set_ylabel("oracle mean quality", color="#2b6cb0")
    ax.tick_params(axis="y", labelcolor="#2b6cb0")
    ax.set_ylim(min(q) - 0.025, max(q) + 0.01)

    ax_cost = ax.twinx()
    cost_line, = ax_cost.plot(
        lam, cost_ratio, "s--", ms=4.5, lw=1.6, c="#c53030",
        label=r"oracle cost relative to $\lambda=0$ (right)",
    )
    ax_cost.set_ylabel(r"oracle cost / cost at $\lambda=0$", color="#c53030")
    ax_cost.tick_params(axis="y", labelcolor="#c53030")
    ax_cost.set_ylim(0, 1.08)
    ax_cost.grid(False)
    ax_cost.spines["right"].set_visible(True)

    at_30 = int(np.argmin(np.abs(lam - 30.0)))
    note = rf"$\lambda=30$: {cost_ratio[at_30]:.0%} of the cost, {q[at_30] / q[0]:.1%} of the quality"
    ax_cost.annotate(
        note, xy=(lam[at_30], cost_ratio[at_30]), xytext=(1.15, 0.30),
        fontsize=8, color="#742a2a",
        arrowprops={"arrowstyle": "->", "color": "#742a2a", "lw": 1.0},
    )
    ax.text(7.0, min(q) - 0.019, "active region", fontsize=8, color="#b7791f", ha="center")
    ax.legend(handles=[quality_line, cost_line], loc="lower left", frameon=False, fontsize=8)
    ax.set_title(r"Calibrating $\lambda$: cost collapses long before quality does")
    fig.tight_layout()
    save(fig, "fig2_lambda_calibration")
    plt.close(fig)


def figure_reward(data) -> None:
    """Quality-value histogram and inter-model correlation. Writes fig3."""
    quality = data.quality
    counts = pd.Series(quality.ravel()).value_counts().sort_index()
    fractional = float((~np.isin(quality.ravel(), [0.0, 1.0])).mean())
    corr = np.corrcoef(quality.T)
    off_diag = corr[np.triu_indices(data.n_arms, 1)]
    names = short_names()

    fig, (ax_hist, ax_corr) = plt.subplots(
        1, 2, figsize=(9.0, 3.1), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    ax_hist.bar(counts.index.astype(str), counts.values, color="#2b6cb0", width=0.72)
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("quality score")
    ax_hist.set_ylabel("count (log)")
    ax_hist.set_title(f"(a) Quality values — {fractional:.1%} fractional")
    ax_hist.tick_params(axis="x", rotation=60)

    image = ax_corr.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax_corr.set_xticks(range(data.n_arms))
    ax_corr.set_xticklabels(names, rotation=90, fontsize=6)
    ax_corr.set_yticks(range(data.n_arms))
    ax_corr.set_yticklabels(names, fontsize=6)
    ax_corr.set_title(f"(b) Inter-model correlation (mean {off_diag.mean():.2f})")
    ax_corr.grid(False)
    fig.colorbar(image, ax=ax_corr, fraction=0.045, pad=0.02)
    fig.tight_layout()
    save(fig, "fig3_reward_structure")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def figure_rq1() -> None:
    raw = pd.read_csv(RESULTS / "rq1.csv")
    hull = raw.loc[is_frontier(raw)]
    df = raw.loc[~is_frontier(raw)]
    agg = df.groupby(["policy", "lam"]).agg(
        reward=("mean_reward", "mean"),
        quality=("mean_quality", "mean"),
        cost=("mean_dollar_cost", "mean"),
        regret=("total_regret", "mean"),
        regret_sd=("total_regret", "std"),
    ).reset_index()

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11.0, 3.9))

    # (a) achieved cost-quality frontier, swept over lambda
    for policy, grp in agg.groupby("policy"):
        grp = grp.sort_values("cost")
        style = "--" if policy in ("Oracle", "Random") else "-"
        axL.plot(grp["cost"], grp["quality"], style, marker="o", ms=3.4, lw=1.5,
                 color=colour(policy), label=policy, alpha=0.9)
    if not hull.empty:
        curve = hull.groupby("policy", as_index=False).agg(
            quality=("mean_quality", "mean"),
            cost=("mean_dollar_cost", "mean"),
        ).sort_values("cost")
        axL.plot(
            curve["cost"], curve["quality"], "--", color=colour("ZeroRouter"),
            lw=1.8, marker="s", ms=3.2, label="Zero Router hull", zorder=3,
        )
    axL.set_xscale("log")
    axL.set_xlabel("mean cost per query (USD, log scale)")
    axL.set_ylabel("mean quality")
    axL.set_title(r"(a) Achieved cost-quality frontier (sweeping $\lambda$)")
    axL.legend(frameon=False, ncol=2, fontsize=7, loc="lower right")

    # (b) total regret at the reference lambda, with bootstrap-free SD bars
    ref = agg[np.isclose(agg["lam"], LAMBDA_REF)].sort_values("regret")
    ref = ref[ref["policy"] != "Oracle"]
    ypos = np.arange(len(ref))
    axR.barh(ypos, ref["regret"], xerr=ref["regret_sd"].fillna(0.0),
             color=[colour(p) for p in ref["policy"]], alpha=0.9,
             error_kw={"lw": 0.9, "capsize": 2.5})
    axR.set_yticks(ypos)
    axR.set_yticklabels(ref["policy"], fontsize=7.5)
    axR.invert_yaxis()
    axR.set_xlabel("cumulative regret vs per-query oracle (lower is better)")
    axR.set_title(rf"(b) Regret at $\lambda={LAMBDA_REF:g}$ (mean $\pm$ sd over seeds)")
    axR.grid(axis="y", alpha=0)

    fig.tight_layout()
    save(fig, "fig4_rq1_frontier_regret")
    plt.close(fig)


def figure_rq2() -> None:
    df = pd.read_csv(RESULTS / "rq2.csv")
    scenarios = [s for s in df["scenario"].unique() if s != "S0-stationary"]
    base = df[df["scenario"] == "S0-stationary"].groupby("policy")["post_reward"].mean()

    agg = df.groupby(["scenario", "policy"]).agg(
        post=("post_reward", "mean"), sd=("post_reward", "std")
    ).reset_index()
    agg["drop"] = agg.apply(lambda r: base.get(r["policy"], np.nan) - r["post"], axis=1)

    policies = sorted(df["policy"].unique())
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    width = 0.8 / len(policies)
    xs = np.arange(len(scenarios))
    for i, policy in enumerate(policies):
        sub = agg[agg["policy"] == policy].set_index("scenario").reindex(scenarios)
        ax.bar(xs + i * width, sub["drop"], width, yerr=sub["sd"].fillna(0.0),
               label=LABELS.get(policy, policy), color=colour(policy), alpha=0.9,
               error_kw={"lw": 0.8, "capsize": 2})
    ax.axhline(0, color="#1a202c", lw=0.8)
    ax.set_xticks(xs + width * (len(policies) - 1) / 2)
    ax.set_xticklabels(scenarios, fontsize=8)
    ax.set_ylabel("post-shift reward lost\nvs stationary (lower is better)")
    ax.set_title("Degradation under each scripted shift")
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    save(fig, "fig5_rq2_shifts")
    plt.close(fig)


def figure_rq3() -> None:
    df = pd.read_csv(RESULTS / "rq3.csv")
    agg = df.groupby(["logger", "estimator"]).agg(
        bias=("bias", "mean"),
        rmse=("abs_error", lambda v: float(np.sqrt(np.mean(np.square(v))))),
        minp=("min_propensity", "mean"),
    ).reset_index()

    loggers = list(dict.fromkeys(df["logger"]))
    estimators = ["IPS", "SNIPS", "DR"]
    colours = {"IPS": "#c53030", "SNIPS": "#dd6b20", "DR": "#2f855a"}

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(10.0, 3.5))
    xs = np.arange(len(loggers))
    width = 0.26
    for i, est in enumerate(estimators):
        sub = agg[agg["estimator"] == est].set_index("logger").reindex(loggers)
        a0.bar(xs + i * width, sub["bias"], width, label=est, color=colours[est], alpha=0.9)
        a1.bar(xs + i * width, sub["rmse"], width, label=est, color=colours[est], alpha=0.9)
    for ax, title, ylab in (
        (a0, "(a) Estimator bias vs simulator ground truth", "mean bias"),
        (a1, "(b) RMSE", "RMSE"),
    ):
        ax.set_xticks(xs + width)
        ax.set_xticklabels(loggers, fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.legend(frameon=False, fontsize=8)
    a0.axhline(0, color="#1a202c", lw=0.8)
    fig.tight_layout()
    save(fig, "fig6_rq3_ope")
    plt.close(fig)


def main() -> None:
    try:
        data = load(data_path())
    except FileNotFoundError as exc:
        print(f"skipping data figures: {exc}")
    else:
        figure_pool(data)
        figure_lambda(data)
        figure_reward(data)
    for name, fn in (("rq1", figure_rq1), ("rq2", figure_rq2), ("rq3", figure_rq3)):
        path = RESULTS / f"{name}.csv"
        if path.exists():
            fn()
        else:
            print(f"skipping {name}: {path} not found")


if __name__ == "__main__":
    main()
