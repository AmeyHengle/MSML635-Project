"""Build the final report's tables and RQ figures from results/full.

Reads only the committed CSVs of the full run (branch final-run), so every
number in the report traces back to one file:

    uv run python experiments/build_paper_assets.py --results results/full --out paper_assets

Writes tables/*.tex and figures/*.pdf (and .png) into --out. The data figures
(pool, lambda, reward structure) and the onboarding figures are copied from
results/full/figures unchanged.
"""

from __future__ import annotations

import argparse
import itertools
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAMBDA_REF = 10.0

# One colour per policy across every RQ figure. Checked with the dataviz
# validator: colour-blind separation passes on all pairs; the closest pair
# (discounted LinUCB vs PILOT-style) also differs by marker and hatch.
COLOUR = {
    "Supervised": "#2f855a",
    "LinTS": "#e69f00",
    "LinUCB": "#2b6cb0",
    "eps-greedy": "#cc79a7",
    "PILOT": "#8c510a",
    "D-LinUCB": "#d55e00",
    "Oracle": "#1a202c",
    "ZeroRouter": "#718096",
    "ParetoBandit": "#56b4e9",  # cited baseline; adds no new validator failure, hatched as well
}
MARKER = {"Supervised": "s", "LinTS": "^", "LinUCB": "o", "eps-greedy": "v",
          "PILOT": "D", "D-LinUCB": "P"}
HATCH = {"PILOT": "////", "ParetoBandit": "\\\\\\\\"}
NAME = {
    "Oracle": "Per-query oracle",
    "Cascade(e=0)": "Cascade, perfect judge",
    "Cascade(e=0.1)": "Cascade, 10\\% judge error",
    "Cascade(e=0.2)": "Cascade, 20\\% judge error",
    "Supervised(ridge)": "Supervised (full information)",
    "LinTS(v=0.2)": "LinTS",
    "D-LinUCB(a=0.3,g=0.9995)": "Discounted LinUCB",
    "LinUCB(a=0.3)": "LinUCB",
    "eps-greedy(e=0.1)": "$\\epsilon$-greedy",
    "PILOT(a=0.3)": "PILOT-style",
    "ZeroRouter": "Zero Router",
    "always-cheapest": "Always cheapest",
    "Random": "Uniform random",
    "always-premium": "Always premium (GPT-4)",
    "ParetoBandit": "ParetoBandit (warm start)",
    "ParetoBandit-cold": "ParetoBandit (cold start)",
}
PLAIN = {k: v.replace("$\\epsilon$", "ε").replace("\\%", "%") for k, v in NAME.items()}
BANDITS = ["LinTS(v=0.2)", "D-LinUCB(a=0.3,g=0.9995)", "LinUCB(a=0.3)",
           "eps-greedy(e=0.1)", "PILOT(a=0.3)"]
SHIFT_ORDER = ["Supervised(ridge)"] + BANDITS
CITED = ["ParetoBandit", "ParetoBandit-cold"]  # the package's two published configurations


def with_cited(res: Path, name: str, cited: str) -> pd.DataFrame:
    """A main-study CSV plus the cited baselines' rows (results/<source>/cited)."""
    d = pd.read_csv(res / name)
    extra = res / "cited" / cited
    return pd.concat([d, pd.read_csv(extra)], ignore_index=True) if extra.exists() else d


def key(policy: str) -> str:
    return policy.split("(")[0]


mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
})


def tex_minus(body: str) -> str:
    """Typeset negative numbers with a real minus and drop negative zeros."""
    body = re.sub(r"(?<![\w$])-(0\.0+)(?!\d*[1-9])", r"\1", body)
    return re.sub(r"(?<![\w$\-{^])-(?=\d)", "$-$", body)


def write(path: Path, body: str) -> None:
    body = tex_minus(body)
    path.write_text(body, encoding="utf-8")
    print("wrote", path)


def save(fig, out: Path, name: str) -> None:
    """Write a figure as PDF (for the paper) and PNG (for the notebook and README)."""
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=150)


def fmt_int(x: float) -> str:
    return f"{x:,.0f}"


# --------------------------------------------------------------------------- RQ1
def rq1_tables(res: Path, out: Path) -> None:
    raw = with_cited(res, "rq1.csv", "pareto_rq1.csv")
    raw = raw[~raw.policy.str.contains("hull")]
    l10 = raw[np.isclose(raw.lam, LAMBDA_REF)]
    g = l10.groupby("policy").agg(
        reward=("heldout_reward", "mean"), sd=("heldout_reward", "std"),
        lo=("heldout_reward_lo", "mean"), hi=("heldout_reward_hi", "mean"),
        quality=("heldout_quality", "mean"), cost=("heldout_dollar_cost", "mean"),
        regret=("total_regret", "mean"), match=("oracle_match", "mean"),
        esc=("escalation_rate", "mean"), down=("downgrade_rate", "mean"),
    )
    sup = g.loc["Supervised(ridge)", "reward"]
    groups = [
        ("Upper bound", ["Oracle"]),
        ("Full information", ["Supervised(ridge)", "Cascade(e=0)", "Cascade(e=0.1)", "Cascade(e=0.2)"]),
        ("Bandit feedback (one label per query)", BANDITS),
        ("Cited bandit router, published configurations", CITED),
        ("No query features", ["ZeroRouter", "always-cheapest", "Random", "always-premium"]),
    ]
    lines = [r"\begin{tabular}{@{}lrcrrrrrrr@{}}", r"\toprule",
             r"Policy & Reward & 95\% CI & \% Sup. & Quality & Cost & Regret & Oracle & Esc. & Down. \\",
             r" & {\scriptsize $\pm$ seed SD} & {\scriptsize held-out} & & & {\scriptsize $10^{-4}$\$} & {\scriptsize stream} & {\scriptsize match \%} & {\scriptsize \%} & {\scriptsize \%} \\",
             r"\midrule"]
    for i, (title, pols) in enumerate(groups):
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for p in pols:
            r = g.loc[p]
            sd = "" if (np.isnan(r.sd) or r.sd < 5e-5) else rf"$\pm${r.sd:.3f}"
            lines.append(
                rf"\quad {NAME[p]} & {r.reward:.3f}{sd} & [{r.lo:.3f}, {r.hi:.3f}] & "
                rf"{100 * r.reward / sup:.1f} & {r.quality:.3f} & {1e4 * r.cost:.2f} & "
                rf"{fmt_int(r.regret)} & {100 * r.match:.1f} & {100 * r.esc:.0f} & {100 * r.down:.0f} \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_rq1.tex", "\n".join(lines) + "\n")

    # APGR / CPT / latency, read from the pipeline's own tables
    def parse(tex: Path) -> dict[str, list[str]]:
        rows = {}
        for line in tex.read_text().splitlines():
            if "&" in line and not line.startswith(("Policy", r"\toprule")):
                cells = [c.strip().rstrip("\\").strip() for c in line.split("&")]
                rows[cells[0]] = cells[1:]
        return rows

    tables = res.parent.parent / "report" / "tables"
    apgr, lat = parse(tables / "res_apgr.tex"), parse(tables / "res_rq1_latency.tex")
    order = [  # (row name in the pipeline's tables, name shown here)
        ("Supervised (full info)", "Supervised"), ("LinTS", "LinTS"),
        ("Discounted LinUCB", "Discounted LinUCB"), ("$\\epsilon$-greedy", "$\\epsilon$-greedy"),
        ("LinUCB", "LinUCB"), ("PILOT-style", "PILOT-style"), ("Zero Router", "Zero Router"),
        ("Cascade (perfect judge)", "Cascade, perfect judge"),
        ("Cascade (10\\% judge error)", "Cascade, 10\\% error"),
        ("Per-query oracle", "Per-query oracle"), ("Random", "Uniform random"),
    ]
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Policy & APGR & CPT ($10^{-4}$\$) & $p_{50}$ (ms) & $p_{99}$ (ms) \\", r"\midrule"]
    for row, shown in order:
        a = apgr[row]
        cpt = "--" if a[1] == "--" else f"{1e4 * float(a[1]):.2f}"
        la = lat.get(row, ["--", "--"])
        lines.append(rf"{shown} & {a[0]} & {cpt} & {la[0]} & {la[1]} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_apgr.tex", "\n".join(lines) + "\n")


def fig_rq1(res: Path, out: Path) -> None:
    raw = pd.read_csv(res / "rq1.csv")
    hull = raw[raw.policy.str.contains("hull")]
    df = raw[~raw.policy.str.contains("hull")]
    agg = df.groupby(["policy", "lam"]).agg(
        q=("heldout_quality", "mean"), c=("heldout_dollar_cost", "mean"),
        regret=("total_regret", "mean"), sd=("total_regret", "std")).reset_index()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.2, 3.35), gridspec_kw={"width_ratios": [1.15, 1]})
    for p in ["Oracle", "Supervised(ridge)"] + BANDITS:
        s = agg[agg.policy == p].sort_values("c")
        k = key(p)
        if p == "Oracle":
            axL.plot(s.c, s.q, "--", color=COLOUR[k], lw=1.2, label="Oracle")
            continue
        axL.plot(s.c, s.q, "-", marker=MARKER[k], ms=3.5, lw=1.4, color=COLOUR[k],
                 label=PLAIN[p], alpha=0.95)
    h = hull.groupby("policy").agg(q=("heldout_quality", "mean"), c=("heldout_dollar_cost", "mean")).sort_values("c")
    axL.plot(h.c, h.q, ":", color=COLOUR["ZeroRouter"], lw=1.4, label="Zero Router hull")
    for p, lab in [("always-cheapest", "Mistral-7B"), ("always-premium", "GPT-4")]:
        s = agg[(agg.policy == p) & np.isclose(agg.lam, LAMBDA_REF)]
        axL.scatter(s.c, s.q, color="#4a5568", s=14, zorder=4)
        axL.annotate(lab, (s.c.iloc[0], s.q.iloc[0]), xytext=(4, 2), textcoords="offset points", fontsize=7, color="#4a5568")
    axL.set_xscale("log")
    axL.set_xlabel("held-out cost per query (USD, log scale)")
    axL.set_ylabel("held-out quality")
    axL.set_title(r"(a) Cost–quality frontier, $\lambda \in \{0,\dots,50\}$")
    axL.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.5,
               handlelength=2.0, columnspacing=1.0)

    ref = agg[np.isclose(agg.lam, LAMBDA_REF) & agg.policy.isin(["Supervised(ridge)", "ZeroRouter"] + BANDITS)].sort_values("regret")
    y = np.arange(len(ref))
    for yi, (_, r) in zip(y, ref.iterrows()):
        k = key(r.policy)
        axR.barh(yi, r.regret / 1000, xerr=r.sd / 1000, height=0.62, color=COLOUR[k],
                 hatch=HATCH.get(k), edgecolor="white", linewidth=0.6,
                 error_kw={"lw": 0.8, "capsize": 2})
        axR.text(r.regret / 1000 + r.sd / 1000 + 0.12, yi, f"{r.regret:,.0f}", va="center", fontsize=7, color="#1a202c")
    axR.set_yticks(y)
    axR.set_yticklabels([PLAIN[p] for p in ref.policy], fontsize=7.5)
    axR.invert_yaxis()
    axR.set_xlim(0, ref.regret.max() / 1000 * 1.22)
    axR.set_xlabel(r"stream regret at $\lambda=10$ (thousands)")
    axR.set_title(r"(b) Cumulative regret, 25,491 rounds")
    axR.grid(axis="y", alpha=0)
    fig.tight_layout()
    save(fig, out, "fig_rq1")
    plt.close(fig)
    print("wrote fig_rq1.pdf")


# --------------------------------------------------------------------------- RQ2
SCEN = ["S1-new-model", "S2-price-change", "S3-query-mix", "S4-silent-degrade"]
SCEN_LABEL = {"S1-new-model": "S1 new model", "S2-price-change": r"S2 price $\times$5",
              "S3-query-mix": "S3 query mix", "S4-silent-degrade": "S4 silent failure"}


def rq2_extra(res: Path) -> pd.DataFrame:
    d = with_cited(res, "rq2.csv", "pareto_rq2.csv")
    base = d[d.scenario == "S0-stationary"][["seed", "policy", "post_regret"]].rename(columns={"post_regret": "b"})
    m = d.merge(base, on=["seed", "policy"])
    m["extra"] = m.post_regret - m.b
    return m[m.scenario != "S0-stationary"]


def rq2_tables(res: Path, out: Path) -> None:
    m = rq2_extra(res)
    sup = m[m.policy == "Supervised(ridge)"][["seed", "scenario", "extra"]].rename(columns={"extra": "sup"})
    m = m.merge(sup, on=["seed", "scenario"])
    d = with_cited(res, "rq2.csv", "pareto_rq2.csv")
    s4 = d[d.scenario == "S4-silent-degrade"].groupby("policy")[["pull_pre", "pull_post"]].mean()
    s1 = d[d.scenario == "S1-new-model"].groupby("policy")["pull_post"].mean()
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{Extra regret after the shift} & \multicolumn{2}{c}{Traffic to the target (\%)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-7}",
             r"Policy & S1 new model & S2 price $\times$5 & S3 query mix & S4 silent failure & S1 after & S4 before$\to$after \\",
             r"\midrule"]
    for p in SHIFT_ORDER + CITED:
        if p == CITED[0]:
            lines.append(r"\midrule")
        cells = []
        for s in SCEN:
            g = m[(m.policy == p) & (m.scenario == s)]
            mean, sd = g.extra.mean(), g.extra.std()
            better = int((g.extra < g.sup).sum())
            tag = "" if p == "Supervised(ridge)" else rf"\,\textsuperscript{{({better})}}"
            txt = rf"{fmt_int(mean)}\,$\pm$\,{sd:,.0f}{tag}"
            if p != "Supervised(ridge)" and better == 5:
                txt = rf"\textbf{{{fmt_int(mean)}}}\,$\pm$\,{sd:,.0f}{tag}"
            cells.append(txt)
        tr = rf"{100 * s1[p]:.1f} & {100 * s4.loc[p, 'pull_pre']:.0f}$\to${100 * s4.loc[p, 'pull_post']:.0f}"
        name = NAME[p].replace("Supervised (full information)", "Supervised (frozen)")
        lines.append(rf"{name} & " + " & ".join(cells) + rf" & {tr} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_rq2.tex", "\n".join(lines) + "\n")

    # recovery (appendix)
    rec = d.groupby(["policy", "scenario"])["rounds_to_recover"].mean().unstack("scenario")
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r"Policy & S0 (no shift) & S1 & S2 & S3 & S4 \\", r"\midrule"]
    for p in SHIFT_ORDER + CITED:
        if p == CITED[0]:
            lines.append(r"\midrule")
        r = rec.loc[p]
        lines.append(rf"{NAME[p].replace('Supervised (full information)', 'Supervised (frozen)')} & " +
                     " & ".join("--" if np.isnan(r[s]) else fmt_int(r[s]) for s in ["S0-stationary"] + SCEN) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_recovery.tex", "\n".join(lines) + "\n")


def fig_rq2(res: Path, out: Path) -> None:
    m = rq2_extra(res)
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    order = SHIFT_ORDER + (["ParetoBandit"] if "ParetoBandit" in set(m.policy) else [])
    n = len(order)
    w = 0.84 / n
    xs = np.arange(len(SCEN))
    rng = np.random.default_rng(0)
    for i, p in enumerate(order):
        k = key(p)
        g = m[m.policy == p].groupby("scenario").extra
        mean = g.mean().reindex(SCEN) / 1000
        sd = g.std().reindex(SCEN) / 1000
        pos = xs + (i - (n - 1) / 2) * w
        ax.bar(pos, mean, w * 0.92, yerr=sd, color=COLOUR[k], hatch=HATCH.get(k),
               edgecolor="white", linewidth=0.5, label=PLAIN[p].replace("Supervised (full information)", "Supervised (frozen)").replace(" (warm start)", ""),
               error_kw={"lw": 0.7, "capsize": 1.5, "ecolor": "#4a5568"})
        for j, s in enumerate(SCEN):
            v = m[(m.policy == p) & (m.scenario == s)].extra.values / 1000
            ax.scatter(pos[j] + rng.uniform(-w * 0.18, w * 0.18, len(v)), v, s=5, color="#1a202c",
                       zorder=3, linewidths=0, alpha=0.7)
    ax.axhline(0, color="#1a202c", lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels([SCEN_LABEL[s] for s in SCEN])
    ax.set_ylabel("extra regret after the shift\n(thousands; lower is better)")
    ax.legend(frameon=False, ncol=4, fontsize=7, loc="upper left")
    ax.grid(axis="x", alpha=0)
    fig.tight_layout()
    save(fig, out, "fig_rq2")
    plt.close(fig)
    print("wrote fig_rq2.pdf")


# --------------------------------------------------------------------------- RQ3
BANDIT_TARGETS = ["LinUCB", "LinTS", "D-LinUCB", "PILOT"]
LOGGERS = ["uniform", "eps-greedy(0.3)", "eps-greedy(0.1)"]
LOGGER_LABEL = {"uniform": "Uniform", "eps-greedy(0.3)": r"$\epsilon$-greedy, $\epsilon=0.3$",
                "eps-greedy(0.1)": r"$\epsilon$-greedy, $\epsilon=0.1$"}
EST = ["IPS", "SNIPS", "DR"]


def rank_accuracy(d: pd.DataFrame, targets: list[str]) -> pd.Series:
    rows = []
    for (seed, lg, est), g in d.groupby(["seed", "logger", "estimator"]):
        g = g.set_index("target")
        ok = [np.sign(g.truth[a] - g.truth[b]) == np.sign(g.estimate[a] - g.estimate[b])
              for a, b in itertools.combinations(targets, 2)]
        rows.append({"logger": lg, "estimator": est, "acc": np.mean(ok)})
    return pd.DataFrame(rows).groupby(["logger", "estimator"]).acc.mean()


def rq3_tables(res: Path, out: Path) -> None:
    d = pd.read_csv(res / "rq3.csv")
    d["err"] = d.estimate - d.truth
    agg = d.groupby(["logger", "estimator"]).agg(bias=("err", "mean"), rmse=("err", lambda e: np.sqrt(np.mean(e ** 2))),
                                                 minp=("min_propensity", "mean"))
    accb = rank_accuracy(d, BANDIT_TARGETS)
    acca = rank_accuracy(d, sorted(d.target.unique()))
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{Pairs ranked correctly} \\", r"\cmidrule(l){5-6}",
             r"Logger ($\min p$) & Est. & Bias & RMSE & 4 bandits & all 6 \\", r"\midrule"]
    for i, lg in enumerate(LOGGERS):
        if i:
            lines.append(r"\addlinespace")
        for j, e in enumerate(EST):
            r = agg.loc[(lg, e)]
            lab = rf"{LOGGER_LABEL[lg]} ({r.minp:.3f})" if j == 0 else ""
            best = agg.loc[lg].rmse.idxmin() == e
            rmse = rf"\textbf{{{r.rmse:.4f}}}" if best else f"{r.rmse:.4f}"
            lines.append(rf"{lab} & {e} & {r.bias:+.4f} & {rmse} & {accb[(lg, e)]:.2f} & {acca[(lg, e)]:.2f} \\".replace("+-", "-"))
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_rq3.tex", "\n".join(lines) + "\n")

    truth = d.drop_duplicates(["seed", "target"]).groupby("target").truth.agg(["mean", "std"])
    t = d[d.logger == "eps-greedy(0.1)"].groupby(["target", "estimator"]).err.apply(lambda e: np.sqrt(np.mean(e ** 2))).unstack()
    tu = d[d.logger == "uniform"].groupby(["target", "estimator"]).err.apply(lambda e: np.sqrt(np.mean(e ** 2))).unstack()
    order = ["Supervised", "D-LinUCB", "LinTS", "LinUCB", "PILOT", "always-cheapest"]
    names = {"Supervised": "Supervised", "D-LinUCB": "Discounted LinUCB", "LinTS": "LinTS", "LinUCB": "LinUCB",
             "PILOT": "PILOT-style", "always-cheapest": "Always cheapest"}
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{RMSE, $\epsilon=0.1$ logs} & DR, uniform \\", r"\cmidrule(lr){3-5}\cmidrule(l){6-6}",
             r"Target & True value & IPS & SNIPS & DR & RMSE \\", r"\midrule"]
    for tg in order:
        sd = truth.loc[tg, "std"]
        sdt = "" if sd < 5e-5 else rf"\,$\pm$\,{sd:.3f}"
        lines.append(rf"{names[tg]} & {truth.loc[tg, 'mean']:.3f}{sdt} & {t.loc[tg, 'IPS']:.3f} & {t.loc[tg, 'SNIPS']:.3f} & {t.loc[tg, 'DR']:.3f} & {tu.loc[tg, 'DR']:.3f} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_rq3_targets.tex", "\n".join(lines) + "\n")


def fig_rq3(res: Path, out: Path) -> None:
    d = pd.read_csv(res / "rq3.csv")
    d["err"] = d.estimate - d.truth
    rmse = d.groupby(["logger", "estimator"]).err.apply(lambda e: np.sqrt(np.mean(e ** 2)))
    acc = rank_accuracy(d, BANDIT_TARGETS)
    col = {"IPS": "#b2182b", "SNIPS": "#e69f00", "DR": "#2166ac"}
    hatch = {"IPS": None, "SNIPS": "////", "DR": None}
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(7.2, 2.5))
    xs = np.arange(len(LOGGERS))
    w = 0.26
    for i, e in enumerate(EST):
        a0.bar(xs + (i - 1) * w, [rmse[(lg, e)] for lg in LOGGERS], w * 0.92, color=col[e], hatch=hatch[e],
               edgecolor="white", linewidth=0.5, label=e)
        a1.bar(xs + (i - 1) * w, [acc[(lg, e)] for lg in LOGGERS], w * 0.92, color=col[e], hatch=hatch[e],
               edgecolor="white", linewidth=0.5, label=e)
    a1.axhline(0.5, color="#4a5568", lw=0.8, ls="--")
    a1.text(-0.45, 0.52, "chance", fontsize=7, color="#4a5568", ha="left")
    labels = ["uniform", r"$\epsilon=0.3$", r"$\epsilon=0.1$"]
    for ax in (a0, a1):
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.grid(axis="x", alpha=0)
        ax.set_xlabel("logging policy")
    a0.set_ylabel("RMSE vs true value")
    a0.set_title("(a) Error, pooled over six targets")
    a1.set_ylabel("share of pairs ordered correctly")
    a1.set_ylim(0, 1)
    a1.set_title("(b) Ranking the four bandit routers")
    a0.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "fig_rq3")
    plt.close(fig)
    print("wrote fig_rq3.pdf")


# --------------------------------------------------------------------------- onboarding
FAMILY = [
    ("Reference", ["ignore", "zero", "informed"]),
    ("Prior only", ["optimistic", "pooled-bandit", "pooled-calibration", "meta-price-bandit",
                    "meta-price-calibration", "meta-card-bandit", "meta-card-calibration"]),
    ("Probe count", ["probe-25", "probe-50", "probe-100", "probe-200"]),
    ("Probe budget", ["budget-1", "budget-3", "budget-10"]),
    ("Prior and probes", ["meta-price-calibration+probe-25", "pooled-bandit+budget-3"]),
    ("Forced traffic", ["forced-50", "forced-200"]),
]


def onboarding_saved(raw: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    z = raw[raw.strategy == "zero"][by + ["newcomer_name", "seed", "regret_all"]].rename(columns={"regret_all": "rz"})
    m = raw.merge(z, on=by + ["newcomer_name", "seed"])
    m["saved"] = m.rz - m.regret_all - m.probe_cost
    return m


def onboarding_tables(res: Path, out: Path) -> None:
    on = res / "onboarding"
    raw = pd.read_csv(on / "onboarding.csv")
    m = onboarding_saved(raw, ["policy"])
    per_seed = m.groupby(["strategy", "seed"]).saved.sum().unstack("seed")
    summ = pd.read_csv(on / "onboarding_summary.csv")
    summ = summ[summ.window == "all"].set_index("strategy")
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"Strategy & Saved & Seeds & Newcomers & Captured & Share & Probe & Prior \\",
             r" & {\scriptsize net, $\pm$ SD} & {\scriptsize $>0$} & {\scriptsize won} & {\scriptsize \%} & {\scriptsize \%} & {\scriptsize spend} & {\scriptsize bias} \\",
             r"\midrule"]
    for i, (fam, strats) in enumerate(FAMILY):
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{fam}}}}} \\")
        for s in strats:
            r = summ.loc[s]
            ps = per_seed.loc[s]
            sd = "" if s == "zero" else rf"\,$\pm$\,{ps.std():,.0f}"
            saved = fmt_int(r.saved_net_total)
            if s == "budget-1":
                saved = rf"\textbf{{{saved}}}"
            pb = "--" if np.isnan(r.prior_bias) else f"{r.prior_bias:+.2f}"
            lines.append(
                rf"\quad \texttt{{{s}}} & {saved}{sd} & {int((ps > 0).sum()) if s != 'zero' else '--'} & "
                rf"{int(r.wins)}/{int(r.newcomers)} & {'ref.' if s == 'informed' else f'{100 * r.captured_net_pooled:.0f}'} & {100 * r.share:.1f} & "
                rf"{r.probe_cost:,.1f} & {pb} \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_onboarding.tex", "\n".join(lines).replace(r"\texttt{informed} & $-$13,068", r"\texttt{informed} & $-$13,068") + "\n")

    # inner-policy ablation
    rawp = pd.read_csv(on / "onboarding_policies.csv")
    rawp["pol"] = rawp.policy.str.split("(").str[0]
    mp = onboarding_saved(rawp, ["policy", "pol"])
    ps = mp.groupby(["pol", "strategy", "seed"]).saved.sum().groupby(["pol", "strategy"])
    mean, pos = ps.mean().unstack("pol"), ps.apply(lambda s: int((s > 0).sum())).unstack("pol")
    sp = pd.read_csv(on / "onboarding_policies_summary.csv")
    sp = sp[sp.window == "all"]
    sp["pol"] = sp.policy.str.split("(").str[0]
    cap = sp[sp.strategy == "zero"].set_index("pol").captured_net_pooled
    pols = ["linucb", "d-linucb", "lints", "eps-greedy"]
    head = {"linucb": "LinUCB", "d-linucb": "Disc.\\ LinUCB", "lints": "LinTS", "eps-greedy": "$\\epsilon$-greedy"}
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             "Strategy & " + " & ".join(head[p] for p in pols) + r" \\", r"\midrule",
             r"\textit{Zero prior captures} & " + " & ".join(f"{100 * cap[p]:.0f}\\%" for p in pols) + r" \\",
             r"\addlinespace"]
    for s in ["ignore", "optimistic", "pooled-bandit", "probe-25", "budget-1", "forced-50"]:
        cells = []
        for p in pols:
            v = fmt_int(mean.loc[s, p])
            if s == "budget-1":
                v = rf"\textbf{{{v}}}"
            cells.append(rf"{v}\,\textsuperscript{{({pos.loc[s, p]})}}")
        lines.append(rf"\texttt{{{s}}} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_onboarding_policies.tex", "\n".join(lines) + "\n")

    # numbers quoted in the text
    yi = m[(m.newcomer_name == "yi-34b")]
    print("\n-- onboarding text numbers")
    print("Yi-34B share by strategy:", yi.groupby("strategy").share_all.mean().round(3)[["zero", "budget-1", "probe-50", "pooled-bandit"]].to_dict())
    print("Yi-34B oracle share:", round(yi.oracle_share_all.mean(), 3))
    print("budget-1 saved from Yi-34B:", round(yi[yi.strategy == "budget-1"].saved.mean(), 1),
          "of", round(per_seed.loc["budget-1"].mean(), 1))
    print("budget-1 per-seed:", per_seed.loc["budget-1"].round(0).tolist())
    print("first pull median zero:", summ.loc["zero", "first_pull_median"], " budget-1:", summ.loc["budget-1", "first_pull_median"])


# --------------------------------------------------------------------------- teaser and main table
def fig_teaser(res: Path, out: Path) -> None:
    """Figure 1: (a) frozen vs discounted LinUCB under each shift; (b) a newcomer's adoption."""
    m = rq2_extra(res)
    on = pd.read_csv(res / "onboarding" / "onboarding.csv")
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.3, 4.3), gridspec_kw={"height_ratios": [1, 1]})
    pols = [("Supervised(ridge)", "Frozen supervised"), ("D-LinUCB(a=0.3,g=0.9995)", "Discounted LinUCB")]
    xs = np.arange(len(SCEN))
    w = 0.36
    rng = np.random.default_rng(0)
    for i, (p, lab) in enumerate(pols):
        k = key(p)
        g = m[m.policy == p].groupby("scenario").extra
        mean, sd = g.mean().reindex(SCEN) / 1000, g.std().reindex(SCEN) / 1000
        pos = xs + (i - 0.5) * w
        a.bar(pos, mean, w * 0.92, yerr=sd, color=COLOUR[k], edgecolor="white", linewidth=0.5,
              label=lab, error_kw={"lw": 0.7, "capsize": 1.5, "ecolor": "#4a5568"})
        for j, s in enumerate(SCEN):
            v = m[(m.policy == p) & (m.scenario == s)].extra.values / 1000
            a.scatter(pos[j] + rng.uniform(-w * 0.15, w * 0.15, len(v)), v, s=4, color="#1a202c",
                      zorder=3, linewidths=0, alpha=0.7)
    a.axhline(0, color="#1a202c", lw=0.6)
    a.set_xticks(xs)
    a.set_xticklabels(["new\nmodel", "price\n×5", "query\nmix", "silent\nfailure"], fontsize=7.5)
    a.set_ylabel("extra regret (thousands)", fontsize=8)
    a.set_title("(a) Regret added by each shift", fontsize=8.5, loc="left")
    a.legend(frameon=False, fontsize=6.8, loc="upper left")
    a.grid(axis="x", alpha=0)

    g = on[(on.newcomer_name == "yi-34b")]
    bins = sorted(int(c.split("_b")[1]) for c in g.columns if c.startswith("share_b"))
    t0, n = int(g.t0.iloc[0]), int(g.n_rounds.iloc[0])
    edges = np.linspace(0, n - t0, len(bins) + 1)
    mids = (edges[:-1] + edges[1:]) / 2 / 1000
    cols = [f"share_b{i:02d}" for i in bins]
    oracle = g[[f"oracle_share_b{i:02d}" for i in bins]].mean().to_numpy()
    for strat, lab, col in [("budget-1", "probe budget of 1", "#2f855a"), ("zero", "zero prior (default)", "#b2182b")]:
        mu = g[g.strategy == strat][cols].to_numpy().mean(0) * 100
        b.plot(mids, mu, color=col, lw=1.8, label=lab)
    b.plot(mids, oracle * 100, color="#1a202c", lw=1, ls="--", label="oracle")
    b.set_xlabel("rounds after the model joins (thousands)", fontsize=8)
    b.set_ylabel("traffic to Yi-34B (%)", fontsize=8)
    b.set_title("(b) A strong model joins mid-stream (LinUCB)", fontsize=8.5, loc="left")
    b.set_ylim(-2, 62)
    b.legend(frameon=False, fontsize=6.8, loc="center right")
    fig.tight_layout(h_pad=1.0)
    save(fig, out, "fig_teaser")
    plt.close(fig)
    print("wrote fig_teaser.pdf")


def tab_main(res: Path, out: Path) -> None:
    """Table 1: compact stationary results at lambda = 10."""
    raw = with_cited(res, "rq1.csv", "pareto_rq1.csv")
    raw = raw[~raw.policy.str.contains("hull")]
    l10 = raw[np.isclose(raw.lam, LAMBDA_REF)]
    g = l10.groupby("policy").agg(reward=("heldout_reward", "mean"), sd=("heldout_reward", "std"),
                                  quality=("heldout_quality", "mean"),
                                  cost=("heldout_dollar_cost", "mean"), regret=("total_regret", "mean"))
    sup = g.loc["Supervised(ridge)", "reward"]
    rows = [("Oracle", "Per-query oracle"), ("Supervised(ridge)", "Supervised"),
            None,
            ("LinTS(v=0.2)", "LinTS"), ("D-LinUCB(a=0.3,g=0.9995)", "Discounted LinUCB"),
            ("LinUCB(a=0.3)", "LinUCB"), ("eps-greedy(e=0.1)", "$\\epsilon$-greedy"),
            ("PILOT(a=0.3)", "PILOT-style"),
            None,
            *([("ParetoBandit", "ParetoBandit, warm"), ("ParetoBandit-cold", "ParetoBandit, cold"), None]
              if "ParetoBandit" in g.index else []),
            ("ZeroRouter", "Zero Router"), ("always-premium", "Always GPT-4")]
    best_bandit = max(BANDITS, key=lambda p: g.loc[p, "reward"])
    lines = [r"\begin{tabular}{@{}lccccr@{}}", r"\toprule",
             r"Router & Reward & Quality & \% Sup. & Cost & Regret \\", r"\midrule"]
    for r in rows:
        if r is None:
            lines.append(r"\midrule")
            continue
        p, name = r
        x = g.loc[p]
        rew = f"{x.reward:.3f}"
        if p == best_bandit:
            rew = rf"\textbf{{{rew}}}"
        pct = f"{100 * x.reward / sup:.1f}" if x.reward > 0 else "--"
        lines.append(rf"{name} & {rew} & {x.quality:.3f} & {pct} & {1e4 * x.cost:.2f} & {x.regret / 1000:.1f}k \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_main.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------- cited baselines
def cited_onboarding_table(res: Path, out: Path) -> None:
    """ParetoBandit's built-in onboarding next to LinUCB's zero prior and budget-1."""
    path = res / "cited" / "pareto_onboarding.csv"
    if not path.exists():
        return
    po = pd.read_csv(path)
    po = po[po.policy.isin(CITED)].assign(router=lambda d: d.policy, base=lambda d: d.policy)
    on = pd.read_csv(res / "onboarding" / "onboarding.csv")
    on = on[on.strategy.isin(["zero", "budget-1"])].assign(router=lambda d: "LinUCB " + d.strategy,
                                                           base="LinUCB(a=0.3)")
    keep = ["router", "base", "newcomer", "seed", "regret_all", "share_all", "oracle_share_all", "first_pull"]
    a = pd.concat([on[keep], po[keep]], ignore_index=True)
    rq2 = with_cited(res, "rq2.csv", "pareto_rq2.csv")
    s0 = rq2[rq2.scenario == "S0-stationary"].set_index(["policy", "seed"]).post_regret
    a["late"] = a.regret_all.to_numpy() - s0.loc[list(zip(a.base, a.seed))].to_numpy()
    yi = 4  # zero-one-ai/Yi-34B-Chat
    rows = [("LinUCB zero", "LinUCB, zero prior (default)"), ("LinUCB budget-1", "LinUCB, probe budget of 1"),
            ("ParetoBandit", NAME["ParetoBandit"]), ("ParetoBandit-cold", NAME["ParetoBandit-cold"])]
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Late-arrival cost} & \multicolumn{2}{c}{Traffic to newcomer (\%)} & First pull \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Router & all 11 & \texttt{yi-34b} & all 11 & \texttt{yi-34b} & {\scriptsize median rounds} \\",
             r"\midrule"]
    for r, shown in rows:
        g = a[a.router == r]
        tot = g.groupby("seed").late.sum()
        y = g[g.newcomer == yi]
        lines.append(rf"{shown} & {fmt_int(tot.mean())}\,$\pm$\,{tot.std():,.0f} & {fmt_int(y.late.mean())} & "
                     rf"{100 * g.share_all.mean():.1f} & {100 * y.share_all.mean():.1f} & {fmt_int(g.first_pull.median())} \\")
    o = a[a.router == "LinUCB zero"]
    lines += [r"\midrule",
              rf"Oracle & -- & -- & {100 * o.oracle_share_all.mean():.1f} & {100 * o[o.newcomer == yi].oracle_share_all.mean():.1f} & -- \\",
              r"\bottomrule", r"\end{tabular}"]
    write(out / "tab_cited_onboarding.tex", "\n".join(lines) + "\n")


ROUTELLM_LAMS = [1.0, 2.0, 3.0, 5.0]
TWO = [("RouteLLM BERT", "RouteLLM (BERT, pretrained)"), ("Supervised (two models)", "Supervised"),
       ("LinTS (two models)", "LinTS"), ("D-LinUCB (two models)", "Discounted LinUCB"),
       ("LinUCB (two models)", "LinUCB")]


def routellm_assets(res: Path, tables: Path, figures: Path) -> None:
    c = res / "cited"
    if not (c / "routellm_apgr.csv").exists():
        return
    scores = pd.read_csv(c / "routellm_scores.csv", usecols=["fake"])
    assert not scores.fake.any(), "RouteLLM scores are the pipeline-test stand-ins"
    ap = pd.read_csv(c / "routellm_apgr.csv").set_index("policy")
    lam = pd.read_csv(c / "routellm_lambda.csv")
    runs = pd.read_csv(c / "routellm_runs.csv")

    # (a) threshold-free view
    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"Ranking of queries & APGR & CPT(50\%) & CPT(80\%) \\", r"\midrule"]
    for k, shown in [("RouteLLM BERT", "RouteLLM (BERT, pretrained)"),
                     ("Supervised (two models)", "Supervised ridge, our features"),
                     ("Random", "Random"), ("Oracle ranking", "Oracle")]:
        r = ap.loc[k]
        lines.append(rf"{shown} & {r.apgr:.3f} & {100 * r.cpt50:.0f}\% & {100 * r.cpt80:.0f}\% \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(tables / "tab_routellm_apgr.tex", "\n".join(lines) + "\n")

    # (b) lambda sweep: share of the gap from the better single model to the oracle that is closed
    piv = lam.pivot(index="policy", columns="lam", values="gap_closed")
    share = lam.pivot(index="policy", columns="lam", values="gpt4_share")
    sd = (runs[runs.policy.isin([k for k, _ in TWO])].groupby(["policy", "lam"]).reward.std()
          .unstack("lam"))
    gap = lam.pivot(index="policy", columns="lam", values="reward")
    width = gap.loc["Oracle (two models)"] - np.maximum(gap.loc["Always Mixtral"], gap.loc["Always GPT-4"])
    lines = [r"\begin{tabular}{@{}l" + "r" * len(ROUTELLM_LAMS) + r"@{}}", r"\toprule",
             r"Router & " + " & ".join(rf"$\lam = {x:g}$" for x in ROUTELLM_LAMS) + r" \\", r"\midrule"]
    best = {x: max(piv.loc[k, x] for k, _ in TWO) for x in ROUTELLM_LAMS}
    for k, shown in TWO:
        cells = []
        for x in ROUTELLM_LAMS:
            v = f"{piv.loc[k, x]:.2f}"
            if np.isclose(piv.loc[k, x], best[x]):
                v = rf"\textbf{{{v}}}"
            e = sd.loc[k, x] / width[x] if k in sd.index and not np.isnan(sd.loc[k, x]) else np.nan
            pm = "" if np.isnan(e) else rf"\,{{\scriptsize$\pm${e:.2f}}}"
            cells.append(rf"{v}{pm} {{\scriptsize({100 * share.loc[k, x]:.0f}\%)}}")
        lines.append(rf"{shown} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule",
              r"Oracle, GPT-4 share & " + " & ".join(rf"{{\scriptsize({100 * share.loc['Oracle (two models)', x]:.0f}\%)}}"
                                                       for x in ROUTELLM_LAMS) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    write(tables / "tab_routellm_lambda.tex", "\n".join(lines) + "\n")

    # figure: PGR against the share of GPT-4 calls, with our bandits as points
    cur = pd.read_csv(c / "routellm_curve.csv")
    qw = lam[(lam.policy == "Always Mixtral")].quality.mean()
    qs = lam[(lam.policy == "Always GPT-4")].quality.mean()
    fig, ax = plt.subplots(figsize=(3.3, 3.05))
    for k, lab, col, ls in [("Oracle ranking", "_oracle", "#1a202c", "--"),
                            ("Supervised (two models)", "supervised", COLOUR["Supervised"], "-"),
                            ("RouteLLM BERT", "RouteLLM", "#7b3294", "-")]:
        g = cur[cur.policy == k]
        ax.plot(100 * g.gpt4_share, g.pgr * 100, color=col, lw=1.6 if k != "Oracle ranking" else 1, ls=ls, label=lab,
                clip_on=True)
    for k, lab, base in [("LinTS (two models)", "LinTS", "LinTS"), ("D-LinUCB (two models)", "Discounted LinUCB", "D-LinUCB"),
                         ("LinUCB (two models)", "LinUCB", "LinUCB")]:
        g = lam[(lam.policy == k) & lam.lam.isin(ROUTELLM_LAMS)]
        ax.scatter(100 * g.gpt4_share, 100 * (g.quality - qw) / (qs - qw), s=22, marker=MARKER[base],
                   color=COLOUR[base], edgecolor="white", linewidth=0.5, zorder=4, label=f"{lab} ($\\lambda$ = 1–5)")
    ax.plot([0, 100], [0, 100], color="#a0aec0", lw=1, ls=":", label="random")
    ax.text(13.5, 88, "oracle", fontsize=7, color="#1a202c", ha="right")
    ax.set_xlim(0, 100)
    ax.set_ylim(-3, 108)
    ax.set_xlabel("calls sent to GPT-4 (%)")
    ax.set_ylabel("quality gap recovered (PGR, %)")
    ax.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2,
              handlelength=1.6, columnspacing=1.0)
    fig.tight_layout()
    save(fig, figures, "fig_routellm")
    plt.close(fig)
    print("wrote fig_routellm.pdf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    (a.out / "tables").mkdir(parents=True, exist_ok=True)
    (a.out / "figures").mkdir(parents=True, exist_ok=True)
    rq1_tables(a.results, a.out / "tables")
    rq2_tables(a.results, a.out / "tables")
    rq3_tables(a.results, a.out / "tables")
    onboarding_tables(a.results, a.out / "tables")
    cited_onboarding_table(a.results, a.out / "tables")
    routellm_assets(a.results, a.out / "tables", a.out / "figures")
    fig_rq1(a.results, a.out / "figures")
    fig_rq2(a.results, a.out / "figures")
    fig_rq3(a.results, a.out / "figures")
    fig_teaser(a.results, a.out / "figures")
    tab_main(a.results, a.out / "tables")


if __name__ == "__main__":
    main()
