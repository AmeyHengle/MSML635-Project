"""Check that every experiment is complete, current and consistent.

    uv run python experiments/check_results.py
    RB_SOURCE=fixture uv run python experiments/check_results.py

For the active source it checks that:

* ``meta.json`` matches the current settings and metrics stamp;
* each of ``rq1.csv``, ``rq2.csv`` and ``rq3.csv`` was written by the current
  code (its ``.stamp.json`` sidecar) and holds every declared policy for every
  lambda, scenario, logger, target, estimator and seed, exactly once, with no
  missing values in the headline columns;
* the report tables and figures exist;
* the onboarding study covers every newcomer, policy, strategy and seed in
  ``configs/onboarding.yaml`` and was written by the current onboarding code;
* on the fixture, the feature ablation still picks the frozen features.

The expected policy sets are the ones ``run_all.py`` declares and asserts
while it runs, so the two cannot drift apart. Writes ``coverage.md`` next to
the results and exits 1 if anything fails.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from common import (
    DIM,
    FEATURE_BACKEND,
    FIGDIR,
    LAMBDA_GRID,
    LAMBDA_REF,
    METRICS,
    REPO,
    RESULTS,
    SEEDS,
    SOURCE,
    is_frontier,
)
from run_all import (
    RQ1_POLICIES,
    RQ2_POLICIES,
    RQ2_SCENARIOS,
    RQ3_ESTIMATORS,
    RQ3_LOGGERS,
    RQ3_TARGETS,
)
from run_onboarding import DEFAULT_CONFIG, OUT, VERSION, load_config, policy_slug

from router_bandit.data import registry as R

TABDIR = REPO / "report" / "tables" if SOURCE == "full" else RESULTS / "tables"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    warn: bool = False  # a warning does not fail the run

    @property
    def status(self) -> str:
        return "PASS" if self.ok else ("WARN" if self.warn else "FAIL")


def _missing_combos(df: pd.DataFrame, keys: dict[str, list], label: str) -> list[str]:
    """Each combination of ``keys`` values must appear exactly once."""
    want = pd.MultiIndex.from_product(list(keys.values()), names=list(keys)).to_frame(index=False)
    have = df[list(keys)]
    counts = have.value_counts().rename("n").reset_index()
    merged = want.merge(counts, on=list(keys), how="left")
    problems = []
    missing = merged[merged["n"].isna()]
    dupes = merged[merged["n"] > 1]
    if len(missing):
        sample = missing.head(3).to_dict("records")
        problems.append(f"{len(missing)} missing {label} (e.g. {sample})")
    if len(dupes):
        problems.append(f"{len(dupes)} duplicated {label}")
    extra = set(map(tuple, have.drop_duplicates().to_numpy())) - set(map(tuple, want.to_numpy()))
    if extra:
        problems.append(f"{len(extra)} unexpected {label} (e.g. {sorted(extra)[:2]})")
    return problems


def _stamp(name: str) -> Check | None:
    path = RESULTS / f"{name}.csv"
    side = path.with_suffix(".stamp.json")
    if not path.exists():
        return Check(f"{name}: results", False, f"{path.relative_to(REPO)} not found")
    if not side.exists():
        return Check(f"{name}: results", False, "no .stamp.json; written by older code, rerun")
    stamp = json.loads(side.read_text())
    if stamp.get("metrics") != METRICS:
        return Check(f"{name}: results", False,
                     f"stamp {stamp.get('metrics')!r} is not the current {METRICS!r}")
    return None


def _nan(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [f"NaN in {c} ({int(df[c].isna().sum())} rows)" for c in cols if df[c].isna().any()]


def check_meta() -> Check:
    path = RESULTS / "meta.json"
    if not path.exists():
        return Check("meta.json", False, "missing; run run_all.py")
    meta = json.loads(path.read_text())
    want = {
        "source": SOURCE, "seeds": SEEDS, "lambda_grid": LAMBDA_GRID, "lambda_ref": LAMBDA_REF,
        "feature_backend": FEATURE_BACKEND, "feature_dim": DIM, "metrics": METRICS,
    }
    diffs = {k: (meta.get(k), v) for k, v in want.items() if meta.get(k) != v}
    return Check("meta.json", not diffs, "current" if not diffs else f"differs: {diffs}")


def check_rq1() -> Check:
    if (bad := _stamp("rq1")) is not None:
        return bad
    df = pd.read_csv(RESULTS / "rq1.csv")
    front = is_frontier(df)
    main = df[~front]
    problems = _missing_combos(
        main, {"lam": [float(x) for x in LAMBDA_GRID], "seed": SEEDS, "policy": list(RQ1_POLICIES)},
        "(lambda, seed, policy) rows",
    )
    hull = df[front]
    hull_seeds = set(hull.loc[np.isclose(hull["lam"], LAMBDA_REF), "seed"])
    if hull_seeds != set(SEEDS):
        problems.append(f"Zero Router hull sweep missing for seeds {sorted(set(SEEDS) - hull_seeds)}")
    problems += _nan(main, ["mean_reward", "total_regret", "heldout_reward"])
    n = len(LAMBDA_GRID) * len(SEEDS) * len(RQ1_POLICIES)
    return Check("rq1: stationary", not problems,
                 "; ".join(problems) or f"{len(RQ1_POLICIES)} policies x {len(LAMBDA_GRID)} "
                 f"lambdas x {len(SEEDS)} seeds = {n} rows, plus the hull sweep")


def check_rq2() -> Check:
    if (bad := _stamp("rq2")) is not None:
        return bad
    df = pd.read_csv(RESULTS / "rq2.csv")
    problems = _missing_combos(
        df, {"scenario": list(RQ2_SCENARIOS), "seed": SEEDS, "policy": list(RQ2_POLICIES)},
        "(scenario, seed, policy) rows",
    )
    problems += _nan(df, ["pre_reward", "post_reward", "post_regret"])
    if df["t0"].nunique() != 1:
        problems.append(f"arrival round differs across rows: {sorted(df['t0'].unique())}")
    return Check("rq2: shifts", not problems,
                 "; ".join(problems) or f"{len(RQ2_POLICIES)} policies x {len(RQ2_SCENARIOS)} "
                 f"scenarios x {len(SEEDS)} seeds")


def check_rq3() -> Check:
    if (bad := _stamp("rq3")) is not None:
        return bad
    df = pd.read_csv(RESULTS / "rq3.csv")
    problems = _missing_combos(
        df,
        {"seed": SEEDS, "logger": list(RQ3_LOGGERS), "target": list(RQ3_TARGETS),
         "estimator": list(RQ3_ESTIMATORS)},
        "(seed, logger, target, estimator) rows",
    )
    finite = np.isfinite(df[["estimate", "truth", "bias"]].to_numpy(dtype=float)).all()
    if not finite:
        problems.append("non-finite estimate, truth or bias")
    return Check("rq3: off-policy evaluation", not problems,
                 "; ".join(problems) or f"{len(RQ3_LOGGERS)} loggers x {len(RQ3_TARGETS)} "
                 f"targets x {len(RQ3_ESTIMATORS)} estimators x {len(SEEDS)} seeds")


def check_outputs() -> list[Check]:
    tables = ["res_pool", "res_rq1", "res_rq1_latency", "res_apgr", "res_rq2",
              "res_rq2_recovery", "res_rq3", "res_rq3_targets"]
    figures = ["fig1_pool_and_oracle", "fig2_lambda_calibration", "fig3_reward_structure",
               "fig4_rq1_frontier_regret", "fig5_rq2_shifts", "fig6_rq3_ope"]
    missing_t = [t for t in tables if not (TABDIR / f"{t}.tex").exists()]
    missing_f = [f for f in figures if not (FIGDIR / f"{f}.png").exists()]
    return [
        Check("report tables", not missing_t,
              f"missing {missing_t}" if missing_t else f"{len(tables)} in {TABDIR.relative_to(REPO)}"),
        Check("figures", not missing_f,
              f"missing {missing_f}" if missing_f else f"{len(figures)} in {FIGDIR.relative_to(REPO)}"),
    ]


def check_onboarding(config=DEFAULT_CONFIG) -> Check:
    cfg = load_config(config)
    name = f"onboarding: {cfg.stem}"
    path = OUT / f"{cfg.stem}.csv"
    meta = OUT / f"{cfg.stem}.meta.json"
    if not path.exists() or not meta.exists():
        return Check(name, False, f"{path.relative_to(REPO)} or its meta not found")
    version = json.loads(meta.read_text()).get("version")
    if version != VERSION:
        return Check(name, False, f"written by {version!r}, current is {VERSION!r}")
    df = pd.read_csv(path)
    keys = {
        "newcomer_name": [R.short_names()[m] for m in cfg.newcomers],
        "policy": [policy_slug(p) for p in cfg.policies],
        "strategy": [s.name for s in cfg.strategies],
        "seed": cfg.seeds,
    }
    problems = _missing_combos(df, keys, "(newcomer, policy, strategy, seed) rows")
    problems += _nan(df, ["regret_all", "share_all", "value_all"])
    n = int(np.prod([len(v) for v in keys.values()]))
    summary = OUT / f"{cfg.stem}_summary.csv"
    if not summary.exists():
        problems.append("report not generated (run onboarding_report.py)")
    return Check(name, not problems, "; ".join(problems) or f"{n} runs")


def check_ablation() -> Check | None:
    if SOURCE != "fixture":
        return None
    scores = RESULTS / "feature_ablation_scores.csv"
    if not scores.exists():
        return Check("feature ablation", False, "feature_ablation_scores.csv not found", warn=True)
    df = pd.read_csv(scores).sort_values(["heldout_reward", "dim"], ascending=[False, True])
    top = df.iloc[0]
    ok = (str(top["backend"]), int(top["dim"])) == (FEATURE_BACKEND, int(DIM))
    return Check("feature ablation", ok,
                 f"winner {top['backend']} d={int(top['dim'])}; frozen {FEATURE_BACKEND} d={DIM}",
                 warn=True)


def main() -> None:
    checks = [check_meta(), check_rq1(), check_rq2(), check_rq3(), *check_outputs(),
              check_onboarding()]
    # The inner-policy ablation is optional; once it has results, hold it to
    # the same standard.
    ablation_cfg = REPO / "configs" / "onboarding_policies.yaml"
    if ablation_cfg.exists() and (OUT / f"{ablation_cfg.stem}.csv").exists():
        checks.append(check_onboarding(ablation_cfg))
    if (ablation := check_ablation()) is not None:
        checks.append(ablation)

    width = max(len(c.name) for c in checks)
    lines = [f"# Coverage check: {SOURCE}", "", "| Check | Status | Detail |", "|---|---|---|"]
    print(f"coverage check, source {SOURCE}")
    for c in checks:
        print(f"  {c.status:4s}  {c.name:<{width}}  {c.detail}")
        lines.append(f"| {c.name} | {c.status} | {c.detail} |")
    (RESULTS / "coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    failed = [c for c in checks if c.status == "FAIL"]
    print(f"\n{'ALL CHECKS PASS' if not failed else f'{len(failed)} CHECK(S) FAILED'}"
          f"  -> {(RESULTS / 'coverage.md').relative_to(REPO)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
