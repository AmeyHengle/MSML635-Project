"""Onboarding study: how should a router bring a newly released model on board?

Each run withholds one model until the arrival round, then lets it join (S1),
and compares strategies for absorbing it. Settings live in a YAML config.

    uv run python experiments/run_onboarding.py                       # configs/onboarding.yaml
    uv run python experiments/run_onboarding.py --config configs/my_sweep.yaml
    uv run python experiments/run_onboarding.py --newcomers yi-34b,gpt-4 --strategies zero,probe-50
    uv run python experiments/run_onboarding.py --jobs 4              # parallel runs
    uv run python experiments/run_onboarding.py --dry-run             # list runs, compute nothing
    RB_SOURCE=fixture uv run python experiments/run_onboarding.py    # 5k subsample

Every (newcomer, policy, strategy, seed) run is cached under a hash of the
settings that affect it, in ``results/<source>/onboarding/cells/``. Change a
strategy and only its runs are recomputed. ``--force`` recomputes everything
selected. The combined table is written to
``results/<source>/onboarding/<config name>.csv``. A run filtered with
``--newcomers``, ``--strategies`` or ``--seeds`` writes ``<config name>.subset.csv``
instead, so it never replaces the full table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from common import (
    DIM,
    FEATURE_BACKEND,
    LAMBDA_REF,
    REPO,
    RESULTS,
    SEEDS,
    SOURCE,
    build_setup,
    cached_cell,
    make_env,
)

from router_bandit.data import registry as R
from router_bandit.envs import ShiftSchedule
from router_bandit.evaluation import run_policy
from router_bandit.onboarding import (
    Knowledge,
    Onboarding,
    ProbeBank,
    Strategy,
    add_captured,
    add_saved,
    expand_grid,
    load_cards,
    newcomer_value,
    onboarding_summary,
    summary_table,
    window_labels,
)
from router_bandit.policies import DiscountedLinUCB, EpsilonGreedy, LinTS, LinUCB

#: Bump when the metrics or the run procedure change; old cells then refuse
#: to load until recomputed.
VERSION = "onboarding-v1"
OUT = RESULTS / "onboarding"
DEFAULT_CONFIG = REPO / "configs" / "onboarding.yaml"

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
POLICY_PARAMS = {
    "linucb": {"alpha": 0.3, "ridge": 1.0},
    "lints": {"v": 0.2, "ridge": 1.0},
    "eps-greedy": {"epsilon": 0.1, "ridge": 1.0},
    "d-linucb": {"alpha": 0.3, "gamma": 0.9995, "ridge": 1.0},
}


@dataclass(frozen=True)
class Config:
    path: Path
    lam: float
    seeds: list[int]
    arrival: float
    horizon: int | None
    windows: list[int]
    bins: int
    newcomers: list[int]
    cards: Path
    policies: list[dict]
    strategies: list[Strategy]

    @property
    def stem(self) -> str:
        return self.path.stem


def _policy_spec(raw: dict) -> dict:
    kind = str(raw.get("kind", "")).strip().lower()
    if kind not in POLICY_PARAMS:
        raise SystemExit(f"policy kind must be one of {sorted(POLICY_PARAMS)}, got {kind!r}")
    unknown = set(raw) - {"kind"} - set(POLICY_PARAMS[kind])
    if unknown:
        raise SystemExit(f"{kind}: unknown parameters {sorted(unknown)}")
    spec = {"kind": kind, **POLICY_PARAMS[kind]}
    spec.update({k: float(v) for k, v in raw.items() if k != "kind"})
    return spec


def _newcomers(value) -> list[int]:
    names = R.short_names()
    if value in (None, "all"):
        return list(range(len(names)))
    if isinstance(value, str):
        value = [v.strip() for v in value.split(",") if v.strip()]
    out = []
    for name in value:
        if name not in names:
            raise SystemExit(f"unknown newcomer {name!r}; choose from {names}")
        out.append(names.index(name))
    return out


def load_config(path: Path) -> Config:
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    arrival = float(doc.get("arrival", 0.5))
    if not 0.0 < arrival < 1.0:
        raise SystemExit(f"arrival must lie in (0, 1), got {arrival}")
    horizon = doc.get("horizon")
    if horizon is not None and int(horizon) < 1:
        raise SystemExit(f"horizon must be positive or null, got {horizon}")
    windows = sorted({int(w) for w in doc.get("windows", [250, 1000, 4000])})
    if any(w < 1 for w in windows):
        raise SystemExit("windows must be positive round counts")
    policies = [_policy_spec(p) for p in doc.get("policies") or [{"kind": "linucb"}]]
    slugs = [policy_slug(p) for p in policies]
    if len(set(slugs)) != len(slugs):
        raise SystemExit(f"duplicate policies: {slugs}")
    try:
        strategies = expand_grid(doc.get("strategies") or [])
    except ValueError as exc:
        raise SystemExit(f"{path}: {exc}") from exc
    if not strategies:
        raise SystemExit(f"{path} lists no strategies")
    return Config(
        path=path,
        lam=float(LAMBDA_REF if doc.get("lambda") is None else doc["lambda"]),
        seeds=[int(s) for s in (SEEDS if doc.get("seeds") is None else doc["seeds"])],
        arrival=arrival,
        horizon=None if horizon is None else int(horizon),
        windows=windows,
        bins=int(doc.get("bins", 20)),
        newcomers=_newcomers(doc.get("newcomers", "all")),
        cards=(REPO / doc.get("cards", "configs/model_cards.yaml")).resolve(),
        policies=policies,
        strategies=strategies,
    )


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def policy_slug(spec: dict) -> str:
    params = ",".join(f"{k}={spec[k]:g}" for k in sorted(spec) if k != "kind")
    return f"{spec['kind']}({params})"


def build_policy(spec: dict, n_arms: int, dim: int, seed: int):
    kind, ridge = spec["kind"], spec["ridge"]
    if kind == "linucb":
        return LinUCB(n_arms, dim, alpha=spec["alpha"], ridge=ridge, seed=seed)
    if kind == "lints":
        return LinTS(n_arms, dim, v=spec["v"], ridge=ridge, seed=seed)
    if kind == "eps-greedy":
        return EpsilonGreedy(n_arms, dim, epsilon=spec["epsilon"], ridge=ridge, seed=seed)
    return DiscountedLinUCB(
        n_arms, dim, alpha=spec["alpha"], gamma=spec["gamma"], ridge=ridge, seed=seed
    )


def build_knowledge(setup, features: np.ndarray, lam: float, cards) -> Knowledge:
    """Everything the router knows besides bandit feedback, from the calibration split."""
    cal = setup.splits.calibration
    X = features[cal]
    if not np.allclose(X[:, -1], 1.0):
        raise SystemExit("expected the intercept in the last context column")
    data = setup.data
    quality = np.asarray(data.quality[cal], dtype=np.float64)
    gram = X.T @ X
    theta_cal = np.linalg.solve(gram + np.eye(X.shape[1]), X.T @ quality).T
    bank = ProbeBank(
        contexts=X,
        quality=quality,
        cost_norm=data.cost_norm[cal],
        dollars=data.cost[cal],
        families=data.meta["family"].to_numpy()[cal],
        lam=lam,
    )
    return Knowledge(
        lam=lam,
        price=np.asarray(data.cost_norm[cal].mean(0), dtype=np.float64),
        moment=gram / len(cal),
        cards=cards,
        probes=bank,
        theta_calibration=theta_cal,
        bias_index=-1,
    )


def arrival_round(cfg: Config, n_stream: int) -> tuple[int, int]:
    # Floor, so arrival 0.5 lands on the same round as RQ2 (n_rounds // 2).
    t0 = int(cfg.arrival * n_stream)
    n_rounds = n_stream if cfg.horizon is None else min(n_stream, t0 + cfg.horizon)
    if not 0 < t0 < n_rounds:
        raise SystemExit(f"arrival round {t0} leaves no rounds before or after it")
    return t0, n_rounds


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+=,()-]", "_", text)


def cell_key(cfg: Config, setup_sig: dict, newcomer: int, pspec: dict, strategy: Strategy,
             seed: int, cards_hash: str) -> str:
    payload = {
        "version": VERSION, "setup": setup_sig, "lam": cfg.lam, "arrival": cfg.arrival,
        "horizon": cfg.horizon, "windows": cfg.windows, "bins": cfg.bins,
        "newcomer": R.MODELS[newcomer], "policy": pspec, "strategy": strategy.spec(),
        "seed": seed,
    }
    if strategy.prior == "attributes":
        payload["cards"] = cards_hash
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:10]
    short = R.short_names()[newcomer]
    return f"{_slug(short)}/{_slug(policy_slug(pspec))}/{_slug(strategy.name)}__s{seed}__{digest}"


# --------------------------------------------------------------------------- #
# One run
# --------------------------------------------------------------------------- #
def run_one(state: dict, newcomer: int, pspec: dict, strategy: Strategy, seed: int) -> pd.DataFrame:
    setup, cfg, knowledge = state["setup"], state["cfg"], state["knowledge"]
    t0, n_rounds = arrival_round(cfg, len(setup.splits.stream))
    schedule = ShiftSchedule(new_arms={newcomer: t0})
    env, stream = make_env(setup, cfg.lam, seed, schedule, n_rounds=n_rounds)

    inner = build_policy(pspec, setup.n_arms, stream.dim, seed)
    policy = Onboarding(inner, strategy, knowledge, seed=seed)
    res = run_policy(env, policy)
    arrival = policy.arrivals.get(newcomer)
    if arrival is None or arrival.round != t0:
        raise RuntimeError(f"newcomer {newcomer} did not arrive at round {t0}")

    rewards = stream.quality_matrix() - cfg.lam * stream.cost_matrix()
    prior_rmse = prior_bias = np.nan
    if arrival.prior is not None:
        held = setup.splits.heldout
        X_held = stream.feature_matrix()[held]
        truth = setup.data.quality[held, newcomer] - cfg.lam * setup.data.cost_norm[held, newcomer]
        err = arrival.prior.predict(X_held) - truth
        prior_rmse, prior_bias = float(np.sqrt(np.mean(err**2))), float(err.mean())

    spec = strategy.spec()
    row = {
        "newcomer": newcomer,
        "newcomer_name": R.short_names()[newcomer],
        "policy": policy_slug(pspec),
        "strategy": strategy.name,
        "seed": seed,
        "lam": cfg.lam,
        "t0": t0,
        "n_rounds": n_rounds,
        "prior": spec["prior"],
        "attributes": "+".join(spec["attributes"]) if spec["prior"] == "attributes" else "",
        "strength": spec["strength"],
        "source": spec["source"],
        "probes": spec["probes"],
        "probe_budget": spec["probe_budget"],
        "forced": spec["forced"],
        "ignore": spec["ignore"],
        "n_probes": arrival.n_probes,
        "probe_cost": arrival.probe_cost,
        "probe_dollars": arrival.probe_dollars,
        "prior_rmse": prior_rmse,
        "prior_bias": prior_bias,
        **onboarding_summary(res, newcomer, t0, cfg.windows, bins=cfg.bins),
        **newcomer_value(rewards, newcomer, t0, cfg.windows),
    }
    return pd.DataFrame([row])


# --------------------------------------------------------------------------- #
# Process-level state, so workers build the data once
# --------------------------------------------------------------------------- #
_STATE: dict | None = None


def get_state(config_path: str) -> dict:
    global _STATE
    if _STATE is None or _STATE["config_path"] != config_path:
        cfg = load_config(Path(config_path))
        setup = build_setup(seed=0)
        n_stream = len(setup.splits.stream)
        # Same feature space the policies see, intercept included.
        features = np.hstack([setup.features, np.ones((setup.data.n_queries, 1))])
        cards = load_cards(cfg.cards, R.MODELS)
        _STATE = {
            "config_path": config_path,
            "cfg": cfg,
            "setup": setup,
            "knowledge": build_knowledge(setup, features, cfg.lam, cards),
            "setup_sig": {
                "source": SOURCE, "n_queries": int(setup.data.n_queries),
                "n_stream": n_stream, "features": FEATURE_BACKEND, "dim": DIM,
            },
            "cards_hash": hashlib.sha1(cfg.cards.read_bytes()).hexdigest()[:10],
        }
    return _STATE


def run_task(config_path: str, newcomer: int, p_idx: int, s_idx: int, seed: int,
             force: bool) -> pd.DataFrame:
    state = get_state(config_path)
    cfg = state["cfg"]
    pspec, strategy = cfg.policies[p_idx], cfg.strategies[s_idx]
    key = cell_key(cfg, state["setup_sig"], newcomer, pspec, strategy, seed, state["cards_hash"])
    return cached_cell(
        "cells", key, lambda: run_one(state, newcomer, pspec, strategy, seed),
        force=force, cells_dir=OUT, stamp=VERSION, quiet=True,
    )


# --------------------------------------------------------------------------- #
def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML study config")
    ap.add_argument("--newcomers", help="comma-separated short names (default: config)")
    ap.add_argument("--strategies", help="comma-separated strategy names (default: all)")
    ap.add_argument("--seeds", help="comma-separated seeds (default: config)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--force", action="store_true", help="recompute selected runs")
    ap.add_argument("--dry-run", action="store_true", help="list the runs and stop")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    config_path = str(Path(args.config).resolve())
    cfg = load_config(Path(config_path))

    newcomers = _newcomers(args.newcomers) if args.newcomers else cfg.newcomers
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg.seeds
    names = [s.name for s in cfg.strategies]
    if args.strategies:
        wanted = [s.strip() for s in args.strategies.split(",") if s.strip()]
        unknown = sorted(set(wanted) - set(names))
        if unknown:
            raise SystemExit(f"unknown strategies {unknown}; this config has {names}")
        s_idx = [names.index(n) for n in wanted]
    else:
        s_idx = list(range(len(names)))

    tasks = [
        (config_path, m, p, s, seed, args.force)
        for m in newcomers
        for p in range(len(cfg.policies))
        for s in s_idx
        for seed in seeds
    ]
    print(f"source: {SOURCE}  ->  {OUT}", flush=True)
    print(f"config: {cfg.path.name}: {len(newcomers)} newcomers x {len(cfg.policies)} policies x "
          f"{len(s_idx)} strategies x {len(seeds)} seeds = {len(tasks)} runs", flush=True)
    print("strategies: " + ", ".join(names[i] for i in s_idx), flush=True)
    if args.dry_run:
        return

    start = time.time()
    frames: list[pd.DataFrame] = []
    if args.jobs <= 1:
        get_state(config_path)
        for i, task in enumerate(tasks, 1):
            frames.append(run_task(*task))
            _progress(i, len(tasks), start)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_task, *task) for task in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                frames.append(fut.result())
                _progress(i, len(tasks), start)

    df = pd.concat(frames, ignore_index=True)
    order = {n: i for i, n in enumerate(names)}
    df = df.sort_values(
        ["newcomer", "policy", "strategy", "seed"],
        key=lambda s: s.map(order) if s.name == "strategy" else s,
    ).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # A filtered run must not overwrite the study table the report reads.
    filtered = bool(args.newcomers or args.strategies or args.seeds)
    name = f"{cfg.stem}.subset" if filtered else cfg.stem
    path = OUT / f"{name}.csv"
    df.to_csv(path, index=False)
    (OUT / f"{name}.meta.json").write_text(json.dumps({
        "version": VERSION,
        "config": str(cfg.path.relative_to(REPO)) if cfg.path.is_relative_to(REPO) else str(cfg.path),
        "config_text": cfg.path.read_text(encoding="utf-8"),
        "source": SOURCE,
        "filters": {"newcomers": args.newcomers, "strategies": args.strategies,
                    "seeds": args.seeds},
        "rows": len(df),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }, indent=2))
    print(f"wrote {path.relative_to(REPO)} ({len(df)} rows) in {time.time() - start:.0f}s")
    _quick_summary(df, names)


def _progress(i: int, n: int, start: float) -> None:
    if i == n or i % max(1, n // 20) == 0:
        rate = (time.time() - start) / i
        print(f"  {i}/{n} runs  ({rate:.1f}s/run, ~{rate * (n - i) / 60:.1f} min left)",
              flush=True)


def _quick_summary(df: pd.DataFrame, order: list[str]) -> None:
    """Regret saved against 'zero' and captured share over the whole post-arrival segment."""
    if not {"ignore", "informed", "zero"} <= set(df["strategy"]):
        print("(run 'ignore', 'zero' and 'informed' too for the summary)")
        return
    windows = window_labels([])
    table = summary_table(add_saved(add_captured(df, windows), windows), "all", order=order)
    cols = ["policy", "strategy", "saved_net_total", "wins", "losses", "captured_pooled",
            "captured_net_pooled", "share", "oracle_share", "never_pulled", "probe_cost"]
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(table[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
