"""Cited baselines: ParetoBandit (released package) and RouteLLM's BERT router.

    uv run --with paretobandit python experiments/run_cited.py pareto --jobs 6
    uv run --with torch --with transformers --with sentencepiece --with protobuf \
        python experiments/run_cited.py routellm --jobs 6

Both read the active source (``RB_SOURCE``, default ``full``), reuse the main
study's split, features, streams and shift schedules, and write to
``results/<source>/cited/``. The main pipeline and its results are untouched.

ParetoBandit
    The package's own bandit (``pareto_bandit.policy.DisjointLinUCBPolicy``)
    in both configurations the package publishes, untuned by us:
    warm start (alpha 0.01, forgetting 0.997, priors worth 1163.9 samples, built
    from the calibration split exactly as ``generate_warmup_priors`` and
    ``BanditRouter._load_warmup_priors`` do, then ``calibrate_priors``) and
    tabula rasa (alpha 0.05, forgetting 0.997, no priors). Features are whitened
    as in the package. It learns quality and subtracts lambda times the list
    price at selection (Eq. 4); a model that appears mid-stream is registered
    with ``add_arm``. Runs RQ1 at lambda 10, every RQ2 scenario, and every model
    as a mid-stream newcomer (RQ4). A LinUCB cell checks that the newcomer
    streams replay the onboarding study's exactly.

RouteLLM
    The pretrained ``routellm/bert_gpt4_augmented`` router on its own two-model
    setting, GPT-4 versus Mixtral-8x7B. Reports RouteLLM's threshold-free view
    (PGR against the share of GPT-4 calls, APGR, calls needed for 50%/80% PGR)
    and a lambda sweep where RouteLLM's threshold and the supervised router are
    fit on the calibration split and our bandits are restricted to the same two
    models. Everything is scored on the held-out split.

Every unit of work is cached under ``cited/cells``; rerunning resumes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_all
from common import (
    LAMBDA_REF,
    RESULTS,
    SEEDS,
    build_policies,
    build_setup,
    make_env,
    make_heldout_env,
)

from router_bandit.baselines import SupervisedRouter
from router_bandit.envs import ShiftSchedule
from router_bandit.envs.bandit_env import BanditEnv
from router_bandit.evaluation.runner import run_policy
from router_bandit.onboarding.metrics import onboarding_summary
from router_bandit.policies.base import Policy

OUT = RESULTS / "cited"
CELLS = OUT / "cells"
WEAK_MODEL = "mistralai/mixtral-8x7b-chat"
STRONG_MODEL = "gpt-4-1106-preview"
CHECKPOINT = "routellm/bert_gpt4_augmented"


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# ParetoBandit
# --------------------------------------------------------------------------- #
# The two configurations the package publishes (pareto_bandit.config), as is.
PARETO_VARIANTS = {
    # BEST_K3_HPARAMS: warm-start priors with n_eff 1163.9
    "ParetoBandit": {"alpha": 0.01, "forgetting": 0.997, "n_eff": 1163.9},
    # BEST_K3_TABULA_RASA_HPARAMS: cold start, no priors
    "ParetoBandit-cold": {"alpha": 0.05, "forgetting": 0.997, "n_eff": None},
}
WINDOWS = [250, 1000, 4000]  # the onboarding study's windows


class ParetoBanditPolicy(Policy):
    """ParetoBandit's core bandit behind our ``Policy`` interface.

    Mirrors ``BanditRouter``: whitened features plus bias, priors loaded as in
    ``_load_warmup_priors`` followed by ``calibrate_priors``, the list-price
    penalty of Eq. 4 at selection, quality as the learning target, and
    ``add_arm`` (a "balanced" registration: A = I, b = 0) for a model that
    appears mid-stream.
    """

    def __init__(self, name: str, env: BanditEnv, kit: dict, *, seed: int,
                 alpha: float, forgetting: float, n_eff: float | None, ridge: float = 1.0):
        self.name, self.seed = name, seed
        self.alpha, self.forgetting, self.n_eff, self.ridge = alpha, forgetting, n_eff, ridge
        self.lam = float(env.lam)
        self.scale, self.list_price = kit["scale"], kit["list_price"]
        self.prior = kit["prior"] if n_eff is not None else None
        self._env = env
        self.reset()

    def bind(self, env: BanditEnv) -> None:
        """Switch to another environment (the held-out replay) without forgetting."""
        self._env = env

    def reset(self) -> None:
        from pareto_bandit.policy import DisjointLinUCBPolicy, calibrate_priors

        dim = self.scale.size
        self.bandit = DisjointLinUCBPolicy(
            [], dim=dim, alpha=self.alpha, init_lambda=self.ridge,
            forgetting_factor=self.forgetting, seed=self.seed,
        )
        if self.prior is None:
            return
        # Offline priors only for models that exist at the start; a later
        # arrival has no offline data and registers cold.
        A0, B0, theta0 = self.prior
        k = self.n_eff / A0[-1, -1]
        for a in self._env.available_actions(0):
            m = str(int(a))
            self.bandit.add_arm(m)
            self.bandit.A[m] = A0 * k + self.ridge * np.eye(dim)
            self.bandit.b[m] = B0[a] * k + self.ridge * theta0[a]
        self.bandit.refresh_inverse_cache()
        calibrate_priors(self.bandit, target_max_pred=0.9)
        self.bandit.refresh_inverse_cache()

    def select(self, t: int, context: np.ndarray, available: np.ndarray) -> tuple[int, float]:
        names = [str(int(a)) for a in available]
        for m in names:
            if m not in self.bandit.A:
                self.bandit.add_arm(m)
        prices = self._env._costs.apply(t, self.list_price)  # follows an S2 price change
        penalty = {str(int(a)): self.lam * float(prices[a]) for a in available}
        chosen, _ = self.bandit.select_arm(context * self.scale, candidates=names, cost_penalties=penalty)
        return int(chosen), 1.0

    def update(self, t: int, context: np.ndarray, action: int, reward: float) -> None:
        # Learn quality: add back the bill, which is known once the call returns.
        quality = float(reward) + self.lam * float(self._env._effective_cost(t)[action])
        m = str(int(action))
        self.bandit.mark_selected(m)
        self.bandit.update(m, context * self.scale, min(max(quality, 0.0), 1.0), advance_time=False)


def pareto_kit(setup) -> dict:
    """Whitening, list prices and warm-up priors, all from the calibration split."""
    F = make_env(setup, LAMBDA_REF, 0)[1].feature_matrix()
    cal = setup.splits.calibration
    X = F[cal]
    sd = X[:, :-1].std(0)
    scale = np.append(1.0 / np.maximum(sd, 1e-12), 1.0)  # whiten, keep the bias at 1
    Xw = X * scale
    # generate_warmup_priors: A = I + sum x x^T, b = sum q x (the plasticity factor cancels below)
    A0 = np.eye(Xw.shape[1]) + Xw.T @ Xw
    B0 = (setup.data.quality[cal].T @ Xw)  # (arms, dim)
    theta0 = np.linalg.solve(A0, B0.T).T
    return {"scale": scale, "list_price": setup.data.cost_norm[cal].mean(0), "prior": (A0, B0, theta0)}


# Worker state: each process builds the setup once.
_STATE: dict = {}


def state() -> dict:
    if not _STATE:
        setup = build_setup()
        probe_env, probe_stream = make_env(setup, LAMBDA_REF, 0)
        t0 = probe_env.n_rounds // 2
        shocked, price, degrade = run_all.frozen_router_shocks(setup, probe_stream, t0)
        _STATE.update(setup=setup, kit=pareto_kit(setup), t0=t0,
                      schedules=run_all.shift_schedules(setup, t0, shocked_arm=shocked,
                                                        price=price, degrade=degrade))
    return _STATE


def pareto_cell(kind: str, variant: str, seed: int, key) -> pd.DataFrame:
    st = state()
    setup, kit, t0 = st["setup"], st["kit"], st["t0"]
    hp = PARETO_VARIANTS.get(variant, {})

    def policy(env):
        return ParetoBanditPolicy(variant, env, kit, seed=seed, **hp)

    if kind == "rq1":
        env, stream = make_env(setup, LAMBDA_REF, seed)
        held_env, held_stream = make_heldout_env(setup, LAMBDA_REF, seed)
        weak, strong = run_all.pool_reference_arms(setup.data.cost.mean(0), setup.data.quality.mean(0))
        q_held = held_stream.quality_matrix()
        pol = policy(env)
        res = run_policy(env, pol)
        pol.bind(held_env)
        held = run_policy(held_env, pol, reset=False, update=False)
        row = run_all._rq1_row(setup, stream, held_stream, LAMBDA_REF, seed, res, held,
                               float(q_held[:, weak].mean()), float(q_held[:, strong].mean()),
                               frontier=False)
        return pd.DataFrame([row])

    if kind == "rq2":
        spec = st["schedules"][key]
        env, stream = make_env(setup, LAMBDA_REF, seed, spec.schedule)
        oracle_flip = run_all.flip_rate(setup.data.oracle(LAMBDA_REF)[stream.order],
                                        env.truth.oracle_actions(), t0)
        res = run_policy(env, policy(env))
        rec = run_all.recovery_time(res.rewards, t0)
        return pd.DataFrame([{
            "policy": variant, "scenario": key, "seed": seed, "t0": t0, **res.summary(),
            "pre_reward": float(res.rewards[:t0].mean()),
            "post_reward": float(res.rewards[t0:].mean()),
            "post_regret": float(res.instant_regret[t0:].sum()),
            "departed_at": np.nan if rec.departed_at is None else rec.departed_at,
            "rounds_to_recover": np.nan if rec.rounds_to_recover is None else rec.rounds_to_recover,
            **run_all._shock_columns(res.actions, t0, oracle_flip, spec),
        }])

    if kind == "onb":  # model ``key`` arrives at the midpoint, as in the onboarding study
        env, _ = make_env(setup, LAMBDA_REF, seed, ShiftSchedule(new_arms={key: t0}))
        if variant == "LinUCB-check":
            stream = make_env(setup, LAMBDA_REF, seed, ShiftSchedule(new_arms={key: t0}))[1]
            pol = next(p for p in build_policies(setup, stream, env, LAMBDA_REF, seed, which="bandits")
                       if p.name.startswith("LinUCB"))
        else:
            pol = policy(env)
        res = run_policy(env, pol)
        return pd.DataFrame([{
            "policy": variant, "newcomer": key, "newcomer_name": setup.data.models[key].split("/")[-1],
            "seed": seed, "t0": t0, "regret_all": float(res.instant_regret[t0:].sum()),
            **onboarding_summary(res, key, t0, WINDOWS, bins=20),
        }])
    raise ValueError(kind)


def _cell_name(kind, variant, seed, key) -> str:
    tag = "" if key is None else f"_{key}"
    return f"pareto_{kind}_{variant}{tag}_seed={seed}"


def _run_cell(task) -> pd.DataFrame:
    """Worker entry point: compute one cell and cache it."""
    path = CELLS / f"{_cell_name(*task)}.csv"
    if path.exists():
        return pd.read_csv(path)
    df = pareto_cell(*task)
    tmp = path.with_suffix(f".{np.random.randint(1 << 30)}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return df


def run_pareto(args) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    st = state()
    setup = st["setup"]
    variants = [v for v in PARETO_VARIANTS if v in args.variants]
    tasks = []
    for v in variants:
        tasks += [("rq1", v, s, None) for s in SEEDS]
        tasks += [("rq2", v, s, name) for name in st["schedules"] for s in SEEDS]
        tasks += [("onb", v, s, a) for a in range(setup.n_arms) for s in SEEDS]
    tasks.append(("onb", "LinUCB-check", SEEDS[0], 4))  # replays the onboarding study's stream
    todo = [t for t in tasks if not (CELLS / f"{_cell_name(*t)}.csv").exists()]
    CELLS.mkdir(parents=True, exist_ok=True)
    say(f"ParetoBandit: {len(tasks)} cells, {len(todo)} to run, {args.jobs} worker(s)")

    start = time.time()
    if args.jobs <= 1 or not todo:
        for i, t in enumerate(todo, 1):
            _run_cell(t)
            if i % 10 == 0 or i == len(todo):
                say(f"  {i}/{len(todo)} cells ({time.time() - start:.0f}s)")
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(_run_cell, t) for t in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                fut.result()
                if i % 10 == 0 or i == len(todo):
                    eta = (time.time() - start) / i * (len(todo) - i)
                    say(f"  {i}/{len(todo)} cells ({time.time() - start:.0f}s, ~{eta:.0f}s left)")

    frames = {k: [] for k in ("rq1", "rq2", "onb")}
    for t in tasks:
        frames[t[0]].append(pd.read_csv(CELLS / f"{_cell_name(*t)}.csv"))
    rq1, rq2, onb = (pd.concat(frames[k], ignore_index=True) for k in ("rq1", "rq2", "onb"))
    rq1.to_csv(OUT / "pareto_rq1.csv", index=False)
    rq2.to_csv(OUT / "pareto_rq2.csv", index=False)
    onb.to_csv(OUT / "pareto_onboarding.csv", index=False)
    summarize_pareto(rq1, rq2, onb)


def summarize_pareto(rq1, rq2, onb) -> None:
    main = pd.read_csv(RESULTS / "rq1.csv")
    main = main[np.isclose(main.lam, LAMBDA_REF)]
    sup = main[main.policy.str.startswith("Supervised")].heldout_reward.mean()
    say("RQ1 at lambda 10 (5 seeds): held-out reward, % of supervised, stream regret")
    ref = main[main.policy.str.match(r"^(LinUCB|LinTS|D-LinUCB|PILOT|Supervised)")]
    for name, g in [*rq1.groupby("policy"), *ref.groupby("policy")]:
        say(f"  {name:28s} {g.heldout_reward.mean():.4f}  {100 * g.heldout_reward.mean() / sup:5.1f}%"
            f"  {g.total_regret.mean():9,.0f}")
    say("RQ2 extra post-shift regret vs the same policy's stationary run (mean +- sd over seeds)")
    for (pol, name), g in rq2[rq2.scenario != "S0-stationary"].groupby(["policy", "scenario"]):
        base = rq2[(rq2.policy == pol) & (rq2.scenario == "S0-stationary")].set_index("seed").post_regret
        extra = g.set_index("seed").post_regret - base
        say(f"  {pol:18s} {name:20s} {extra.mean():8,.0f} +- {extra.std():6,.0f}")
    chk = onb[onb.policy == "LinUCB-check"]
    ref_path = RESULTS / "onboarding" / "onboarding.csv"
    if len(chk) and ref_path.exists():
        r = pd.read_csv(ref_path)
        r = r[(r.strategy == "zero") & (r.newcomer == 4) & (r.seed == SEEDS[0]) & r.policy.str.startswith("linucb")]
        if len(r):
            same = np.isclose(chk.regret_all.iloc[0], r.regret_all.iloc[0])
            say(f"stream check vs onboarding study: {chk.regret_all.iloc[0]:.3f} vs "
                f"{r.regret_all.iloc[0]:.3f} -> {'MATCH' if same else 'MISMATCH'}")
    say("onboarding: newcomer share of post-arrival traffic (oracle share), first pull")
    for pol, g in onb[onb.policy != "LinUCB-check"].groupby("policy"):
        say(f"  {pol:18s} share {100 * g.share_all.mean():5.1f}% (oracle {100 * g.oracle_share_all.mean():5.1f}%)"
            f"  median first pull {g.first_pull.median():.0f}  post regret {g.regret_all.mean():,.0f}")


# --------------------------------------------------------------------------- #
# RouteLLM
# --------------------------------------------------------------------------- #
def strong_win_rates(prompts: list[str], checkpoint: str, batch_size: int) -> np.ndarray:
    """RouteLLM's BERTRouter.calculate_strong_win_rate, batched: 1 - P(tie or weak wins)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    say(f"loading {checkpoint} on {device}")
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=3).to(device).eval()
    order = np.argsort([len(p) for p in prompts])  # similar lengths per batch: less padding
    out = np.empty(len(prompts))
    t = time.time()
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=512).to(device)
        with torch.no_grad():
            logits = model(**enc).logits.float().cpu().numpy()
        z = np.exp(logits - logits.max(1, keepdims=True))
        p = z / z.sum(1, keepdims=True)
        out[idx] = 1.0 - p[:, -2:].sum(1)
        if (i // batch_size) % 20 == 0:
            say(f"  scored {min(i + batch_size, len(order)):,}/{len(order):,} prompts ({time.time() - t:.0f}s)")
    return out


def two_model_schedule(n_arms: int, keep: tuple[int, int]) -> ShiftSchedule:
    """Every other model never becomes available."""
    return ShiftSchedule(new_arms={a: 10**9 for a in range(n_arms) if a not in keep})


# Lambda sweep for the two-model comparison: at lambda 10 GPT-4 is almost never
# worth its price, so a single operating point says little.
TWO_MODEL_LAMBDAS = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0]
TWO_MODEL_BANDITS = ("LinUCB", "LinTS", "D-LinUCB")


def two_model_cell(lam: float, seed: int) -> pd.DataFrame:
    """Our bandits on GPT-4 vs Mixtral only: learn on the stream, frozen replay on held-out."""
    setup = state()["setup"]
    models = list(setup.data.models)
    pair = (models.index(WEAK_MODEL), models.index(STRONG_MODEL))
    sched = two_model_schedule(setup.n_arms, pair)
    env, stream = make_env(setup, lam, seed, sched)
    h_stream = make_heldout_env(setup, lam, seed)[1]
    h_env = BanditEnv(h_stream, lam=lam, schedule=sched, seed=seed)
    rows_q = h_stream.order  # the held-out replay is shuffled; order maps rounds to queries
    R, Q = setup.data.rewards(lam), setup.data.quality
    out = []
    for policy in build_policies(setup, stream, env, lam, seed, which="bandits"):
        base = policy.name.split("(")[0]
        if base not in TWO_MODEL_BANDITS:
            continue
        run_policy(env, policy)
        arms = run_policy(h_env, policy, reset=False, update=False).actions
        out.append({"policy": f"{base} (two models)", "lam": lam, "seed": seed,
                    "reward": float(R[rows_q, arms].mean()), "quality": float(Q[rows_q, arms].mean()),
                    "dollar_cost": float(setup.data.cost[rows_q, arms].mean()),
                    "gpt4_share": float((arms == pair[1]).mean())})
    return pd.DataFrame(out)


def pgr_curve(score: np.ndarray, q_weak: np.ndarray, q_strong: np.ndarray, n: int = 101):
    """Send the top fraction of queries by ``score`` to the strong model; PGR per fraction."""
    Qw, Qs = q_weak.mean(), q_strong.mean()
    order = np.argsort(-score, kind="stable")
    gain = np.concatenate([[0.0], np.cumsum((q_strong - q_weak)[order])])
    fracs = np.linspace(0, 1, n)
    k = np.round(fracs * score.size).astype(int)
    return fracs, (gain[k] / score.size) / (Qs - Qw)


def calls_for(fracs: np.ndarray, pgr: np.ndarray, target: float) -> float:
    """RouteLLM's CPT(x): the smallest share of GPT-4 calls that reaches PGR ``target``."""
    hit = np.flatnonzero(pgr >= target)
    return float(fracs[hit[0]]) if hit.size else np.nan


def run_routellm(args) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    setup = state()["setup"]
    models = list(setup.data.models)
    weak, strong = models.index(WEAK_MODEL), models.index(STRONG_MODEL)
    pair = np.array([weak, strong])
    cal, held = setup.splits.calibration, setup.splits.heldout

    # 1. RouteLLM's strong-win probability for every calibration and held-out prompt.
    path = OUT / "routellm_scores.csv"
    if path.exists() and (args.fake_scores or not pd.read_csv(path, nrows=1).fake.iloc[0]):
        scores = pd.read_csv(path)
    else:
        idx = np.concatenate([cal, held])
        prompts = setup.data.meta["prompt"].iloc[idx].astype(str).tolist()
        if args.fake_scores:  # pipeline test without torch: random scores, clearly labelled
            win = np.random.default_rng(0).uniform(size=len(prompts))
            say("FAKE scores (pipeline test only)")
        else:
            win = strong_win_rates(prompts, args.checkpoint, args.batch_size)
        scores = pd.DataFrame({"query": idx, "strong_win_rate": win, "fake": bool(args.fake_scores)})
        scores.to_csv(path, index=False)
    win = pd.Series(scores.strong_win_rate.values, index=scores["query"].values)
    p_cal, p_held = win.loc[cal].values, win.loc[held].values

    # 2. Our bandits on the same two models, one cell per (lambda, seed), in parallel.
    tasks = [(lam, s) for lam in TWO_MODEL_LAMBDAS for s in SEEDS]
    todo = [t for t in tasks if not (CELLS / f"two_model_lam={t[0]:g}_seed={t[1]}.csv").exists()]
    CELLS.mkdir(parents=True, exist_ok=True)
    say(f"two-model bandits: {len(tasks)} cells, {len(todo)} to run, {args.jobs} worker(s)")
    start = time.time()
    if args.jobs <= 1:
        for t in todo:
            _run_two(t)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for i, fut in enumerate(as_completed([pool.submit(_run_two, t) for t in todo]), 1):
                fut.result()
                if i % 10 == 0 or i == len(todo):
                    say(f"  {i}/{len(todo)} cells ({time.time() - start:.0f}s)")
    bandits = pd.concat([pd.read_csv(CELLS / f"two_model_lam={lam:g}_seed={s}.csv") for lam, s in tasks],
                        ignore_index=True)

    # 3. Every router at every lambda, scored on the held-out split.
    Q, C = setup.data.quality, setup.data.cost
    _, held_stream = make_heldout_env(setup, LAMBDA_REF, 0)
    X = held_stream.feature_matrix()
    rows = []
    for lam in TWO_MODEL_LAMBDAS:
        R = setup.data.rewards(lam)

        def score(name, arms, lam=lam, R=R):
            r = np.arange(held.size)
            return {"policy": name, "lam": lam, "seed": np.nan,
                    "reward": R[held][r, arms].mean(), "quality": Q[held][r, arms].mean(),
                    "dollar_cost": C[held][r, arms].mean(), "gpt4_share": float((arms == strong).mean())}

        taus = np.unique(np.quantile(p_cal, np.linspace(0, 1, 401)))
        tau = taus[int(np.argmax([np.where(p_cal >= t, R[cal, strong], R[cal, weak]).mean() for t in taus]))]
        sup = SupervisedRouter().fit(X[cal], R[cal][:, pair])
        rows += [
            score("Always Mixtral", np.full(held.size, weak)),
            score("Always GPT-4", np.full(held.size, strong)),
            score("Oracle (two models)", pair[np.argmax(R[held][:, pair], axis=1)]),
            score("Supervised (two models)", pair[np.argmax(sup.predict_rewards(X[held]), axis=1)]),
            {**score("RouteLLM BERT", np.where(p_held >= tau, strong, weak)), "threshold": tau},
        ]
    runs = pd.concat([pd.DataFrame(rows), bandits], ignore_index=True)
    runs.to_csv(OUT / "routellm_runs.csv", index=False)
    by = runs.groupby(["lam", "policy"], sort=False)[["reward", "quality", "dollar_cost", "gpt4_share"]].mean()
    oracle = by.xs("Oracle (two models)", level="policy").reward
    single = np.maximum(by.xs("Always Mixtral", level="policy").reward, by.xs("Always GPT-4", level="policy").reward)
    lam_idx = by.index.get_level_values("lam")
    # Share of the gap between the better single model and the oracle that a router closes.
    by["gap_closed"] = (by.reward - single.loc[lam_idx].values) / (oracle.loc[lam_idx].values - single.loc[lam_idx].values)
    by.to_csv(OUT / "routellm_lambda.csv")

    # 4. RouteLLM's own threshold-free view: PGR against the share of GPT-4 calls.
    q_w, q_s = Q[held, weak], Q[held, strong]
    sup_q = SupervisedRouter().fit(X[cal], Q[cal][:, pair]).predict_rewards(X[held])
    curves, stats = [], []
    for name, sc in [("RouteLLM BERT", p_held), ("Supervised (two models)", sup_q[:, 1] - sup_q[:, 0]),
                     ("Oracle ranking", q_s - q_w)]:
        f, pgr = pgr_curve(sc, q_w, q_s)
        curves.append(pd.DataFrame({"policy": name, "gpt4_share": f, "pgr": pgr}))
        stats.append({"policy": name, "apgr": float(np.trapz(pgr, f) if not hasattr(np, 'trapezoid') else np.trapezoid(pgr, f)),
                      "cpt50": calls_for(f, pgr, 0.5), "cpt80": calls_for(f, pgr, 0.8)})
    stats.append({"policy": "Random", "apgr": 0.5, "cpt50": 0.5, "cpt80": 0.8})
    pd.concat(curves, ignore_index=True).to_csv(OUT / "routellm_curve.csv", index=False)
    stats = pd.DataFrame(stats)
    stats.to_csv(OUT / "routellm_apgr.csv", index=False)

    fake = " [FAKE SCORES]" if bool(scores.fake.iloc[0]) else ""
    say(f"RouteLLM vs Mixtral/GPT-4 on held-out{fake}: APGR and calls to GPT-4 for 50% / 80% PGR")
    print(stats.round(3).to_string(index=False))
    say("share of the gap to the two-model oracle closed, by lambda (1 = oracle, 0 = the better single model, < 0 = worse than it)")
    print(by.gap_closed.unstack("lam").round(3).to_string())
    print(by.gpt4_share.unstack("lam").round(3).add_prefix("gpt4 share @").to_string())


def _run_two(task) -> None:
    lam, seed = task
    path = CELLS / f"two_model_lam={lam:g}_seed={seed}.csv"
    if path.exists():
        return
    df = two_model_cell(lam, seed)
    tmp = path.with_suffix(f".{np.random.randint(1 << 30)}.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["pareto", "routellm", "all"])
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fake-scores", action="store_true", help="RouteLLM pipeline test without the model")
    ap.add_argument("--jobs", type=int, default=4, help="worker processes for ParetoBandit (default 4)")
    ap.add_argument("--variants", nargs="+", default=list(PARETO_VARIANTS), choices=list(PARETO_VARIANTS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    say(f"source {RESULTS.name}: building setup")
    if args.what in ("pareto", "all"):
        run_pareto(args)
    if args.what in ("routellm", "all"):
        run_routellm(args)
    say(f"done; results in {OUT.relative_to(RESULTS.parent.parent)}")


if __name__ == "__main__":
    main()
