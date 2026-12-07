"""Onboarding study: priors, probes, strategies, the wrapper policy and its metrics.

Policy-level checks run on :class:`~router_bandit.data.synthetic.SyntheticStream`
with one arm withheld until mid-stream, so they need no RouterBench file.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from router_bandit.data import MODELS, SyntheticStream
from router_bandit.envs import BanditEnv, ShiftSchedule
from router_bandit.evaluation import RunResult, run_policy
from router_bandit.onboarding import (
    GaussianPrior,
    Knowledge,
    ModelCard,
    Onboarding,
    ProbeBank,
    Strategy,
    add_captured,
    add_saved,
    attribute_matrix,
    attribute_mean,
    expand_grid,
    load_cards,
    newcomer_value,
    onboarding_summary,
    pseudo_count_precision,
    ridge_prior,
    to_quality_space,
    to_reward_space,
    with_observations,
)
from router_bandit.policies import DiscountedLinUCB, EpsilonGreedy, LinTS, LinUCB

ROOT = Path(__file__).resolve().parents[1]
K, D, T, T0, NEW = 5, 6, 1200, 600, 2
LAM = 1.0


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
def _env(seed: int = 0) -> BanditEnv:
    stream = SyntheticStream(n_rounds=T, n_arms=K, dim=D - 1, noise=0.0, seed=seed)
    return BanditEnv(stream, lam=LAM, schedule=ShiftSchedule(new_arms={NEW: T0}), seed=seed)


def _cards() -> list[ModelCard]:
    return [
        ModelCard(f"m{i}", params_b=float(7 * (i + 1)) if i < 3 else None,
                  open_weights=i < 3, code_tuned=i == 1,
                  provider="p" + str(i % 2), release=f"2023-{i + 1:02d}")
        for i in range(K)
    ]


def _knowledge(seed: int = 0) -> Knowledge:
    rng = np.random.default_rng(seed)
    n = 200
    X = np.hstack([rng.normal(size=(n, D - 1)), np.ones((n, 1))])
    quality = rng.uniform(size=(n, K))
    cost = np.tile(np.linspace(0.01, 0.1, K), (n, 1))
    bank = ProbeBank(X, quality, cost, cost * 30, np.array(["a", "b", "c", "a"] * 50), LAM)
    return Knowledge(
        lam=LAM,
        price=np.linspace(0.01, 0.1, K),
        moment=X.T @ X / n,
        cards=_cards(),
        probes=bank,
        theta_calibration=rng.normal(scale=0.1, size=(K, D)),
    )


def _run(strategy: Strategy, inner=None, seed: int = 0) -> tuple[RunResult, Onboarding]:
    inner = inner or LinUCB(K, D, alpha=0.3, seed=seed)
    policy = Onboarding(inner, strategy, _knowledge(), seed=seed)
    return run_policy(_env(seed), policy), policy


# --------------------------------------------------------------------------- #
# set_arm_prior
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", [LinUCB, LinTS, EpsilonGreedy])
def test_prior_from_observations_matches_pulling_them(cls):
    rng = np.random.default_rng(1)
    X, r = rng.normal(size=(30, D)), rng.normal(size=30)
    pulled, primed = cls(K, D, seed=0), cls(K, D, seed=0)
    for x, reward in zip(X, r, strict=True):
        pulled.update(0, x, 1, float(reward))
    prior = with_observations(ridge_prior(D, 1.0), X, r)
    primed.set_arm_prior(1, prior.mean, prior.precision)
    np.testing.assert_allclose(primed.theta[1], pulled.theta[1], atol=1e-9)
    np.testing.assert_allclose(primed._core._A_inv[1], pulled._core._A_inv[1], atol=1e-9)
    assert primed.counts[1] == 0  # a prior is not an observation


def test_default_prior_leaves_the_arm_unchanged():
    policy = LinUCB(K, D)
    before = policy._core._A_inv[2].copy()
    p = ridge_prior(D, policy.ridge)
    policy.set_arm_prior(2, p.mean, p.precision)
    np.testing.assert_allclose(policy._core._A_inv[2], before)
    assert not policy.theta[2].any()


def test_set_arm_prior_rejects_bad_precision():
    policy = LinUCB(K, D)
    with pytest.raises(ValueError, match="positive definite"):
        policy.set_arm_prior(0, np.zeros(D), -np.eye(D))
    with pytest.raises(ValueError, match="shape"):
        policy.set_arm_prior(0, np.zeros(D + 1), np.eye(D))


def test_discounted_prior_sets_the_gram_and_survives_until_first_pull():
    policy = DiscountedLinUCB(K, D, alpha=0.3, gamma=0.99)
    mean, precision = np.full(D, 0.2), 4.0 * np.eye(D)
    policy.set_arm_prior(3, mean, precision)
    np.testing.assert_allclose(policy._V[3], precision)
    x = np.ones(D)
    policy.update(0, x, 0, 1.0)
    policy.update(50, x, 0, 1.0)  # ages active arms only
    np.testing.assert_allclose(policy.theta[3], mean, atol=1e-12)


# --------------------------------------------------------------------------- #
# Prior builders
# --------------------------------------------------------------------------- #
def test_attribute_mean_recovers_a_pool_that_is_linear_in_attributes():
    rng = np.random.default_rng(0)
    W = np.column_stack([np.ones(6), rng.normal(size=(6, 2))])
    B = rng.normal(size=(3, D))
    theta = W @ B
    pred = attribute_mean(theta[1:], W[1:], W[0], map_ridge=0.0)
    np.testing.assert_allclose(pred, theta[0], atol=1e-6)


def test_constant_attribute_gives_the_weighted_pool_mean():
    theta = np.array([[1.0, 0.0], [3.0, 2.0]])
    pred = attribute_mean(theta, np.ones((2, 1)), np.ones(1), weights=np.array([1.0, 3.0]))
    np.testing.assert_allclose(pred, [2.5, 1.5], atol=1e-6)


def test_quality_and_reward_space_round_trip():
    theta = np.arange(12.0).reshape(3, 4)
    price = np.array([0.1, 0.2, 0.3])
    q = to_quality_space(theta, 10.0, price)
    np.testing.assert_allclose(q[:, -1] - theta[:, -1], 10.0 * price)
    np.testing.assert_allclose(to_reward_space(q, 10.0, price), theta)


def test_pseudo_count_precision_is_ridge_plus_scaled_moment():
    moment = np.diag([2.0, 0.5])
    np.testing.assert_allclose(pseudo_count_precision(moment, 3.0, 1.0), np.diag([7.0, 2.5]))


# --------------------------------------------------------------------------- #
# Model cards and attributes
# --------------------------------------------------------------------------- #
def test_attribute_matrix_scales_on_reference_models_only():
    cards, price = _cards(), np.linspace(0.01, 0.1, K)
    reference = np.array([True, True, False, True, True])
    W, labels = attribute_matrix(cards, price, ["const", "log_price", "closed"], reference)
    assert labels == ["const", "log_price", "closed"]
    np.testing.assert_allclose(W[:, 0], 1.0)
    np.testing.assert_allclose(W[reference, 1].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(W[reference, 1].std(), 1.0)


def test_a_column_constant_on_the_reference_is_zeroed():
    cards = _cards()
    reference = np.array([False, True, True, False, False])  # both open, both size known
    W, _ = attribute_matrix(cards, np.full(K, 0.05), ["closed"], reference)
    assert not W.any()


def test_provider_expands_to_indicators_and_closed_sizes_are_imputed():
    W, labels = attribute_matrix(_cards(), np.full(K, 0.05), ["provider", "log_params"],
                                 np.ones(K, dtype=bool))
    assert labels == ["provider=p0", "provider=p1", "log_params"]
    # closed models (3, 4) take the open models' mean log size, i.e. 0 once standardised
    assert W[3, 2] == pytest.approx(W[4, 2])


def test_model_cards_cover_every_routerbench_model():
    cards = load_cards(ROOT / "configs" / "model_cards.yaml", MODELS)
    assert [c.name for c in cards] == list(MODELS)
    assert all(c.params_b is None for c in cards if not c.open_weights)


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #
def test_stratified_probes_are_exact_unique_and_cover_families():
    bank = _knowledge().probes
    batch = bank.draw(1, 40, np.random.default_rng(0))
    assert len(batch) == 40 and np.unique(batch.index).size == 40
    fams, counts = np.unique(bank.families[batch.index], return_counts=True)
    assert dict(zip(fams, counts, strict=True)) == {"a": 20, "b": 10, "c": 10}
    assert batch.cost == pytest.approx(LAM * bank.cost_norm[batch.index, 1].sum())
    np.testing.assert_allclose(batch.rewards, bank.rewards(1)[batch.index])


def test_probing_everything_returns_the_whole_bank():
    bank = _knowledge().probes
    assert len(bank.draw(0, None, np.random.default_rng(0))) == bank.size
    assert len(bank.draw(0, 0, np.random.default_rng(0))) == 0


# --------------------------------------------------------------------------- #
# Strategy grid
# --------------------------------------------------------------------------- #
def test_expand_grid_sweeps_lists_and_formats_names():
    grid = expand_grid([
        {"name": "probe-{probes}", "probes": [25, "all"]},
        {"name": "m-{source}", "prior": "attributes", "attributes": ["const", "log_price"],
         "source": ["bandit", "calibration"]},
        {"name": "a{attributes}", "prior": "attributes", "attributes": [["const"], ["const", "code"]]},
    ])
    assert [s.name for s in grid] == [
        "probe-25", "probe-all", "m-bandit", "m-calibration", "aconst", "aconst+code",
    ]
    assert grid[1].probes is None and grid[1].uses_probes
    assert grid[2].attributes == ("const", "log_price")


def test_expand_grid_rejects_ambiguous_or_invalid_specs():
    with pytest.raises(ValueError, match="template"):
        expand_grid([{"name": "probe", "probes": [1, 2]}])
    with pytest.raises(ValueError, match="duplicate"):
        expand_grid([{"name": "x"}, {"name": "x"}])
    with pytest.raises(ValueError, match="unknown strategy fields"):
        expand_grid([{"name": "x", "prior_strength": 2}])
    with pytest.raises(ValueError, match="ignore"):
        Strategy("x", ignore=True, forced=3)


# --------------------------------------------------------------------------- #
# The wrapper
# --------------------------------------------------------------------------- #
def test_zero_strategy_reproduces_the_plain_policy():
    plain = run_policy(_env(), LinUCB(K, D, alpha=0.3, seed=0))
    wrapped, policy = _run(Strategy("zero"))
    np.testing.assert_array_equal(wrapped.actions, plain.actions)
    assert list(policy.arrivals) == [NEW] and policy.arrivals[NEW].round == T0


@pytest.mark.parametrize("make", [
    lambda: LinUCB(K, D, alpha=0.3, seed=0),
    lambda: LinTS(K, D, v=0.2, seed=0),
])
def test_every_strategy_shares_the_pre_arrival_history(make):
    strategies = [
        Strategy("zero"), Strategy("ignore", ignore=True),
        Strategy("opt", prior="optimistic"), Strategy("probe", probes=20),
        Strategy("meta", prior="attributes", attributes=("const", "log_price")),
        Strategy("cal", prior="attributes", source="calibration"),
        Strategy("forced", forced=10),
    ]
    runs = [_run(s, inner=make())[0] for s in strategies]
    for res in runs[1:]:
        np.testing.assert_array_equal(res.actions[:T0], runs[0].actions[:T0])


def test_ignore_never_routes_to_the_newcomer():
    res, _ = _run(Strategy("ignore", ignore=True))
    assert not np.any(res.actions == NEW)


def test_forced_pulls_route_the_next_queries_to_the_newcomer():
    res, policy = _run(Strategy("forced", forced=25))
    assert np.all(res.actions[T0:T0 + 25] == NEW)
    assert policy.arrivals[NEW].forced == 25
    assert not policy.loggable


def test_optimistic_prior_predicts_best_quality_at_the_known_price():
    _, policy = _run(Strategy("opt", prior="optimistic", best_quality=0.9))
    prior = policy.arrivals[NEW].prior
    bias_only = np.zeros(D)
    bias_only[-1] = 1.0
    assert prior.predict(bias_only) == pytest.approx(0.9 - LAM * _knowledge().price[NEW])


def test_probe_spend_is_recorded():
    _, policy = _run(Strategy("probe", probes=30))
    arrival = policy.arrivals[NEW]
    assert arrival.n_probes == 30 and arrival.probe_cost > 0


def test_onboarding_refuses_missing_knowledge():
    bare = Knowledge(lam=LAM, price=np.full(K, 0.05), moment=np.eye(D))
    with pytest.raises(ValueError, match="probe bank"):
        Onboarding(LinUCB(K, D), Strategy("p", probes=5), bare)
    with pytest.raises(ValueError, match="model cards"):
        Onboarding(LinUCB(K, D), Strategy("m", prior="attributes"), bare)


# --------------------------------------------------------------------------- #
# Metrics and analysis
# --------------------------------------------------------------------------- #
def _result(actions, oracle_actions, regret) -> RunResult:
    n = len(actions)
    zeros = np.zeros(n)
    return RunResult(
        policy="p", rewards=-np.asarray(regret, float), qualities=zeros, costs=zeros,
        actions=np.asarray(actions), propensities=np.ones(n), oracle_rewards=zeros,
        oracle_actions=np.asarray(oracle_actions), select_times=zeros,
    )


def test_onboarding_summary_windows_and_first_pull():
    actions = [0, 0, 0, 0, 1, 0, 1, 1]
    res = _result(actions, [0, 0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 1, 0, 0])
    out = onboarding_summary(res, arm=1, t0=3, windows=[2], bins=1)
    assert out["pre_regret"] == 3
    assert out["regret_w2"] == 1 and out["regret_all"] == 2
    assert out["share_w2"] == 0.5 and out["oracle_share_w2"] == 1.0
    assert out["first_pull"] == 1 and out["pulls_post"] == 3
    assert out["cumreg_b00"] == 2


def test_newcomer_value_is_oracle_gain_from_the_arm():
    rewards = np.array([[0.2, 0.5], [0.9, 0.1], [0.3, 0.4]])
    out = newcomer_value(rewards, arm=1, t0=1, windows=[1])
    assert out["value_w1"] == pytest.approx(0.0)
    assert out["value_all"] == pytest.approx(0.1)


def test_captured_share_is_zero_for_ignore_and_one_for_informed():
    df = pd.DataFrame({
        "newcomer": 0, "policy": "p", "seed": 0,
        "strategy": ["ignore", "informed", "s"],
        "regret_all": [10.0, 2.0, 4.0], "probe_cost": [0.0, 3.0, 1.0],
    })
    out = add_captured(df, ["all"]).set_index("strategy")
    assert out.loc["ignore", "captured_all"] == 0.0
    assert out.loc["informed", "captured_all"] == 1.0
    assert out.loc["s", "captured_all"] == pytest.approx(0.75)
    assert out.loc["s", "captured_net_all"] == pytest.approx(0.625)


# --------------------------------------------------------------------------- #
# The study config
# --------------------------------------------------------------------------- #
def test_the_study_config_loads_and_has_its_references():
    os.environ["RB_SOURCE"] = "fixture"
    exp = str(ROOT / "experiments")
    if exp not in sys.path:
        sys.path.insert(0, exp)
    import run_onboarding

    ro = importlib.reload(run_onboarding)
    cfg = ro.load_config(ro.DEFAULT_CONFIG)
    names = [s.name for s in cfg.strategies]
    assert {"ignore", "zero", "informed"} <= set(names)
    assert len(cfg.newcomers) == len(MODELS)
    key = ro.cell_key(cfg, {"source": "fixture"}, 0, cfg.policies[0], cfg.strategies[0], 0, "h")
    assert key.startswith("mistral-7b/linucb(")
    assert isinstance(GaussianPrior(np.zeros(2), np.eye(2)).predict(np.ones(2)), float | np.floating)


def test_saved_is_regret_saved_against_the_baseline_net_of_probes():
    df = pd.DataFrame({
        "newcomer": 0, "policy": "p", "seed": 0,
        "strategy": ["zero", "probe", "worse"],
        "regret_all": [10.0, 6.0, 12.0], "probe_cost": [0.0, 1.5, 0.0],
    })
    out = add_saved(df, ["all"]).set_index("strategy")
    assert out.loc["zero", "saved_all"] == 0.0
    assert out.loc["probe", "saved_net_all"] == pytest.approx(2.5)
    assert out.loc["worse", "saved_net_all"] == pytest.approx(-2.0)


def test_probe_budget_buys_more_queries_of_a_cheaper_model():
    knowledge = _knowledge()
    budget = Strategy("b", probe_budget=1.0)
    counts = []
    for arm in (0, K - 1):
        policy = Onboarding(LinUCB(K, D), budget, knowledge)
        counts.append(policy._probe_count(arm))
    assert counts[0] > counts[1] > 0
    assert counts[1] == int(1.0 // (LAM * knowledge.price[K - 1]))
    with pytest.raises(ValueError, match="not both"):
        Strategy("x", probes=5, probe_budget=1.0)
