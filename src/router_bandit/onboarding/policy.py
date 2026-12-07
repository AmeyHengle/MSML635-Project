"""The onboarding wrapper: one policy, one strategy for models that arrive late.

:class:`Onboarding` wraps any policy with ``set_arm_prior``, ``theta``,
``counts`` and ``ridge`` (LinUCB, discounted LinUCB, LinTS, epsilon-greedy).
It passes every call through, except at the first round a model appears in
``available`` that was absent at round 0. Then it applies its
:class:`~router_bandit.onboarding.strategy.Strategy`: set a prior, buy probes,
schedule forced pulls, or hide the model.

Before any arrival the wrapper is invisible, so every strategy sees the same
pre-arrival history for a given seed and the comparisons are paired.

The wrapper receives :class:`Knowledge`: facts a deployed router has without
bandit feedback (prices, model cards, the calibration context distribution,
optional calibration fits, a probe bank). It never sees the environment's
truth.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..policies.base import Policy
from .cards import ModelCard, attribute_matrix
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
from .probes import ProbeBank
from .strategy import Strategy

__all__ = ["Arrival", "Knowledge", "Onboarding"]


@dataclass(frozen=True)
class Knowledge:
    """What the router knows about the pool outside bandit feedback.

    Parameters
    ----------
    lam:
        Cost penalty of the reward.
    price:
        ``(n_arms,)`` known mean normalised cost per arm (the list price).
    moment:
        ``(d, d)`` ``E[x x']`` over calibration contexts; scales prior strength.
    cards:
        One model card per arm, for the attribute prior.
    probes:
        Calibration probe bank; required by strategies that probe.
    theta_calibration:
        ``(n_arms, d)`` *quality* weights fit on the calibration split, used
        when a strategy's ``source`` is ``calibration``.
    bias_index:
        Coordinate of the intercept in the context.
    """

    lam: float
    price: np.ndarray
    moment: np.ndarray
    cards: Sequence[ModelCard] = ()
    probes: ProbeBank | None = None
    theta_calibration: np.ndarray | None = None
    bias_index: int = -1


@dataclass
class Arrival:
    """What happened when one model joined."""

    arm: int
    round: int
    prior: GaussianPrior | None = None  # None when the model is ignored
    n_probes: int = 0
    probe_cost: float = 0.0
    probe_dollars: float = 0.0
    forced: int = 0
    extras: dict = field(default_factory=dict)


class Onboarding(Policy):
    """Wrap ``inner`` so late-arriving arms are handled by ``strategy``."""

    def __init__(
        self,
        inner: Policy,
        strategy: Strategy,
        knowledge: Knowledge,
        *,
        seed: int = 0,
    ) -> None:
        for attr in ("set_arm_prior", "theta", "counts", "ridge"):
            if not hasattr(inner, attr):
                raise TypeError(f"{type(inner).__name__} has no {attr!r}; it cannot be onboarded")
        if strategy.uses_probes and knowledge.probes is None:
            raise ValueError(f"strategy {strategy.name!r} probes but no probe bank was given")
        if strategy.prior == "attributes" and not knowledge.cards:
            raise ValueError(f"strategy {strategy.name!r} needs model cards")
        if strategy.source == "calibration" and knowledge.theta_calibration is None:
            raise ValueError(f"strategy {strategy.name!r} needs calibration fits")
        self.inner = inner
        self.strategy = strategy
        self.knowledge = knowledge
        # Forced pulls and hidden arms change the action distribution, so the
        # inner policy's propensities no longer describe it.
        self.loggable = inner.loggable and not strategy.forced and not strategy.ignore
        self._seed = int(seed)
        self.name = f"{inner.name}|{strategy.name}"
        self.reset()

    # -- Policy ------------------------------------------------------------- #
    def reset(self) -> None:
        self.inner.reset()
        self._known: np.ndarray | None = None
        self._hidden: set[int] = set()
        self._forced_left: dict[int, int] = {}
        self.arrivals: dict[int, Arrival] = {}
        # Separate stream from the inner policy so probing never shifts its draws.
        self._rng = np.random.default_rng(self._seed + 7919)

    def select(self, t: int, context: np.ndarray, available: np.ndarray) -> tuple[int, float]:
        available = np.asarray(available, dtype=np.int64)
        if self._known is None:
            self._known = np.zeros(self.inner.theta.shape[0], dtype=bool)
            self._known[available] = True
        else:
            for arm in available[~self._known[available]]:
                self._arrive(int(arm), int(t))
                self._known[arm] = True

        if self._hidden:
            visible = available[~np.isin(available, list(self._hidden))]
            if visible.size:
                available = visible

        for arm, left in self._forced_left.items():
            if left > 0 and arm in available:
                self._forced_left[arm] = left - 1
                return arm, 1.0
        return self.inner.select(t, context, available)

    def update(self, t: int, context: np.ndarray, action: int, reward: float) -> None:
        self.inner.update(t, context, action, reward)

    # -- arrival ------------------------------------------------------------ #
    def _arrive(self, arm: int, t: int) -> None:
        s = self.strategy
        record = Arrival(arm=arm, round=t)
        self.arrivals[arm] = record
        if s.ignore:
            self._hidden.add(arm)
            return

        dim = self.inner.theta.shape[1]
        prior = self._base_prior(arm, dim)
        if s.uses_probes:
            batch = self.knowledge.probes.draw(
                arm, self._probe_count(arm), self._rng, stratified=s.stratified
            )
            prior = with_observations(prior, batch.contexts, batch.rewards)
            record.n_probes = len(batch)
            record.probe_cost = batch.cost
            record.probe_dollars = batch.dollars
        self.inner.set_arm_prior(arm, prior.mean, prior.precision)
        record.prior = prior
        record.forced = s.forced
        if s.forced:
            self._forced_left[arm] = s.forced

    def _probe_count(self, arm: int) -> int | None:
        """Queries to probe: the fixed count, or as many as the budget buys."""
        s, k = self.strategy, self.knowledge
        if not s.probe_budget:
            return s.probes
        per_query = k.lam * float(k.price[arm])
        if per_query <= 0:
            return None
        return int(min(k.probes.size, s.probe_budget // per_query))

    def _base_prior(self, arm: int, dim: int) -> GaussianPrior:
        s, k = self.strategy, self.knowledge
        ridge = float(self.inner.ridge)
        if s.prior == "zero":
            return ridge_prior(dim, ridge)

        precision = pseudo_count_precision(k.moment, s.strength, ridge)
        if s.prior == "optimistic":
            quality = optimistic_mean(dim, s.best_quality, k.bias_index)
        else:
            quality = self._attribute_quality(arm)
        mean = to_reward_space(quality, k.lam, k.price[arm], k.bias_index)
        return GaussianPrior(mean, precision)

    def _attribute_quality(self, arm: int) -> np.ndarray:
        """Newcomer quality weights predicted from the pool's attributes."""
        s, k = self.strategy, self.knowledge
        reference = self._known.copy()
        reference[arm] = False
        ref = np.flatnonzero(reference)
        if s.source == "calibration":
            theta_q = np.asarray(k.theta_calibration, dtype=np.float64)[ref]
            weights = np.ones(ref.size)
        else:
            theta = np.asarray(self.inner.theta, dtype=np.float64)[ref]
            theta_q = to_quality_space(theta, k.lam, k.price[ref], k.bias_index)
            # An arm pulled n times in d dimensions is trusted n / (n + d).
            counts = np.asarray(self.inner.counts, dtype=np.float64)[ref]
            weights = counts / (counts + theta.shape[1])
        W, labels = attribute_matrix(k.cards, k.price, s.attributes, reference)
        free = [j for j, name in enumerate(labels) if name == "const"]
        return attribute_mean(
            theta_q, W[ref], W[arm], weights=weights, map_ridge=s.map_ridge, free=free
        )
