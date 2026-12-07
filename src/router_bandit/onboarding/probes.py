"""Probe queries: paying to test a new model before it serves traffic.

When a team adds a model, it usually runs it on a small evaluation set first.
:class:`ProbeBank` simulates that. It holds the calibration split, which no
online policy learns from and which is disjoint from the stream and the
held-out split, and answers one question: what would the newcomer have
scored on these ``n`` queries?

That answer is full-information feedback for one arm on a few queries, which
the router buys. The price is the newcomer's cost on those queries. The
answers are not served to users, so there is no quality on the other side of
the ledger, and :attr:`ProbeBatch.cost` reports the spend in reward units
(``lam * normalised cost``) so it can be added to regret.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ProbeBank", "ProbeBatch"]


@dataclass(frozen=True)
class ProbeBatch:
    """The outcome of probing one arm."""

    arm: int
    index: np.ndarray      # rows of the bank, not dataset rows
    contexts: np.ndarray   # (n, d)
    rewards: np.ndarray    # (n,) quality - lam * cost
    cost: float            # lam * sum of normalised cost, in reward units
    dollars: float         # sum of dollar cost

    def __len__(self) -> int:
        return int(self.index.size)


class ProbeBank:
    """Calibration queries available for probing.

    Parameters
    ----------
    contexts:
        ``(n, d)`` contexts in the policies' feature space, intercept included.
    quality, cost_norm, dollars:
        ``(n, n_arms)`` per-arm outcomes on those queries.
    families:
        ``(n,)`` task-family label per query, for stratified draws.
    lam:
        Cost penalty used to turn quality and cost into reward.
    """

    def __init__(
        self,
        contexts: np.ndarray,
        quality: np.ndarray,
        cost_norm: np.ndarray,
        dollars: np.ndarray,
        families: np.ndarray,
        lam: float,
    ) -> None:
        self.contexts = np.asarray(contexts, dtype=np.float64)
        self.quality = np.asarray(quality, dtype=np.float64)
        self.cost_norm = np.asarray(cost_norm, dtype=np.float64)
        self.dollars = np.asarray(dollars, dtype=np.float64)
        self.families = np.asarray(families).astype(str)
        self.lam = float(lam)
        n = self.contexts.shape[0]
        for label, arr in (("quality", self.quality), ("cost_norm", self.cost_norm),
                           ("dollars", self.dollars)):
            if arr.ndim != 2 or arr.shape[0] != n:
                raise ValueError(f"{label} must be (n, n_arms) with n={n}")
        if self.families.shape != (n,):
            raise ValueError("families needs one label per query")

    @property
    def size(self) -> int:
        return int(self.contexts.shape[0])

    def rewards(self, arm: int) -> np.ndarray:
        return self.quality[:, arm] - self.lam * self.cost_norm[:, arm]

    def draw(
        self,
        arm: int,
        n: int | None,
        rng: np.random.Generator,
        *,
        stratified: bool = True,
    ) -> ProbeBatch:
        """Probe ``arm`` on ``n`` queries drawn without replacement.

        ``n=None`` probes the whole bank. ``stratified`` allocates queries to
        task families in proportion to their share of the bank (largest
        remainder), so a small probe still covers every common family.
        """
        if n is None or n >= self.size:
            index = np.arange(self.size)
        elif n <= 0:
            index = np.zeros(0, dtype=np.int64)
        elif stratified:
            index = self._stratified(int(n), rng)
        else:
            index = np.sort(rng.choice(self.size, size=int(n), replace=False))
        rewards = self.rewards(arm)[index]
        return ProbeBatch(
            arm=int(arm),
            index=index,
            contexts=self.contexts[index],
            rewards=rewards,
            cost=float(self.lam * self.cost_norm[index, arm].sum()),
            dollars=float(self.dollars[index, arm].sum()),
        )

    def _stratified(self, n: int, rng: np.random.Generator) -> np.ndarray:
        labels, inverse, counts = np.unique(self.families, return_inverse=True, return_counts=True)
        exact = n * counts / counts.sum()
        take = np.floor(exact).astype(int)
        remainder = n - int(take.sum())
        if remainder > 0:
            # Largest remainders first; ties broken at random so no family is
            # favoured by its sort position.
            order = np.lexsort((rng.random(labels.size), -(exact - take)))
            take[order[:remainder]] += 1
        take = np.minimum(take, counts)
        picked = []
        for f in range(labels.size):
            members = np.flatnonzero(inverse == f)
            if take[f]:
                picked.append(rng.choice(members, size=int(take[f]), replace=False))
        index = np.concatenate(picked) if picked else np.zeros(0, dtype=np.int64)
        short = n - index.size
        if short > 0:
            # Capping a family at its size can leave the draw short; top up
            # from the queries not yet taken.
            rest = np.setdiff1d(np.arange(self.size), index)
            index = np.concatenate([index, rng.choice(rest, size=short, replace=False)])
        return np.sort(index.astype(np.int64))
