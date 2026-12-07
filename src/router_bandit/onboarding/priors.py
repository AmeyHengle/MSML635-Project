"""Gaussian priors for a newly added arm.

Every onboarding strategy that is not ``ignore`` or forced exploration comes
down to one object: the prior ``N(mean, precision^-1)`` that the newcomer's
ridge regression starts from. A linear policy with that prior behaves exactly
as if it had already seen data with Gram ``precision`` and ridge solution
``mean`` (see :meth:`~router_bandit.policies.linear._LinearBase.set_arm_prior`).

The builders here are pure functions of arrays, so they can be tested without
a stream or a policy.

Reward is ``quality - lam * cost``. A router is told a new model's price, so
priors are built for *quality* and the newcomer's known cost is subtracted on
the intercept. :func:`to_quality_space` and :func:`to_reward_space` do that
conversion. They assume the intercept is one coordinate of the context, the
last one in this project's streams.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "GaussianPrior",
    "attribute_mean",
    "optimistic_mean",
    "pseudo_count_precision",
    "ridge_prior",
    "to_quality_space",
    "to_reward_space",
    "with_observations",
]


@dataclass(frozen=True)
class GaussianPrior:
    """``N(mean, precision^-1)`` over one arm's reward weights."""

    mean: np.ndarray
    precision: np.ndarray

    def __post_init__(self) -> None:
        mean = np.asarray(self.mean, dtype=np.float64)
        precision = np.asarray(self.precision, dtype=np.float64)
        if mean.ndim != 1 or precision.shape != (mean.size, mean.size):
            raise ValueError(
                f"mean {mean.shape} and precision {precision.shape} do not match"
            )
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "precision", precision)

    @property
    def dim(self) -> int:
        return int(self.mean.size)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prior mean reward for each row of ``X``."""
        return np.asarray(X, dtype=np.float64) @ self.mean


def ridge_prior(dim: int, ridge: float) -> GaussianPrior:
    """The default arm: zero mean, ``ridge * I`` precision."""
    if ridge <= 0:
        raise ValueError(f"ridge must be positive, got {ridge}")
    return GaussianPrior(np.zeros(dim), ridge * np.eye(dim))


def pseudo_count_precision(moment: np.ndarray, strength: float, ridge: float) -> np.ndarray:
    """``ridge * I + strength * E[x x']``.

    ``strength`` reads as a number of pseudo-observations drawn from the
    context distribution, the same convention PILOT-style uses for its
    calibration prior. ``moment`` is ``E[x x']`` over calibration contexts.
    """
    moment = np.asarray(moment, dtype=np.float64)
    if moment.ndim != 2 or moment.shape[0] != moment.shape[1]:
        raise ValueError(f"moment must be square, got {moment.shape}")
    if strength < 0:
        raise ValueError(f"strength must be non-negative, got {strength}")
    if ridge <= 0:
        raise ValueError(f"ridge must be positive, got {ridge}")
    return ridge * np.eye(moment.shape[0]) + float(strength) * moment


def to_quality_space(
    theta: np.ndarray, lam: float, price: np.ndarray, bias_index: int = -1
) -> np.ndarray:
    """Reward weights to quality weights by adding back each arm's known cost.

    ``theta`` is ``(n, d)`` with ``price`` ``(n,)``, or ``(d,)`` with a scalar.
    """
    out = np.array(theta, dtype=np.float64, copy=True)
    out[..., bias_index] += float(lam) * np.asarray(price, dtype=np.float64)
    return out


def to_reward_space(
    theta: np.ndarray, lam: float, price: np.ndarray, bias_index: int = -1
) -> np.ndarray:
    """Inverse of :func:`to_quality_space`."""
    out = np.array(theta, dtype=np.float64, copy=True)
    out[..., bias_index] -= float(lam) * np.asarray(price, dtype=np.float64)
    return out


def optimistic_mean(dim: int, best_quality: float = 1.0, bias_index: int = -1) -> np.ndarray:
    """Quality weights that predict ``best_quality`` for every query.

    The textbook fix for a cold start: assume the newcomer is as good as a
    model can be, at its known price, and let the data pull it down.
    """
    mean = np.zeros(dim)
    mean[bias_index] = float(best_quality)
    return mean


def attribute_mean(
    theta_ref: np.ndarray,
    W_ref: np.ndarray,
    w_new: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    map_ridge: float = 1.0,
    free: Sequence[int] = (0,),
) -> np.ndarray:
    """Predict a newcomer's weights from how existing weights vary with attributes.

    Fits ``theta_a ~ B' w_a`` across the reference arms by weighted ridge,
    one regression per coordinate of ``theta``, and returns ``B' w_new``.
    With only a constant attribute this is the weighted mean of the reference
    arms: the newcomer is assumed to be an average model.

    Parameters
    ----------
    theta_ref:
        ``(n_ref, d)`` weights of the models already in the pool.
    W_ref, w_new:
        ``(n_ref, k)`` and ``(k,)`` attribute rows from
        :func:`~router_bandit.onboarding.cards.attribute_matrix`.
    weights:
        ``(n_ref,)`` reliability of each reference arm's estimate. Uniform when
        omitted.
    map_ridge:
        Penalty on attribute coefficients. Columns listed in ``free`` (the
        constant, by default) are not penalised, so the prediction shrinks
        toward the weighted mean rather than toward zero.
    """
    theta_ref = np.asarray(theta_ref, dtype=np.float64)
    W_ref = np.asarray(W_ref, dtype=np.float64)
    w_new = np.asarray(w_new, dtype=np.float64)
    n_ref, k = W_ref.shape
    if theta_ref.shape[0] != n_ref or w_new.shape != (k,):
        raise ValueError("theta_ref, W_ref and w_new disagree on shapes")
    omega = np.ones(n_ref) if weights is None else np.asarray(weights, dtype=np.float64)
    if omega.shape != (n_ref,) or np.any(omega < 0):
        raise ValueError("weights must be one non-negative value per reference arm")
    if map_ridge < 0:
        raise ValueError(f"map_ridge must be non-negative, got {map_ridge}")

    penalty = np.full(k, float(map_ridge))
    for j in free:
        if 0 <= j < k:
            penalty[j] = 0.0
    # A tiny floor keeps the solve defined when no arm has weight yet.
    gram = (W_ref * omega[:, None]).T @ W_ref + np.diag(penalty) + 1e-9 * np.eye(k)
    B = np.linalg.solve(gram, (W_ref * omega[:, None]).T @ theta_ref)
    return w_new @ B


def with_observations(prior: GaussianPrior, X: np.ndarray, rewards: np.ndarray) -> GaussianPrior:
    """Condition ``prior`` on full-information observations ``(X, rewards)``.

    This is how probe queries enter: the newcomer is run on them before it
    serves traffic, and the router updates its belief exactly as a pull would.
    """
    X = np.asarray(X, dtype=np.float64)
    rewards = np.asarray(rewards, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != prior.dim or rewards.shape != (X.shape[0],):
        raise ValueError(f"X must be (n, {prior.dim}) with one reward per row")
    precision = prior.precision + X.T @ X
    rhs = prior.precision @ prior.mean + X.T @ rewards
    return GaussianPrior(np.linalg.solve(precision, rhs), precision)
