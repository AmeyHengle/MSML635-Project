"""Full-information supervised router.

Trained on the calibration split with the reward of *every* arm for *every*
query -- the labelling regime most academic routers assume and the one that
would be prohibitively expensive in deployment, since obtaining it means
running all eleven models on all queries.

This is the reference point for RQ1: how much does a bandit give up by
learning from one outcome per query instead of eleven?
"""

from __future__ import annotations

import numpy as np

from ..policies.base import Policy

__all__ = ["SupervisedRouter"]


class SupervisedRouter(Policy):
    """Per-arm ridge regression fitted with full information.

    Ridge matches LinUCB's hypothesis class, so RQ1 isolates the effect of
    feedback rather than of model capacity. The reported name stays
    ``Supervised(ridge)``.
    """

    loggable = False

    def __init__(self, *, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self._models: list = []
        self.name = "Supervised(ridge)"

    def fit(self, X: np.ndarray, rewards: np.ndarray) -> SupervisedRouter:
        """Fit one regressor per arm.

        Parameters
        ----------
        X:
            ``(n, dim)`` calibration contexts.
        rewards:
            ``(n, n_arms)`` reward of every arm on every calibration query.
        """
        X = np.asarray(X, dtype=np.float64)
        rewards = np.asarray(rewards, dtype=np.float64)
        if X.shape[0] != rewards.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows, rewards has {rewards.shape[0]}")
        from sklearn.linear_model import Ridge

        self._models = []
        for arm in range(rewards.shape[1]):
            est = Ridge(alpha=self.alpha)
            est.fit(X, rewards[:, arm])
            self._models.append(est)
        return self

    def predict_rewards(self, X: np.ndarray) -> np.ndarray:
        """Predicted reward of every fitted arm, shape ``(n, n_arms)``."""
        if not self._models:
            raise RuntimeError("SupervisedRouter.fit must be called before predict_rewards")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return np.column_stack([model.predict(X) for model in self._models])

    def select(self, t: int, context: np.ndarray, available: np.ndarray) -> tuple[int, float]:
        scores = self.predict_rewards(context)[0, available]
        return int(available[int(np.argmax(scores))]), 1.0
