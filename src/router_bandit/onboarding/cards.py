"""Model cards: what a router knows about a model before it serves traffic.

A card holds public facts (size, open or closed weights, code tuning,
provider, release month). :func:`attribute_matrix` turns cards plus each
model's known price into an ``(n_arms, k)`` feature matrix, one row per model,
which the attribute prior regresses existing models' reward weights on.

Columns are standardised over the *reference* models, the ones already in
the pool when a newcomer arrives, so the newcomer never influences its own
scaling. A column that is constant over the reference models carries no
information about how that attribute matters, so it is zeroed for every model
rather than extrapolated.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

__all__ = ["ATTRIBUTES", "ModelCard", "attribute_matrix", "load_cards"]

#: Attribute names a strategy may request. ``provider`` expands to one
#: indicator column per provider.
ATTRIBUTES: tuple[str, ...] = (
    "const",
    "log_price",
    "closed",
    "log_params",
    "code",
    "release",
    "provider",
)


@dataclass(frozen=True)
class ModelCard:
    """Public facts about one model."""

    name: str
    params_b: float | None
    open_weights: bool
    code_tuned: bool
    provider: str
    release: str  # YYYY-MM

    @property
    def release_months(self) -> float:
        """Months since January 2023."""
        year, month = (int(part) for part in self.release.split("-")[:2])
        return float((year - 2023) * 12 + (month - 1))


def load_cards(path: str | Path, models: Sequence[str]) -> list[ModelCard]:
    """Read ``path`` and return one card per entry of ``models``, in that order."""
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries: Mapping[str, Mapping] = doc.get("models") or {}
    missing = [m for m in models if m not in entries]
    if missing:
        raise ValueError(f"{path} has no card for: {missing}")
    cards = []
    for name in models:
        raw = entries[name]
        params = raw.get("params_b")
        release = str(raw.get("release", "")).strip()
        if len(release.split("-")) < 2:
            raise ValueError(f"card {name!r}: release must be YYYY-MM, got {release!r}")
        cards.append(
            ModelCard(
                name=name,
                params_b=None if params is None else float(params),
                open_weights=bool(raw.get("open_weights")),
                code_tuned=bool(raw.get("code_tuned", False)),
                provider=str(raw.get("provider", "unknown")).strip().lower(),
                release=release,
            )
        )
    return cards


def attribute_matrix(
    cards: Sequence[ModelCard],
    price: np.ndarray,
    names: Sequence[str],
    reference: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    """``(n_arms, k)`` arm features and their column names.

    Parameters
    ----------
    cards:
        One card per arm, in arm order.
    price:
        ``(n_arms,)`` known price per arm, any positive unit.
    names:
        Attributes to include, from :data:`ATTRIBUTES`. ``const`` is never
        standardised.
    reference:
        ``(n_arms,)`` boolean mask of the models already in the pool. Scaling
        and imputation use these rows only.
    """
    unknown = [n for n in names if n not in ATTRIBUTES]
    if unknown:
        raise ValueError(f"unknown attributes {unknown}; choose from {ATTRIBUTES}")
    price = np.asarray(price, dtype=np.float64)
    reference = np.asarray(reference, dtype=bool)
    k = len(cards)
    if price.shape != (k,) or reference.shape != (k,):
        raise ValueError("price and reference need one entry per card")
    if not reference.any():
        raise ValueError("attribute_matrix needs at least one reference model")
    if np.any(price <= 0):
        raise ValueError("prices must be positive to take logs")

    columns: list[np.ndarray] = []
    labels: list[str] = []
    for name in names:
        if name == "const":
            columns.append(np.ones(k))
            labels.append("const")
        elif name == "log_price":
            columns.append(np.log(price))
            labels.append("log_price")
        elif name == "closed":
            columns.append(np.array([0.0 if c.open_weights else 1.0 for c in cards]))
            labels.append("closed")
        elif name == "log_params":
            columns.append(_log_params(cards, reference))
            labels.append("log_params")
        elif name == "code":
            columns.append(np.array([1.0 if c.code_tuned else 0.0 for c in cards]))
            labels.append("code")
        elif name == "release":
            columns.append(np.array([c.release_months for c in cards]))
            labels.append("release")
        elif name == "provider":
            for provider in sorted({c.provider for c in cards}):
                columns.append(np.array([1.0 if c.provider == provider else 0.0 for c in cards]))
                labels.append(f"provider={provider}")

    W = np.column_stack(columns) if columns else np.zeros((k, 0))
    for j, label in enumerate(labels):
        if label == "const":
            continue
        ref = W[reference, j]
        sd = float(ref.std())
        if sd < 1e-12:
            W[:, j] = 0.0
        else:
            W[:, j] = (W[:, j] - float(ref.mean())) / sd
    return W, labels


def _log_params(cards: Sequence[ModelCard], reference: np.ndarray) -> np.ndarray:
    """Log size, with undisclosed sizes set to the reference open models' mean.

    The imputed value is a placeholder. Pair ``log_params`` with ``closed`` so
    the regression can learn how closed models differ instead of trusting it.
    """
    known = [
        math.log(c.params_b)
        for c, ref in zip(cards, reference, strict=True)
        if ref and c.params_b is not None
    ]
    fill = float(np.mean(known)) if known else 0.0
    return np.array([fill if c.params_b is None else math.log(c.params_b) for c in cards])
