"""Onboarding strategies and the config grid that expands into them.

A :class:`Strategy` answers one question: what does the router do when a
model it has never seen joins the pool? It combines up to four independent
choices.

``prior``
    The newcomer's starting belief. ``zero`` keeps the policy's default
    (zero mean, ``ridge * I``), which is what every policy in RQ1-RQ3 does.
    ``optimistic`` assumes the best possible quality at the known price.
    ``attributes`` predicts the newcomer's weights from the models already in
    the pool, through their model-card attributes; ``attributes: [const]``
    is the plain average of the pool.
``probes`` / ``probe_budget``
    Run the newcomer on calibration queries first and condition the prior on
    the answers. ``probes`` fixes the count (``"all"`` uses the whole
    calibration split and serves as the informed reference). ``probe_budget``
    fixes the spend instead, in reward units: the router knows the price, so a
    cheap model gets many probes and an expensive one few. The spend is
    recorded either way.
``forced``
    Route the next this-many queries to the newcomer, on live traffic.
``ignore``
    Never route to the newcomer. The lower reference.

:func:`expand_grid` turns the YAML list of strategy specs into strategies.
Any list-valued field except ``attributes`` is swept, and ``attributes`` is
swept when it is a list of lists. Names are ``str.format`` templates over the
spec, so ``{name: "probe-{probes}", probes: [25, 50]}`` gives two strategies.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from typing import Any

from .cards import ATTRIBUTES

__all__ = ["PRIORS", "SOURCES", "Strategy", "expand_grid"]

PRIORS = ("zero", "optimistic", "attributes")
SOURCES = ("bandit", "calibration")


@dataclass(frozen=True)
class Strategy:
    """How to bring a new arm on board. See the module docstring."""

    name: str
    prior: str = "zero"
    attributes: tuple[str, ...] = ("const",)
    #: Pseudo-observations behind a non-zero prior mean.
    strength: float = 5.0
    #: Where the pool's weights come from for the attribute prior: the
    #: policy's own bandit estimates, or ridge fits on the calibration split.
    source: str = "bandit"
    #: Penalty on attribute coefficients in the attribute prior.
    map_ridge: float = 1.0
    #: Quality the optimistic prior assumes.
    best_quality: float = 1.0
    #: Probe queries; ``None`` means the whole calibration split.
    probes: int | None = 0
    #: Probe spend in reward units (``lam * normalised cost``); 0 disables it.
    probe_budget: float = 0.0
    stratified: bool = True
    forced: int = 0
    ignore: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a strategy needs a name")
        if self.prior not in PRIORS:
            raise ValueError(f"{self.name}: prior must be one of {PRIORS}, got {self.prior!r}")
        if self.source not in SOURCES:
            raise ValueError(f"{self.name}: source must be one of {SOURCES}, got {self.source!r}")
        object.__setattr__(self, "attributes", tuple(self.attributes))
        bad = [a for a in self.attributes if a not in ATTRIBUTES]
        if bad:
            raise ValueError(f"{self.name}: unknown attributes {bad}; choose from {ATTRIBUTES}")
        if self.prior == "attributes" and not self.attributes:
            raise ValueError(f"{self.name}: the attribute prior needs at least one attribute")
        if self.strength < 0 or self.map_ridge < 0:
            raise ValueError(f"{self.name}: strength and map_ridge must be non-negative")
        if self.probes is not None and self.probes < 0:
            raise ValueError(f"{self.name}: probes must be non-negative or 'all'")
        if self.probe_budget < 0:
            raise ValueError(f"{self.name}: probe_budget must be non-negative")
        if self.probe_budget and self.probes != 0:
            raise ValueError(f"{self.name}: set probes or probe_budget, not both")
        if self.forced < 0:
            raise ValueError(f"{self.name}: forced must be non-negative")
        if self.ignore and (self.prior != "zero" or self.uses_probes or self.forced):
            raise ValueError(f"{self.name}: ignore cannot be combined with a prior, probes or forced")

    @property
    def uses_probes(self) -> bool:
        return self.probes is None or self.probes > 0 or self.probe_budget > 0

    def spec(self) -> dict[str, Any]:
        """Plain-dict form, for hashing and result rows."""
        out = asdict(self)
        out["attributes"] = list(self.attributes)
        out["probes"] = "all" if self.probes is None else self.probes
        return out


_FIELDS = {f.name for f in fields(Strategy)}


def _coerce(spec: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(spec) - _FIELDS
    if unknown:
        raise ValueError(f"unknown strategy fields {sorted(unknown)}; allowed: {sorted(_FIELDS)}")
    out = dict(spec)
    probes = out.get("probes", 0)
    if isinstance(probes, str):
        if probes.strip().lower() != "all":
            raise ValueError(f"probes must be an integer or 'all', got {probes!r}")
        out["probes"] = None
    elif probes is not None:
        out["probes"] = int(probes)
    if "forced" in out:
        out["forced"] = int(out["forced"])
    if "attributes" in out:
        attrs = out["attributes"]
        out["attributes"] = (attrs,) if isinstance(attrs, str) else tuple(attrs)
    return out


def _sweep_axes(spec: Mapping[str, Any]) -> dict[str, list[Any]]:
    axes: dict[str, list[Any]] = {}
    for key, value in spec.items():
        if key == "name":
            continue
        if key == "attributes":
            if isinstance(value, list | tuple) and value and all(
                isinstance(v, list | tuple) for v in value
            ):
                axes[key] = [list(v) for v in value]
        elif isinstance(value, list | tuple):
            axes[key] = list(value)
    return axes


def _label(value: Any) -> str:
    if value is None:
        return "all"
    if isinstance(value, list | tuple):
        return "+".join(str(v) for v in value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def expand_grid(specs: Sequence[Mapping[str, Any]]) -> list[Strategy]:
    """Expand YAML strategy specs into a flat, uniquely named list."""
    out: list[Strategy] = []
    for raw in specs:
        if "name" not in raw:
            raise ValueError(f"strategy spec without a name: {dict(raw)}")
        axes = _sweep_axes(raw)
        keys = list(axes)
        combos = itertools.product(*(axes[k] for k in keys)) if keys else [()]
        for combo in combos:
            spec = dict(raw)
            spec.update(dict(zip(keys, combo, strict=True)))
            labels = {k: _label(v) for k, v in spec.items()}
            try:
                spec["name"] = str(raw["name"]).format(**labels)
            except KeyError as exc:
                raise ValueError(f"name template {raw['name']!r} uses unknown field {exc}") from exc
            if keys and spec["name"] == raw["name"]:
                raise ValueError(
                    f"strategy {raw['name']!r} sweeps {keys} but its name has no "
                    "template field, so the expanded strategies would share a name"
                )
            out.append(Strategy(**_coerce(spec)))
    names = [s.name for s in out]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"duplicate strategy names after expansion: {dupes}")
    return out
