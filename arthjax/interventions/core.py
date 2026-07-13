"""Apply a single named intervention to economy state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import jax.numpy as jnp

from arthjax.config import EconomyConfig, DEFAULT_CONFIG

INTERVENTION_KINDS: Tuple[str, ...] = (
    "oil",
    "credit",
    "demand",
    "rate",
    "sentiment",
)

_KIND_TO_IDX = {name: i for i, name in enumerate(INTERVENTION_KINDS)}


@dataclass(frozen=True)
class Intervention:
    """Fire a shock of `kind` with `magnitude` when time_step == t."""

    t: int
    kind: str
    magnitude: float

    def __post_init__(self) -> None:
        key = self.kind.lower().strip()
        if key not in _KIND_TO_IDX:
            raise ValueError(
                f"Unknown intervention kind {self.kind!r}. "
                f"Choose from: {', '.join(INTERVENTION_KINDS)}"
            )
        if self.t < 0:
            raise ValueError(f"Intervention time must be >= 0, got {self.t}")
        object.__setattr__(self, "kind", key)


def kind_index(kind: str) -> int:
    key = kind.lower().strip()
    if key not in _KIND_TO_IDX:
        raise ValueError(
            f"Unknown intervention kind {kind!r}. "
            f"Choose from: {', '.join(INTERVENTION_KINDS)}"
        )
    return _KIND_TO_IDX[key]


def apply_intervention(
    state: Dict,
    kind: str,
    magnitude: float,
    cfg: EconomyConfig = DEFAULT_CONFIG,
) -> Dict:
    """Immediately apply a named shock to `state` (mutates and returns state)."""
    mag = jnp.asarray(magnitude, dtype=jnp.float32)
    idx = kind_index(kind)

    # Oil spike: raise oil index, inflation, energy demand
    oil_on = idx == 0
    oil_mag = jnp.where(oil_on, mag, 0.0)
    state["oil_price_index"] = jnp.clip(
        state["oil_price_index"] * (1.0 + oil_mag),
        cfg.oil_index_min,
        cfg.oil_index_max,
    )
    state["inflation"] = jnp.clip(
        state["inflation"] + oil_mag * 0.03, 0.0, 0.2
    )
    state["demand_shock_vector"] = state["demand_shock_vector"].at[0].add(
        oil_mag * 0.5
    )

    # Credit stress
    credit_on = idx == 1
    credit_mag = jnp.where(credit_on, mag, 0.0)
    state["credit_stress_index"] = jnp.clip(
        state["credit_stress_index"] + credit_mag * 0.3, 0.0, 1.0
    )
    state["interest_rate"] = jnp.clip(
        state["interest_rate"] + credit_mag * 0.02, cfg.rate_min, cfg.rate_max
    )

    # Sector demand shock (uniform across sectors)
    demand_on = idx == 2
    demand_mag = jnp.where(demand_on, mag, 0.0)
    state["demand_shock_vector"] = state["demand_shock_vector"] + demand_mag

    # Policy rate shock (positive = hike)
    rate_on = idx == 3
    rate_mag = jnp.where(rate_on, mag, 0.0)
    state["interest_rate"] = jnp.clip(
        state["interest_rate"] + rate_mag * 0.04, cfg.rate_min, cfg.rate_max
    )

    # Sentiment hit (magnitude > 0 lowers sentiment)
    sent_on = idx == 4
    sent_mag = jnp.where(sent_on, mag, 0.0)
    state["sentiment_index"] = jnp.clip(
        state["sentiment_index"] - sent_mag * 0.2, 0.1, 0.9
    )

    # Shared sentiment penalty for oil/credit (matches random shock flavor)
    shared = jnp.where(oil_on | credit_on, mag * 0.1, 0.0)
    state["sentiment_index"] = jnp.clip(
        state["sentiment_index"] - shared, 0.1, 0.9
    )

    return state


def apply_intervention_at(
    state: Dict,
    t: int,
    kind: str,
    magnitude: float,
    cfg: EconomyConfig = DEFAULT_CONFIG,
) -> Dict:
    """Apply intervention only when ``state['time_step'] == t``; else no-op."""
    active = state["time_step"] == jnp.asarray(t, dtype=state["time_step"].dtype)
    # Branch-free: zero magnitude when inactive
    mag = jnp.where(active, jnp.asarray(magnitude, dtype=jnp.float32), 0.0)
    return apply_intervention(state, kind, mag, cfg)
