"""Bake intervention schedules into a JIT simulation step."""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import jit, lax

from arthjax.agents.banks import update_banks
from arthjax.agents.companies import update_companies
from arthjax.agents.households import update_households
from arthjax.config import EconomyConfig, DEFAULT_CONFIG
from arthjax.contagion import apply_contagion
from arthjax.interventions.core import (
    INTERVENTION_KINDS,
    Intervention,
    apply_intervention,
    kind_index,
)
from arthjax.macro import apply_macro_feedback
from arthjax.markets import update_markets
from arthjax.metrics import compute_metrics
from arthjax.shocks import apply_shocks


def build_magnitude_schedule(
    interventions: Sequence[Intervention],
    num_steps: int,
) -> jnp.ndarray:
    """Return shape (n_kinds, num_steps) magnitudes indexed by time_step."""
    n_kinds = len(INTERVENTION_KINDS)
    schedule = jnp.zeros((n_kinds, num_steps), dtype=jnp.float32)
    for item in interventions:
        if item.t >= num_steps:
            continue
        k = kind_index(item.kind)
        schedule = schedule.at[k, item.t].add(float(item.magnitude))
    return schedule


def _apply_schedule_at_t(
    state: Dict,
    schedule: jnp.ndarray,
    cfg: EconomyConfig,
) -> Dict:
    """Apply all non-zero scheduled magnitudes at the current time_step."""
    t = state["time_step"]
    # Clamp index for safety near end of run
    t_idx = jnp.clip(t, 0, schedule.shape[1] - 1)
    mags = schedule[:, t_idx]

    for i, kind in enumerate(INTERVENTION_KINDS):
        state = apply_intervention(state, kind, mags[i], cfg)
    return state


def make_step_with_interventions(
    cfg: EconomyConfig,
    interventions: Sequence[Intervention],
    num_steps: int,
) -> Callable:
    """Build a step that fires scheduled interventions after random shocks."""
    schedule = build_magnitude_schedule(interventions, num_steps)

    def step(state: Dict, key: jax.random.PRNGKey) -> Tuple[Dict, Dict]:
        key, *subkeys = jr.split(key, 10)

        state, total_demand = update_households(
            state, state["company_log_price"], subkeys[0], cfg
        )
        state = update_companies(state, total_demand, subkeys[1], cfg)
        state = update_banks(state, cfg)
        state = update_markets(state, subkeys[2], cfg)
        state = apply_shocks(state, subkeys[3], cfg)
        state = _apply_schedule_at_t(state, schedule, cfg)
        state = apply_contagion(state, cfg)
        state = apply_macro_feedback(state, cfg)
        metrics = compute_metrics(state, cfg)
        state["time_step"] = state["time_step"] + 1
        return state, metrics

    return jit(step)


def simulate_with_interventions(
    state: Dict,
    num_steps: int,
    key: jax.random.PRNGKey,
    interventions: Sequence[Intervention],
    cfg: EconomyConfig = DEFAULT_CONFIG,
) -> Tuple[Dict, Dict]:
    """Run ``lax.scan`` simulation with timed interventions."""
    step_jit = make_step_with_interventions(cfg, interventions, num_steps)

    def scan_fn(carry_state, scan_key):
        new_state, metrics = step_jit(carry_state, scan_key)
        return new_state, metrics

    keys = jr.split(key, num_steps)
    final_state, metrics_stacked = lax.scan(scan_fn, state, keys)

    initial_metrics = compute_metrics(state, cfg)
    metrics_history = jax.tree.map(
        lambda init_m, traj: jnp.concatenate(
            [jnp.expand_dims(init_m, 0), traj], axis=0
        ),
        initial_metrics,
        metrics_stacked,
    )
    return final_state, metrics_history


def parse_intervention_specs(specs: List[str]) -> List[Intervention]:
    """Parse CLI strings like ``200:credit:0.4`` into Intervention list."""
    out: List[Intervention] = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError(
                f"Bad intervention {spec!r}. Expected t:kind:magnitude "
                f"(e.g. 200:credit:0.4)"
            )
        t_s, kind, mag_s = parts
        out.append(Intervention(t=int(t_s), kind=kind, magnitude=float(mag_s)))
    return out
