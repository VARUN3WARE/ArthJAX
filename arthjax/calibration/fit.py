"""Coarse grid search over a small set of EconomyConfig knobs."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Tuple

import jax
import jax.random as jr
import numpy as np

from arthjax.config import EconomyConfig, DEFAULT_CONFIG
from arthjax.calibration.observables import extract_observables
from arthjax.calibration.targets import TargetProfile
from arthjax.simulation.loop import simulate
from arthjax.simulation.step import make_step_jit
from arthjax.state import init_state

CALIBRATION_PARAM_GRID: Dict[str, Tuple[float, ...]] = {
    "shock_prob": (0.015, 0.025, 0.035),
    "growth_base": (0.02, 0.025, 0.03),
    "market_revert_rate": (0.025, 0.035, 0.045),
}

QUICK_CALIBRATION_PARAM_GRID: Dict[str, Tuple[float, ...]] = {
    "shock_prob": (0.02, 0.03),
    "growth_base": (0.022, 0.028),
    "market_revert_rate": (0.03, 0.04),
}


@dataclass(frozen=True)
class CalibrationTrial:
    overrides: Dict[str, float]
    loss: float
    observables: Dict[str, float]


@dataclass(frozen=True)
class CalibrationResult:
    profile: TargetProfile
    best_config: EconomyConfig
    best_loss: float
    best_observables: Dict[str, float]
    best_overrides: Dict[str, float]
    baseline_loss: float
    baseline_observables: Dict[str, float]
    trials: Tuple[CalibrationTrial, ...]


def calibration_loss(
    observed: Dict[str, float],
    profile: TargetProfile,
) -> float:
    """Weighted relative squared error against synthetic targets."""
    total = 0.0
    weight_sum = 0.0
    for key, target in profile.values.items():
        if key not in observed:
            continue
        weight = profile.weight_for(key)
        denom = abs(target) if abs(target) > 1e-6 else 1.0
        err = (observed[key] - target) / denom
        total += weight * err * err
        weight_sum += weight
    return total / max(weight_sum, 1e-8)


def _run_observables(
    cfg: EconomyConfig,
    steps: int,
    seed: int,
) -> Dict[str, float]:
    key = jr.PRNGKey(seed)
    key, init_key = jr.split(key)
    state = init_state(cfg, init_key)
    step_jit = make_step_jit(cfg)
    _, metrics = simulate(state, steps, key, cfg=cfg, step_jit=step_jit)
    metrics_np = jax.tree.map(np.array, metrics)
    return extract_observables(metrics_np, burn=cfg.plot_burn_in)


def _iter_grid(param_grid: Dict[str, Tuple[float, ...]]) -> Iterable[Dict[str, float]]:
    keys = list(param_grid.keys())
    value_lists = [param_grid[k] for k in keys]
    for combo in itertools.product(*value_lists):
        yield dict(zip(keys, combo))


def coarse_grid_search(
    profile: TargetProfile,
    base: EconomyConfig = DEFAULT_CONFIG,
    *,
    steps: int | None = None,
    seed: int = 42,
    param_grid: Dict[str, Tuple[float, ...]] | None = None,
) -> CalibrationResult:
    """Search a coarse Cartesian grid; return the lowest-loss config."""
    grid = param_grid or CALIBRATION_PARAM_GRID
    run_steps = steps if steps is not None else base.default_num_steps

    baseline_obs = _run_observables(base, run_steps, seed)
    baseline_loss = calibration_loss(baseline_obs, profile)

    trials: List[CalibrationTrial] = []
    best_loss = float("inf")
    best_overrides: Dict[str, float] = {}
    best_obs: Dict[str, float] = baseline_obs
    best_cfg = base

    for overrides in _iter_grid(grid):
        cfg = replace(base, **overrides)
        obs = _run_observables(cfg, run_steps, seed)
        loss = calibration_loss(obs, profile)
        trials.append(CalibrationTrial(overrides=overrides, loss=loss, observables=obs))
        if loss < best_loss:
            best_loss = loss
            best_overrides = overrides
            best_obs = obs
            best_cfg = cfg

    return CalibrationResult(
        profile=profile,
        best_config=best_cfg,
        best_loss=best_loss,
        best_observables=best_obs,
        best_overrides=best_overrides,
        baseline_loss=baseline_loss,
        baseline_observables=baseline_obs,
        trials=tuple(trials),
    )
