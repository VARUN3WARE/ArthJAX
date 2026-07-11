"""Coarse Taylor-rule grid search for policy exploration."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Sequence, Tuple

import jax
import jax.random as jr
import numpy as np

from arthjax.config import EconomyConfig, DEFAULT_CONFIG
from arthjax.scenarios import apply_scenario_to_state, resolve_scenario
from arthjax.simulation.loop import simulate
from arthjax.simulation.step import make_step_jit
from arthjax.state import init_state

POLICY_SEARCH_GRID: Dict[str, Tuple[float, ...]] = {
    "taylor_inflation_coef": (0.75, 1.0, 1.45),
    "taylor_unemployment_coef": (-0.55, -0.35, -0.22),
    "inflation_target": (0.02, 0.025, 0.032),
}

QUICK_POLICY_SEARCH_GRID: Dict[str, Tuple[float, ...]] = {
    "taylor_inflation_coef": (0.75, 1.45),
    "taylor_unemployment_coef": (-0.55, -0.22),
    "inflation_target": (0.02, 0.032),
}

OBJECTIVE_NAMES: Tuple[str, ...] = (
    "balanced",
    "low_unemployment",
    "low_inflation",
    "high_gdp",
)


@dataclass(frozen=True)
class PolicyTrial:
    overrides: Dict[str, float]
    score: float
    mean_gdp: float
    mean_inflation: float
    mean_unemployment: float
    mean_interest_rate: float
    final_gdp: float
    final_unemployment: float


@dataclass(frozen=True)
class PolicySearchResult:
    objective: str
    best: PolicyTrial
    trials: Tuple[PolicyTrial, ...]
    baseline: PolicyTrial


def _iter_grid(param_grid: Dict[str, Tuple[float, ...]]) -> Iterable[Dict[str, float]]:
    keys = list(param_grid.keys())
    for combo in itertools.product(*(param_grid[k] for k in keys)):
        yield dict(zip(keys, combo))


def score_policy_run(
    metrics_np: dict,
    cfg: EconomyConfig,
    objective: str,
    burn: int = 25,
) -> float:
    """Lower is better for all objectives."""
    infl = metrics_np["inflation"][burn:]
    unemp = metrics_np["unemployment"][burn:]
    gdp = metrics_np["gdp"][burn:]
    mean_infl = float(np.mean(infl))
    mean_unemp = float(np.mean(unemp))
    mean_gdp = float(np.mean(gdp))
    infl_gap = abs(mean_infl - cfg.inflation_target)
    unemp_gap = abs(mean_unemp - cfg.nairu)

    if objective == "balanced":
        return infl_gap + unemp_gap
    if objective == "low_unemployment":
        return mean_unemp
    if objective == "low_inflation":
        return infl_gap
    if objective == "high_gdp":
        return -mean_gdp
    raise ValueError(
        f"Unknown objective {objective!r}. Choose from: {', '.join(OBJECTIVE_NAMES)}"
    )


def _summarize_run(
    overrides: Dict[str, float],
    metrics_np: dict,
    cfg: EconomyConfig,
    objective: str,
    burn: int,
) -> PolicyTrial:
    burn_i = min(burn, max(0, len(metrics_np["gdp"]) - 1))
    return PolicyTrial(
        overrides=overrides,
        score=score_policy_run(metrics_np, cfg, objective, burn=burn_i),
        mean_gdp=float(np.mean(metrics_np["gdp"][burn_i:])),
        mean_inflation=float(np.mean(metrics_np["inflation"][burn_i:])),
        mean_unemployment=float(np.mean(metrics_np["unemployment"][burn_i:])),
        mean_interest_rate=float(np.mean(metrics_np["interest_rate"][burn_i:])),
        final_gdp=float(metrics_np["gdp"][-1]),
        final_unemployment=float(metrics_np["unemployment"][-1]),
    )


def run_policy_trial(
    overrides: Dict[str, float],
    base: EconomyConfig,
    *,
    steps: int,
    seed: int,
    scenario: str = "baseline",
    objective: str = "balanced",
    init_key=None,
) -> PolicyTrial:
    """Run one sim with Taylor-rule overrides; return scored trial."""
    cfg_scenario, preset = resolve_scenario(scenario, base)
    cfg = replace(cfg_scenario, **overrides) if overrides else cfg_scenario
    key = jr.PRNGKey(seed)
    if init_key is None:
        _, init_key = jr.split(key)
    state = init_state(cfg, init_key)
    state = apply_scenario_to_state(state, preset, cfg)
    step_jit = make_step_jit(cfg)
    _, metrics = simulate(state, steps, key, cfg=cfg, step_jit=step_jit)
    metrics_np = jax.tree.map(np.array, metrics)
    return _summarize_run(overrides, metrics_np, cfg, objective, cfg.plot_burn_in)


def coarse_policy_search(
    base: EconomyConfig = DEFAULT_CONFIG,
    *,
    objective: str = "balanced",
    steps: int | None = None,
    seed: int = 42,
    scenario: str = "baseline",
    param_grid: Dict[str, Sequence[float]] | None = None,
) -> PolicySearchResult:
    """Cartesian grid over Taylor-rule knobs; same seed for fair ranking."""
    if objective not in OBJECTIVE_NAMES:
        raise ValueError(
            f"Unknown objective {objective!r}. Choose from: {', '.join(OBJECTIVE_NAMES)}"
        )
    grid = {k: tuple(v) for k, v in (param_grid or POLICY_SEARCH_GRID).items()}
    run_steps = steps if steps is not None else base.default_num_steps
    key = jr.PRNGKey(seed)
    _, init_key = jr.split(key)

    baseline = run_policy_trial(
        {},
        base,
        steps=run_steps,
        seed=seed,
        scenario=scenario,
        objective=objective,
        init_key=init_key,
    )

    trials: List[PolicyTrial] = []
    best = baseline
    for overrides in _iter_grid(grid):
        trial = run_policy_trial(
            overrides,
            base,
            steps=run_steps,
            seed=seed,
            scenario=scenario,
            objective=objective,
            init_key=init_key,
        )
        trials.append(trial)
        if trial.score < best.score:
            best = trial

    ranked = tuple(sorted(trials, key=lambda t: t.score))
    return PolicySearchResult(
        objective=objective,
        best=best,
        trials=ranked,
        baseline=baseline,
    )
