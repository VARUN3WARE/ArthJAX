"""Synthetic-target calibration tests."""

import jax
import jax.random as jr
import numpy as np
import pytest

from arthjax import EconomyConfig, init_state, simulate
from arthjax.calibration import (
    calibration_loss,
    coarse_grid_search,
    extract_observables,
    get_target_profile,
)
from arthjax.calibration.fit import QUICK_CALIBRATION_PARAM_GRID
from arthjax.simulation.step import make_step_jit


@pytest.fixture
def tiny_metrics():
    cfg = EconomyConfig(
        num_households=20,
        num_companies=10,
        num_sectors=5,
        default_num_steps=120,
        default_seed=7,
    )
    key = jr.PRNGKey(cfg.default_seed)
    state = init_state(cfg, jr.split(key)[0])
    _, mh = simulate(state, 120, key, cfg=cfg, step_jit=make_step_jit(cfg))
    return jax.tree.map(np.array, mh), cfg


def test_extract_observables_finite(tiny_metrics):
    metrics_np, cfg = tiny_metrics
    obs = extract_observables(metrics_np, burn=cfg.plot_burn_in)
    assert obs
    assert all(np.isfinite(v) for v in obs.values())


def test_calibration_loss_zero_on_exact_match():
    profile = get_target_profile("stable_macro")
    loss = calibration_loss(profile.values, profile)
    assert loss == pytest.approx(0.0, abs=1e-12)


def test_coarse_grid_search_runs_quick(tiny_metrics):
    _, cfg = tiny_metrics
    profile = get_target_profile("stable_macro")
    result = coarse_grid_search(
        profile,
        cfg,
        steps=120,
        seed=cfg.default_seed,
        param_grid=QUICK_CALIBRATION_PARAM_GRID,
    )
    assert result.best_loss <= result.baseline_loss
    assert result.trials
    assert np.isfinite(result.best_loss)


def test_target_profiles_registered():
    for name in ("stable_macro", "high_stress"):
        profile = get_target_profile(name)
        assert profile.name == name
        assert profile.values
