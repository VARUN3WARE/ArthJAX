"""Long-horizon finite-metrics regression test."""

import jax
import numpy as np
import pytest

from arthjax import EconomyConfig, init_state, simulate
from arthjax.simulation.step import make_step_jit
from arthjax.state import METRIC_KEYS


@pytest.fixture
def tiny_cfg():
    return EconomyConfig(
        num_households=20,
        num_companies=10,
        num_sectors=5,
        num_commodities=4,
        num_currencies=2,
        default_num_steps=600,
    )


def test_full_horizon_metrics_finite(tiny_cfg):
    """All metrics stay finite over the default 600-step horizon."""
    num_steps = tiny_cfg.default_num_steps
    key = jax.random.PRNGKey(3)
    state = init_state(tiny_cfg, key)
    key, sim_key = jax.random.split(key)
    _, metrics_history = simulate(
        state, num_steps, sim_key, cfg=tiny_cfg, step_jit=make_step_jit(tiny_cfg)
    )
    assert set(metrics_history) == set(METRIC_KEYS)
    for key_name in METRIC_KEYS:
        values = np.asarray(metrics_history[key_name])
        assert values.shape == (num_steps + 1,), key_name
        bad = np.flatnonzero(~np.isfinite(values))
        assert bad.size == 0, f"{key_name}: non-finite at steps {bad[:5].tolist()}"
