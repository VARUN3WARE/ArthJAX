"""Timed intervention API tests."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from arthjax import EconomyConfig, init_state, simulate
from arthjax.interventions import (
    Intervention,
    apply_intervention,
    simulate_with_interventions,
)
from arthjax.interventions.core import apply_intervention_at
from arthjax.interventions.schedule import (
    build_magnitude_schedule,
    parse_intervention_specs,
)
from arthjax.simulation.step import make_step_jit


@pytest.fixture
def tiny_cfg():
    return EconomyConfig(
        num_households=20,
        num_companies=10,
        num_sectors=5,
        default_num_steps=80,
        default_seed=11,
        shock_prob=0.0,
    )


def test_apply_intervention_credit_raises_stress(tiny_cfg):
    key = jr.PRNGKey(0)
    state = init_state(tiny_cfg, key)
    before = float(state["credit_stress_index"])
    state = apply_intervention(state, "credit", 0.5, tiny_cfg)
    assert float(state["credit_stress_index"]) > before


def test_apply_intervention_at_respects_time(tiny_cfg):
    key = jr.PRNGKey(1)
    state = init_state(tiny_cfg, key)
    before = float(state["oil_price_index"])
    state = apply_intervention_at(state, t=50, kind="oil", magnitude=0.8, cfg=tiny_cfg)
    assert float(state["oil_price_index"]) == pytest.approx(before)
    state["time_step"] = jnp.array(50, dtype=jnp.int32)
    state = apply_intervention_at(state, t=50, kind="oil", magnitude=0.8, cfg=tiny_cfg)
    assert float(state["oil_price_index"]) > before


def test_schedule_accumulates_magnitudes():
    ivs = [
        Intervention(10, "credit", 0.2),
        Intervention(10, "credit", 0.1),
        Intervention(20, "oil", 0.5),
    ]
    sched = build_magnitude_schedule(ivs, num_steps=30)
    assert float(sched[1, 10]) == pytest.approx(0.3)
    assert float(sched[0, 20]) == pytest.approx(0.5)
    assert float(sched[0, 10]) == pytest.approx(0.0)


def test_simulate_with_interventions_diverges(tiny_cfg):
    key = jr.PRNGKey(42)
    _, init_key = jr.split(key)
    state = init_state(tiny_cfg, init_key)
    steps = 80
    ivs = [Intervention(t=30, kind="credit", magnitude=0.6)]

    _, m_base = simulate(
        state, steps, key, cfg=tiny_cfg, step_jit=make_step_jit(tiny_cfg)
    )
    _, m_iv = simulate_with_interventions(state, steps, key, ivs, cfg=tiny_cfg)

    base = jax.tree.map(np.array, m_base)
    iv = jax.tree.map(np.array, m_iv)
    assert np.all(np.isfinite(iv["gdp"]))
    # After intervention, credit stress path should differ
    assert not np.allclose(base["credit_stress"][31:], iv["credit_stress"][31:], atol=1e-5)


def test_parse_intervention_specs():
    ivs = parse_intervention_specs(["200:credit:0.4", "100:oil:0.25"])
    assert len(ivs) == 2
    assert ivs[0].t == 200 and ivs[0].kind == "credit"
    with pytest.raises(ValueError):
        parse_intervention_specs(["bad"])
