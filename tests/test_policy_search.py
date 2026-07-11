"""Taylor-rule policy grid search tests."""

import pytest

from arthjax import EconomyConfig
from arthjax.policy.search import (
    OBJECTIVE_NAMES,
    QUICK_POLICY_SEARCH_GRID,
    coarse_policy_search,
    score_policy_run,
)


@pytest.fixture
def tiny_cfg():
    return EconomyConfig(
        num_households=20,
        num_companies=10,
        num_sectors=5,
        default_num_steps=80,
        default_seed=7,
    )


def test_score_policy_run_balanced_finite(tiny_cfg):
    metrics = {
        "inflation": __import__("numpy").ones(100) * 0.03,
        "unemployment": __import__("numpy").ones(100) * 0.05,
        "gdp": __import__("numpy").ones(100) * 800.0,
    }
    score = score_policy_run(metrics, tiny_cfg, "balanced", burn=25)
    assert score >= 0.0
    assert __import__("numpy").isfinite(score)


def test_coarse_policy_search_ranks(tiny_cfg):
    result = coarse_policy_search(
        tiny_cfg,
        objective="balanced",
        steps=80,
        seed=tiny_cfg.default_seed,
        param_grid=QUICK_POLICY_SEARCH_GRID,
    )
    assert result.trials
    assert result.best.score <= result.baseline.score + 1e-9
    assert result.best.score == result.trials[0].score
    scores = [t.score for t in result.trials]
    assert scores == sorted(scores)


@pytest.mark.parametrize("objective", list(OBJECTIVE_NAMES))
def test_all_objectives_run(tiny_cfg, objective):
    result = coarse_policy_search(
        tiny_cfg,
        objective=objective,
        steps=60,
        seed=3,
        param_grid={"taylor_inflation_coef": (0.75, 1.45)},
    )
    assert result.best is not None
    assert __import__("numpy").isfinite(result.best.score)
