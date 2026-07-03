"""Observable summaries used for synthetic-target calibration."""

from __future__ import annotations

from typing import Dict

import numpy as np

from arthjax.benchmarks.stylized_facts import compute_stylized_facts

OBSERVABLE_NAMES = (
    "mean_unemployment",
    "mean_inflation",
    "gdp_step_downs",
    "vol_clustering",
    "phillips_slope",
    "unemployment_autocorr_lag5",
    "credit_stress_spike",
    "volatility_autocorr",
)


def extract_observables(metrics_np: dict, burn: int = 25) -> Dict[str, float]:
    """Pull scalar targets from a metrics history dict."""
    unemp = metrics_np["unemployment"][burn:]
    infl = metrics_np["inflation"][burn:]
    facts = compute_stylized_facts(metrics_np, burn=burn)

    out: Dict[str, float] = {
        "mean_unemployment": float(np.mean(unemp)),
        "mean_inflation": float(np.mean(infl)),
    }
    for key in (
        "gdp_step_downs",
        "vol_clustering",
        "phillips_slope",
        "unemployment_autocorr_lag5",
        "credit_stress_spike",
        "volatility_autocorr",
    ):
        if key in facts:
            out[key] = facts[key].value
    return out
