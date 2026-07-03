"""Named synthetic target profiles (not real-data calibration)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

TARGET_PROFILE_NAMES: Tuple[str, ...] = ("stable_macro", "high_stress")


@dataclass(frozen=True)
class TargetProfile:
    """Weighted synthetic targets for coarse parameter search."""

    name: str
    description: str
    values: Dict[str, float]
    weights: Dict[str, float] = field(default_factory=dict)

    def weight_for(self, key: str) -> float:
        return self.weights.get(key, 1.0)


def _stable_macro() -> TargetProfile:
    """Default-economy stylized macro (seed 42, 600 steps, CPU)."""
    return TargetProfile(
        name="stable_macro",
        description="Moderate unemployment/inflation with typical stylized facts.",
        values={
            "mean_unemployment": 0.055,
            "mean_inflation": 0.071,
            "gdp_step_downs": 2.0,
            "vol_clustering": 11.5,
            "phillips_slope": -0.83,
            "unemployment_autocorr_lag5": 0.99,
            "credit_stress_spike": 0.15,
            "volatility_autocorr": 0.86,
        },
        weights={
            "mean_unemployment": 2.0,
            "mean_inflation": 2.0,
            "phillips_slope": 1.5,
            "vol_clustering": 1.0,
            "credit_stress_spike": 1.0,
            "volatility_autocorr": 0.5,
            "gdp_step_downs": 0.25,
            "unemployment_autocorr_lag5": 0.25,
        },
    )


def _high_stress() -> TargetProfile:
    """Elevated credit stress and volatility — crisis-prone toy economy."""
    return TargetProfile(
        name="high_stress",
        description="Higher credit spikes, more GDP step-downs, stronger vol clustering.",
        values={
            "mean_unemployment": 0.062,
            "mean_inflation": 0.078,
            "gdp_step_downs": 4.0,
            "vol_clustering": 18.0,
            "phillips_slope": -1.1,
            "unemployment_autocorr_lag5": 0.99,
            "credit_stress_spike": 0.24,
            "volatility_autocorr": 0.90,
        },
        weights={
            "credit_stress_spike": 2.5,
            "vol_clustering": 2.0,
            "gdp_step_downs": 1.5,
            "mean_unemployment": 1.5,
            "mean_inflation": 1.0,
            "phillips_slope": 1.0,
            "volatility_autocorr": 1.0,
            "unemployment_autocorr_lag5": 0.25,
        },
    )


_PROFILES: Dict[str, TargetProfile] = {
    "stable_macro": _stable_macro(),
    "high_stress": _high_stress(),
}


def get_target_profile(name: str) -> TargetProfile:
    key = name.lower().strip()
    if key not in _PROFILES:
        raise ValueError(
            f"Unknown target profile {name!r}. "
            f"Choose from: {', '.join(TARGET_PROFILE_NAMES)}"
        )
    return _PROFILES[key]
