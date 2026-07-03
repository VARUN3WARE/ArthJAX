"""Train multiple world models and summarize rollout uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import jax
import jax.random as jr
import numpy as np

from arthjax.config import EconomyConfig
from arthjax.world_model.data import StateNormalizer
from arthjax.world_model.rollout import rollout_learned
from arthjax.world_model.train import train_world_model


@dataclass(frozen=True)
class EnsembleRollout:
    """Macro (or full-state) rollouts across ensemble members."""

    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    members: np.ndarray
    lower_pct: float = 10.0
    upper_pct: float = 90.0


def train_world_model_ensemble(
    initial_state: dict,
    step_jit,
    cfg: EconomyConfig,
    key: jax.random.PRNGKey,
    ensemble_size: int = 3,
    macro_only: bool | None = None,
) -> Tuple[List[dict], List[StateNormalizer], List[List[float]]]:
    """Train `ensemble_size` models with independent RNG streams."""
    if ensemble_size < 1:
        raise ValueError("ensemble_size must be >= 1")

    params_list: List[dict] = []
    normalizers: List[StateNormalizer] = []
    losses_list: List[List[float]] = []

    for _ in range(ensemble_size):
        key, train_key = jr.split(key)
        params, normalizer, losses = train_world_model(
            initial_state,
            step_jit,
            cfg,
            train_key,
            macro_only=macro_only,
        )
        params_list.append(params)
        normalizers.append(normalizer)
        losses_list.append(losses)

    return params_list, normalizers, losses_list


def rollout_ensemble(
    params_list: Sequence[dict],
    normalizers: Sequence[StateNormalizer],
    initial: np.ndarray,
    cfg: EconomyConfig,
    num_steps: int | None = None,
    macro_only: bool | None = None,
    lower_pct: float = 10.0,
    upper_pct: float = 90.0,
) -> EnsembleRollout:
    """Run one rollout per ensemble member; return mean and percentile bands."""
    if len(params_list) != len(normalizers):
        raise ValueError("params_list and normalizers length mismatch")
    if not params_list:
        raise ValueError("ensemble must have at least one member")

    members = []
    for params, normalizer in zip(params_list, normalizers):
        traj = rollout_learned(
            params,
            initial,
            normalizer,
            cfg,
            num_steps=num_steps,
            macro_only=macro_only,
        )
        members.append(traj)

    stack = np.stack(members, axis=0)
    return EnsembleRollout(
        mean=np.mean(stack, axis=0),
        lower=np.percentile(stack, lower_pct, axis=0),
        upper=np.percentile(stack, upper_pct, axis=0),
        members=stack,
        lower_pct=lower_pct,
        upper_pct=upper_pct,
    )
