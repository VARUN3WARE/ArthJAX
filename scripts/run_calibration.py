#!/usr/bin/env python3
"""Coarse calibration to synthetic macro target profiles."""

from __future__ import annotations

import argparse
import time

from arthjax import EconomyConfig, __version__
from arthjax.calibration import (
    TARGET_PROFILE_NAMES,
    coarse_grid_search,
    get_target_profile,
)
from arthjax.calibration.fit import QUICK_CALIBRATION_PARAM_GRID


def _format_overrides(overrides: dict) -> str:
    if not overrides:
        return "(none — baseline config wins)"
    return ", ".join(f"{k}={v:g}" for k, v in sorted(overrides.items()))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ArthJAX coarse calibration to synthetic targets"
    )
    parser.add_argument(
        "--target",
        type=str,
        default="stable_macro",
        choices=list(TARGET_PROFILE_NAMES),
        help="Synthetic target profile",
    )
    parser.add_argument("--list", action="store_true", help="List target profiles")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Tiny economy + smaller grid for smoke runs",
    )
    args = parser.parse_args()

    if args.list:
        for name in TARGET_PROFILE_NAMES:
            profile = get_target_profile(name)
            print(f"{profile.name}: {profile.description}")
        return 0

    profile = get_target_profile(args.target)

    if args.quick:
        base = EconomyConfig(
            num_households=20,
            num_companies=10,
            num_sectors=5,
            default_num_steps=args.steps,
            default_seed=args.seed,
        )
        grid = QUICK_CALIBRATION_PARAM_GRID
    else:
        base = EconomyConfig(default_num_steps=args.steps, default_seed=args.seed)
        grid = None

    print(f"ArthJAX v{__version__} — calibration")
    print(f"  target={profile.name}  steps={args.steps}  seed={args.seed}")
    print(f"  {profile.description}")
    print()

    t0 = time.time()
    result = coarse_grid_search(
        profile,
        base,
        steps=args.steps,
        seed=args.seed,
        param_grid=grid,
    )
    elapsed = time.time() - t0

    print(f"Baseline loss: {result.baseline_loss:.4f}")
    print(f"Best loss:     {result.best_loss:.4f}  ({len(result.trials)} trials)")
    print(f"Best overrides: {_format_overrides(result.best_overrides)}")
    print(f"Done in {elapsed:.2f}s")
    print()
    print("Target vs baseline vs best:")
    for key, target in profile.values.items():
        base_val = result.baseline_observables.get(key)
        best_val = result.best_observables.get(key)
        if base_val is None or best_val is None:
            continue
        print(
            f"  {key:28s}  target={target:8.4f}  "
            f"baseline={base_val:8.4f}  best={best_val:8.4f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
