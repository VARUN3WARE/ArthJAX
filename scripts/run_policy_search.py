#!/usr/bin/env python3
"""Explore Taylor-rule coefficient space via coarse grid search."""

from __future__ import annotations

import argparse
import os
import time

from arthjax import EconomyConfig, __version__
from arthjax.policy.search import (
    OBJECTIVE_NAMES,
    QUICK_POLICY_SEARCH_GRID,
    coarse_policy_search,
)
from arthjax.viz.output import DEFAULT_PLOTS_DIR, resolve_output_dir


def _format_overrides(overrides: dict) -> str:
    if not overrides:
        return "(baseline defaults)"
    return ", ".join(f"{k}={v:g}" for k, v in sorted(overrides.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description="ArthJAX Taylor-rule policy search")
    parser.add_argument(
        "--objective",
        type=str,
        default="balanced",
        choices=list(OBJECTIVE_NAMES),
        help="Ranking objective (lower score wins)",
    )
    parser.add_argument("--scenario", type=str, default="baseline")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top", type=int, default=5, help="Print top-N configs")
    parser.add_argument("--quick", action="store_true", help="Tiny economy + smaller grid")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_PLOTS_DIR)
    args = parser.parse_args()

    if args.quick:
        base = EconomyConfig(
            num_households=20,
            num_companies=10,
            num_sectors=5,
            default_num_steps=args.steps,
            default_seed=args.seed,
        )
        grid = QUICK_POLICY_SEARCH_GRID
    else:
        base = EconomyConfig(default_num_steps=args.steps, default_seed=args.seed)
        grid = None

    print(f"ArthJAX v{__version__} — policy search")
    print(f"  objective={args.objective}  scenario={args.scenario}")
    print(f"  steps={args.steps}  seed={args.seed}")
    print()

    t0 = time.time()
    result = coarse_policy_search(
        base,
        objective=args.objective,
        steps=args.steps,
        seed=args.seed,
        scenario=args.scenario,
        param_grid=grid,
    )
    elapsed = time.time() - t0

    print(f"Baseline score: {result.baseline.score:.4f}")
    print(f"Best score:     {result.best.score:.4f}  ({len(result.trials)} trials)")
    print(f"Best overrides: {_format_overrides(result.best.overrides)}")
    print(
        f"  mean unemp={result.best.mean_unemployment*100:.2f}%  "
        f"infl={result.best.mean_inflation*100:.2f}%  "
        f"gdp={result.best.mean_gdp:.0f}"
    )
    print(f"Done in {elapsed:.2f}s")
    print()
    print(f"Top {min(args.top, len(result.trials))} configs:")
    for i, trial in enumerate(result.trials[: args.top], 1):
        print(
            f"  {i}. score={trial.score:.4f}  "
            f"unemp={trial.mean_unemployment*100:.2f}%  "
            f"infl={trial.mean_inflation*100:.2f}%  "
            f"{_format_overrides(trial.overrides)}"
        )

    if args.plot:
        from arthjax.viz.plots import plot_policy_search

        out = resolve_output_dir(args.output_dir)
        path = os.path.join(out, "policy_search.png")
        plot_policy_search(result, path)
        print(f"Plot saved to {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
