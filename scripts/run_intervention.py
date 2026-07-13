#!/usr/bin/env python3
"""Compare baseline vs timed intervention(s) on the same seed."""

from __future__ import annotations

import argparse
import os
import time

import jax
import jax.random as jr
import numpy as np

from arthjax import EconomyConfig, __version__, init_state, simulate
from arthjax.interventions import INTERVENTION_KINDS, Intervention, simulate_with_interventions
from arthjax.interventions.schedule import parse_intervention_specs
from arthjax.scenarios import apply_scenario_to_state, resolve_scenario
from arthjax.simulation.step import make_step_jit
from arthjax.viz.output import DEFAULT_PLOTS_DIR, resolve_output_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ArthJAX timed intervention counterfactual"
    )
    parser.add_argument(
        "--at",
        type=int,
        default=200,
        help="Timestep for single intervention (ignored if --intervention given)",
    )
    parser.add_argument(
        "--kind",
        type=str,
        default="credit",
        choices=list(INTERVENTION_KINDS),
    )
    parser.add_argument("--magnitude", type=float, default=0.4)
    parser.add_argument(
        "--intervention",
        action="append",
        default=[],
        metavar="T:KIND:MAG",
        help="Repeatable spec, e.g. 150:oil:0.5 (overrides --at/--kind/--magnitude)",
    )
    parser.add_argument("--scenario", type=str, default="baseline")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_PLOTS_DIR)
    args = parser.parse_args()

    if args.intervention:
        interventions = parse_intervention_specs(args.intervention)
    else:
        interventions = [
            Intervention(t=args.at, kind=args.kind, magnitude=args.magnitude)
        ]

    if args.quick:
        base = EconomyConfig(
            num_households=20,
            num_companies=10,
            num_sectors=5,
            default_num_steps=args.steps,
            default_seed=args.seed,
        )
    else:
        base = EconomyConfig(default_num_steps=args.steps, default_seed=args.seed)

    cfg, preset = resolve_scenario(args.scenario, base)
    key = jr.PRNGKey(args.seed)
    _, init_key = jr.split(key)
    state = init_state(cfg, init_key)
    state = apply_scenario_to_state(state, preset, cfg)

    print(f"ArthJAX v{__version__} — intervention counterfactual")
    print(f"  scenario={args.scenario}  seed={args.seed}  steps={args.steps}")
    for iv in interventions:
        print(f"  fire t={iv.t}  kind={iv.kind}  magnitude={iv.magnitude:g}")

    t0 = time.time()
    step_jit = make_step_jit(cfg)
    _, metrics_base = simulate(state, args.steps, key, cfg=cfg, step_jit=step_jit)
    _, metrics_iv = simulate_with_interventions(
        state, args.steps, key, interventions, cfg=cfg
    )
    elapsed = time.time() - t0

    base_np = jax.tree.map(np.array, metrics_base)
    iv_np = jax.tree.map(np.array, metrics_iv)

    print(f"Done in {elapsed:.2f}s")
    print(
        f"Final unemployment  baseline={base_np['unemployment'][-1]*100:.2f}%  "
        f"intervened={iv_np['unemployment'][-1]*100:.2f}%"
    )
    print(
        f"Final credit stress baseline={base_np['credit_stress'][-1]*100:.2f}%  "
        f"intervened={iv_np['credit_stress'][-1]*100:.2f}%"
    )
    print(
        f"Final GDP           baseline={base_np['gdp'][-1]:.0f}  "
        f"intervened={iv_np['gdp'][-1]:.0f}"
    )

    if args.plot:
        from arthjax.viz.plots import plot_intervention_counterfactual

        out = resolve_output_dir(args.output_dir)
        path = os.path.join(out, "intervention_counterfactual.png")
        label = "+".join(f"{iv.kind}@{iv.t}" for iv in interventions)
        plot_intervention_counterfactual(
            base_np,
            iv_np,
            interventions,
            path,
            burn=cfg.plot_burn_in,
            label_intervened=label,
        )
        print(f"Plot saved to {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
