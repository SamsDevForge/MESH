# SPDX-License-Identifier: Apache-2.0
"""Command-line entry points for the MESH simulation package."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="MESH computational research")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="write study tables and mathematical checks")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    analyze = commands.add_parser("analyze", help="render the six figures from study tables")
    analyze.add_argument("--run", type=Path, required=True)
    demo = commands.add_parser("demo", help="serve the interactive demonstration on loopback")
    demo.add_argument("--port", type=int, default=8765)
    pilot = commands.add_parser("agent-pilot", help="trace agent encounters and pilot EXP04.1")
    pilot.add_argument("--config", type=Path, required=True)
    pilot.add_argument("--out", type=Path, required=True)
    mechanisms = commands.add_parser("mechanisms", help="run milestone 3 component and control studies")
    mechanisms.add_argument("--config", type=Path, required=True)
    mechanisms.add_argument("--out", type=Path, required=True)
    reciprocal = commands.add_parser("reciprocal", help="compare P04 forecasts on unseen interventions")
    reciprocal.add_argument("--config", type=Path, required=True)
    reciprocal.add_argument("--out", type=Path, required=True)
    reciprocal.add_argument("--refinement-budget", type=int, help="override the equal budget for a sensitivity run")
    reciprocal.add_argument("--generator-evaluation", type=float, help="change the synthetic action coupling")
    extensions = commands.add_parser("extensions", help="run lag, persistence, and perception studies")
    extensions.add_argument("--config", type=Path, required=True)
    extensions.add_argument("--out", type=Path, required=True)
    survival = commands.add_parser("uv-survival", help="pilot heritable near-match avoidance in three synthetic species")
    survival.add_argument("--config", type=Path, required=True)
    survival.add_argument("--out", type=Path, required=True)
    controls = commands.add_parser("uv-survival-controls", help="compare near-match avoidance with matched caution")
    controls.add_argument("--config", type=Path, required=True)
    controls.add_argument("--out", type=Path, required=True)
    ecology = commands.add_parser("uv-survival-ecology", help="test the survival rule in alternative ecologies")
    ecology.add_argument("--config", type=Path, required=True)
    ecology.add_argument("--out", type=Path, required=True)
    ecology.add_argument("--workers", type=int, default=1)
    audit = commands.add_parser("uv-survival-audit", help="recalculate the follow-up results from event records")
    audit.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "run":
            from .study import run_study
            run_study(args.config, args.out)
            print(f"Completed S0 study: {args.out}")
        elif args.command == "analyze":
            from .plots import render
            render(args.run)
            print(f"Rendered S0 figures: {args.run / 'figures'}")
        elif args.command == "demo":
            from .demo import serve
            serve(args.port)
        elif args.command == "agent-pilot":
            from .agent_pilot import run_pilot
            run_pilot(args.config, args.out)
            print(f"Completed agent trace and EXP04.1 pilot: {args.out}")
        elif args.command == "mechanisms":
            from .mechanisms import run_mechanisms
            run_mechanisms(args.config, args.out)
            print(f"Completed milestone 3 component studies: {args.out}")
        elif args.command == "reciprocal":
            from .reciprocal_study import run_reciprocal
            run_reciprocal(args.config, args.out, args.refinement_budget, args.generator_evaluation)
            print(f"Completed milestone 4 reciprocal comparison: {args.out}")
        elif args.command == "extensions":
            from .extensions import run_extensions
            run_extensions(args.config, args.out)
            print(f"Completed milestone 5 extension studies: {args.out}")
        elif args.command == "uv-survival":
            from .uv_survival import run_study
            run_study(args.config, args.out)
            print(f"Completed EXP06.3 survival pilot: {args.out}")
        elif args.command == "uv-survival-controls":
            from .uv_controls import run_controls
            run_controls(args.config, args.out)
            print(f"Completed EXP06.3 behavior controls: {args.out}")
        elif args.command == "uv-survival-ecology":
            from .uv_ecology import run_followup
            run_followup(args.config, args.out, args.workers)
            print(f"Completed EXP06.3 ecology comparisons: {args.out}")
        else:
            from .uv_ecology_audit import audit
            audit(args.run)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"mesh-sim: {error}\n")


if __name__ == "__main__":
    main()
