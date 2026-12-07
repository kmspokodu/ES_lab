"""Run with python -m CVRP.experiments --help."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .protocol import load_plan, make_selection
from .reporting import summarize
from .runner import run_batch


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Reproducible CVRP experiment batches")
    commands = parser.add_subparsers(dest="command", required=True)
    selection = commands.add_parser("select", help="Create a frozen stratified selection; never overwrite")
    selection.add_argument("--seed", type=int, default=20261208)
    selection.add_argument("--output", type=Path, default=Path("experiments/selection.json"))
    for name in ("plan", "run"):
        command = commands.add_parser(name, help="Show plan without evaluations" if name == "plan" else "Run or resume a batch")
        command.add_argument("--config", type=Path, default=Path("experiments/config.json"))
        command.add_argument("--profile", choices=("smoke", "train", "test"), default="smoke")
        command.add_argument("--backend", choices=("python", "cpp"))
        if name == "run":
            command.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("summarize", help="Build descriptive tables and plots from saved runs")
    report.add_argument("--output", type=Path, required=True, help="Existing batch directory")
    args = parser.parse_args(argv)
    try:
        if args.command == "select":
            data = make_selection(args.seed)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            print(f"Saved selection: {args.output}; train=5, test=10, debug=1")
        elif args.command in ("plan", "run"):
            plan = load_plan(args.config, args.profile, args.backend)
            print(f'Profile: {plan["profile"]}; split: {plan["split"]}; runs: {len(plan["runs"])}')
            if args.command == "plan":
                print(json.dumps({"instances": list(dict.fromkeys(run["instance"] for run in plan["runs"])),
                                  "algorithms": list(dict.fromkeys(run["algorithm"] for run in plan["runs"])),
                                  "budgets": {run["instance"]: run["budget"] for run in plan["runs"]}}, indent=2))
            else:
                print(json.dumps(run_batch(plan, args.output), indent=2))
        else:
            print(json.dumps(summarize(args.output), indent=2))
        return 0
    except (ValueError, KeyError, TypeError, OSError, ImportError, NotImplementedError) as error:
        parser.exit(2, f"error: {error}\n")
    except KeyboardInterrupt:
        print("\nStopped. Completed runs are saved; repeat the same command to resume.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
