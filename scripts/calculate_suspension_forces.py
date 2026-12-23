#!/usr/bin/env python3
"""Calculate double-wishbone reaction force magnitudes for the default setup."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from wwr_core.suspension import FORCE_LABELS, solve_reaction_forces  # noqa: E402
from suspension_plots import plot_reaction_geometry  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calculate suspension reaction forces and optionally plot the hardpoint geometry."
    )
    parser.add_argument(
        "--force",
        nargs=3,
        type=float,
        metavar=("FX", "FY", "FZ"),
        default=(0.0, 0.0, 2000.0),
        help="applied force vector in newtons (default: 0 0 2000)",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--plot", action="store_true", help="show the hardpoint plot window")
    parser.add_argument("--output", metavar="PATH", help="save the hardpoint plot to PATH (implies plotting)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        forces = solve_reaction_forces(force_vector=args.force)
        if args.plot or args.output:
            plot_reaction_geometry(output_path=args.output, show=args.plot and not args.output)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(dict(zip(FORCE_LABELS, forces)), indent=2))
    else:
        for label, force in zip(FORCE_LABELS, forces):
            print(f"{label} = {force:12.2f} N")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
