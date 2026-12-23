#!/usr/bin/env python3
"""Resolve double-wishbone reaction forces along the x, y, and z axes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from wwr_core.suspension import (  # noqa: E402
    DEFAULT_ANGLES_DEG,
    FORCE_LABELS,
    resolve_forces,
    solve_reaction_forces,
)
from suspension_plots import plot_reaction_geometry  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calculate suspension reaction forces resolved along x, y, and z axes."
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
        magnitudes = solve_reaction_forces(force_vector=args.force)
        resolved = resolve_forces(magnitudes, DEFAULT_ANGLES_DEG)
        if args.plot or args.output:
            plot_reaction_geometry(output_path=args.output, show=args.plot and not args.output)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        payload = {
            label: {
                "magnitude_n": magnitude,
                "x_n": vector[0],
                "y_n": vector[1],
                "z_n": vector[2],
            }
            for label, magnitude, vector in zip(FORCE_LABELS, magnitudes, resolved)
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"{'force':<6} {'magnitude (N)':>14} {'x (N)':>12} {'y (N)':>12} {'z (N)':>12}")
        for label, magnitude, vector in zip(FORCE_LABELS, magnitudes, resolved):
            print(
                f"{label:<6} {magnitude:14.2f} {vector[0]:12.2f} "
                f"{vector[1]:12.2f} {vector[2]:12.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
