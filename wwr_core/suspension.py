"""Pure-stdlib double-wishbone reaction force solver.

Coordinates are hardpoint positions in millimeters. Forces are in newtons.
The 6x6 equilibrium system is solved with Gaussian elimination with partial
pivoting, so the module works without numpy or sympy at runtime.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TypeAlias

Vec3: TypeAlias = tuple[float, float, float]
Matrix6: TypeAlias = list[list[float]]

FORCE_LABELS: tuple[str, ...] = ("R_G", "R_K", "R_E", "R_D", "R_J", "R_H")

DEFAULT_HARDPOINTS: dict[str, Vec3] = {
    "O": (688.01, 581.77, 19.297),     # origin
    "Q": (618.636, 515.149, 177.997),  # tie rod
    "H": (650.677, 105.501, 199.891),  # tie rod
    "B": (705.539, 468.673, 317.419),  # upper wishbone ball joint
    "E": (566.520, 254.836, 303.502),  # upper wishbone front contact
    "D": (821.874, 317.636, 333.584),  # upper wishbone rear contact
    "A": (686.254, 494.591, 130.327),  # lower wishbone ball joint
    "G": (570.364, 261.602, 126.679),  # lower wishbone front contact
    "K": (878.68, 266.265, 126.902),   # lower wishbone rear contact
    "I": (708.706, 439.173, 276.889),  # pushrod lower
    "J": (689.133, 423.238, 141.498),  # pushrod upper
}

DEFAULT_FORCE_N: Vec3 = (0.0, 0.0, 2000.0)

# Direction angles (degrees) from each reaction line to the x/y/z axes.
DEFAULT_ANGLES_DEG: dict[str, Vec3] = {
    "R_G": (129.56, 39.57, 90.74),
    "R_K": (27.00, 63.02, 90.95),
    "R_E": (126.14, 36.81, 96.07),
    "R_D": (57.27, 32.78, 88.50),
    "R_H": (93.05, 4.30, 93.03),
    "R_J": (82.38, 83.83, 9.83),
}

# (unknown label, arm point, direction start, direction end)
_REACTIONS: tuple[tuple[str, str, str, str], ...] = (
    ("R_G", "G", "A", "G"),
    ("R_K", "K", "A", "K"),
    ("R_E", "E", "B", "E"),
    ("R_D", "D", "B", "D"),
    ("R_J", "J", "I", "J"),
    ("R_H", "H", "Q", "H"),
)


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(v: Vec3, name: str) -> Vec3:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if not math.isfinite(length) or length <= 1e-12:
        raise ValueError(f"reaction line {name} has zero or invalid length")
    return (v[0] / length, v[1] / length, v[2] / length)


def _as_vec3(value: Sequence[float], name: str) -> Vec3:
    if len(value) != 3:
        raise ValueError(f"{name} must have exactly 3 components")
    result = (float(value[0]), float(value[1]), float(value[2]))
    if not all(math.isfinite(c) for c in result):
        raise ValueError(f"{name} must contain finite numbers")
    return result


def solve_linear_system(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> list[float]:
    """Solve a square linear system with partial-pivoted Gaussian elimination."""
    n = len(matrix)
    if n == 0 or len(rhs) != n or any(len(row) != n for row in matrix):
        raise ValueError("matrix must be square and match rhs length")
    a = [[float(value) for value in row] + [float(rhs[i])] for i, row in enumerate(matrix)]
    if not all(math.isfinite(value) for row in a for value in row):
        raise ValueError("linear system contains non-finite values")

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(a[row][col]))
        if abs(a[pivot][col]) <= 1e-12:
            raise ValueError("reaction system is singular; check hardpoint geometry")
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        pivot_value = a[col][col]
        for row in range(col + 1, n):
            factor = a[row][col] / pivot_value
            if factor == 0.0:
                continue
            for k in range(col, n + 1):
                a[row][k] -= factor * a[col][k]

    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        total = a[row][n] - sum(a[row][k] * solution[k] for k in range(row + 1, n))
        solution[row] = total / a[row][row]
    return solution


def solve_reaction_forces(
    coordinates: Mapping[str, Sequence[float]] | Sequence[Sequence[float]] | None = None,
    force_vector: Sequence[float] | None = None,
) -> list[float]:
    """Return the six reaction force magnitudes in `FORCE_LABELS` order."""
    if coordinates is None:
        points: Mapping[str, Sequence[float]] = DEFAULT_HARDPOINTS
    elif isinstance(coordinates, Mapping):
        points = coordinates
    else:
        # Backwards-compatible positional order: O,A,B,Q,D,E,K,G,H,I,J
        names = ("O", "A", "B", "Q", "D", "E", "K", "G", "H", "I", "J")
        if len(coordinates) != len(names):
            raise ValueError(f"expected {len(names)} hardpoints, got {len(coordinates)}")
        points = dict(zip(names, coordinates))

    force = _as_vec3(DEFAULT_FORCE_N if force_vector is None else force_vector, "force_vector")
    origin = _as_vec3(points["O"], "O")

    upper: Matrix6 = [[0.0] * 6 for _ in range(3)]
    lower: Matrix6 = [[0.0] * 6 for _ in range(3)]
    for col, (label, arm_name, start_name, end_name) in enumerate(_REACTIONS):
        start = _as_vec3(points[start_name], start_name)
        end = _as_vec3(points[end_name], end_name)
        arm_point = _as_vec3(points[arm_name], arm_name)
        unit = _normalize(_sub(end, start), label)
        arm = _sub(arm_point, origin)
        moment = _cross(arm, unit)
        for axis in range(3):
            upper[axis][col] = unit[axis]
            lower[axis][col] = moment[axis] / 1000.0  # mm -> m

    matrix: Matrix6 = upper + lower
    rhs = [force[0], force[1], force[2], 0.0, 0.0, 0.0]
    return solve_linear_system(matrix, rhs)


def resolve_forces(
    forces: Sequence[float],
    angles_deg: Sequence[Sequence[float]] | Mapping[str, Sequence[float]] | None = None,
) -> list[Vec3]:
    """Resolve reaction magnitudes along axes using direction angles in degrees."""
    if len(forces) != len(FORCE_LABELS):
        raise ValueError(f"expected {len(FORCE_LABELS)} forces, got {len(forces)}")
    if angles_deg is None:
        angle_rows = [DEFAULT_ANGLES_DEG[label] for label in FORCE_LABELS]
    elif isinstance(angles_deg, Mapping):
        angle_rows = [angles_deg[label] for label in FORCE_LABELS]
    else:
        angle_rows = list(angles_deg)
    if len(angle_rows) != len(forces):
        raise ValueError("angle rows must match force entries")

    resolved: list[Vec3] = []
    for magnitude, row in zip(forces, angle_rows):
        angles = _as_vec3(row, "angle")
        cosines = tuple(math.cos(math.radians(angle)) for angle in angles)
        resolved.append(tuple(magnitude * cosine for cosine in cosines))  # type: ignore[arg-type]
    return resolved
