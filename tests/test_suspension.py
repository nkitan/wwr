from __future__ import annotations

import math
import unittest

from wwr_core.suspension import (
    DEFAULT_ANGLES_DEG,
    DEFAULT_FORCE_N,
    DEFAULT_HARDPOINTS,
    FORCE_LABELS,
    resolve_forces,
    solve_linear_system,
    solve_reaction_forces,
)


class SuspensionSolverTests(unittest.TestCase):
    def test_default_reactions_satisfy_force_and_moment_balance(self) -> None:
        forces = solve_reaction_forces()
        self.assertEqual(len(forces), 6)
        self.assertTrue(all(math.isfinite(force) for force in forces))
        self.assertNotEqual(forces, [0.0] * 6)

        origin = DEFAULT_HARDPOINTS["O"]
        arms = {
            "R_G": DEFAULT_HARDPOINTS["G"],
            "R_K": DEFAULT_HARDPOINTS["K"],
            "R_E": DEFAULT_HARDPOINTS["E"],
            "R_D": DEFAULT_HARDPOINTS["D"],
            "R_J": DEFAULT_HARDPOINTS["J"],
            "R_H": DEFAULT_HARDPOINTS["H"],
        }
        directions = {
            "R_G": ("A", "G"),
            "R_K": ("A", "K"),
            "R_E": ("B", "E"),
            "R_D": ("B", "D"),
            "R_J": ("I", "J"),
            "R_H": ("Q", "H"),
        }

        total = [0.0, 0.0, 0.0]
        moment = [0.0, 0.0, 0.0]
        for label, magnitude in zip(FORCE_LABELS, forces):
            start = DEFAULT_HARDPOINTS[directions[label][0]]
            end = DEFAULT_HARDPOINTS[directions[label][1]]
            vec = [end[i] - start[i] for i in range(3)]
            length = math.sqrt(sum(c * c for c in vec))
            unit = [c / length for c in vec]
            for i in range(3):
                total[i] += magnitude * unit[i]
            arm = [arms[label][i] - origin[i] for i in range(3)]
            cross = [
                arm[1] * unit[2] - arm[2] * unit[1],
                arm[2] * unit[0] - arm[0] * unit[2],
                arm[0] * unit[1] - arm[1] * unit[0],
            ]
            for i in range(3):
                moment[i] += magnitude * cross[i]

        for axis in range(3):
            self.assertAlmostEqual(total[axis], DEFAULT_FORCE_N[axis], places=6)
            self.assertAlmostEqual(moment[axis], 0.0, places=3)

    def test_positional_coordinates_match_named_hardpoints(self) -> None:
        order = ("O", "A", "B", "Q", "D", "E", "K", "G", "H", "I", "J")
        positional = [DEFAULT_HARDPOINTS[name] for name in order]
        self.assertEqual(solve_reaction_forces(positional), solve_reaction_forces())

    def test_invalid_coordinates_raise_clear_errors(self) -> None:
        with self.assertRaises(ValueError):
            solve_reaction_forces(DEFAULT_HARDPOINTS, (0.0, 0.0))
        with self.assertRaises(ValueError):
            solve_reaction_forces(DEFAULT_HARDPOINTS, (0.0, 0.0, float("nan")))
        degenerate = dict(DEFAULT_HARDPOINTS)
        degenerate["G"] = degenerate["A"]
        with self.assertRaises(ValueError):
            solve_reaction_forces(degenerate)
        with self.assertRaises(ValueError):
            solve_reaction_forces([(0.0, 0.0, 0.0)])

    def test_solve_linear_system_detects_singular_matrix(self) -> None:
        solution = solve_linear_system([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])
        self.assertAlmostEqual(solution[0], 1.0)
        self.assertAlmostEqual(solution[1], 3.0)
        with self.assertRaises(ValueError):
            solve_linear_system([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
        with self.assertRaises(ValueError):
            solve_linear_system([[1.0, 2.0]], [1.0])

    def test_resolved_forces_use_degrees(self) -> None:
        resolved = resolve_forces([2000.0] * 6)
        self.assertEqual(len(resolved), 6)
        first = resolved[0]
        for component, angle in zip(first, DEFAULT_ANGLES_DEG["R_G"]):
            self.assertAlmostEqual(component, 2000.0 * math.cos(math.radians(angle)))
        with self.assertRaises(ValueError):
            resolve_forces([1.0])
        custom = resolve_forces([10.0] * 6, {label: (0.0, 90.0, 90.0) for label in FORCE_LABELS})
        self.assertAlmostEqual(custom[0][0], 10.0)
        self.assertAlmostEqual(custom[0][1], 0.0)
        self.assertAlmostEqual(custom[0][2], 0.0)


if __name__ == "__main__":
    unittest.main()
