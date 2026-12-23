from __future__ import annotations

import math
import unittest
from dataclasses import FrozenInstanceError

from wwr_core.physics import (
    QuarterCarParams,
    QuarterCarState,
    RoadConfig,
    sample_road_height,
    step_quarter_car,
)


class WwrPhysicsTests(unittest.TestCase):
    def test_road_profiles(self) -> None:
        bump = RoadConfig(shape="speed_bump", bump_height_m=0.1, bump_width_m=1.0, spacing_m=4.0)
        self.assertAlmostEqual(sample_road_height(2.0, bump), 0.1)
        self.assertAlmostEqual(sample_road_height(0.1, bump), 0.0)

        pothole = RoadConfig(shape="pothole", bump_height_m=0.1, bump_width_m=1.0, spacing_m=4.0)
        self.assertAlmostEqual(sample_road_height(2.0, pothole), -0.1)
        self.assertAlmostEqual(sample_road_height(0.0, pothole), 0.0)

        sine = RoadConfig(shape="sine_wave", bump_height_m=0.2, spacing_m=4.0)
        self.assertAlmostEqual(sample_road_height(1.0, sine), 0.2)
        self.assertAlmostEqual(sample_road_height(3.0, sine), 0.0)

        washboard = RoadConfig(shape="washboard", bump_height_m=0.08, bump_width_m=0.5)
        self.assertAlmostEqual(sample_road_height(0.125, washboard), 0.04)
        self.assertAlmostEqual(sample_road_height(0.375, washboard), -0.04)

        step = RoadConfig(shape="step", bump_height_m=0.09, bump_width_m=1.0, spacing_m=4.0)
        self.assertAlmostEqual(sample_road_height(2.0, step), 0.09)
        self.assertAlmostEqual(sample_road_height(0.0, step), 0.0)

    def test_road_profile_is_periodic_for_negative_positions(self) -> None:
        for shape in ("speed_bump", "sine_wave", "pothole", "washboard", "step"):
            config = RoadConfig(shape=shape, bump_height_m=0.1, bump_width_m=0.8, spacing_m=3.0)
            period = config.bump_width_m if shape == "washboard" else config.spacing_m
            for x in (0.25, 1.5, 2.7):
                self.assertAlmostEqual(
                    sample_road_height(x, config),
                    sample_road_height(x - period, config),
                )

    def test_quarter_car_step_responds_to_bump(self) -> None:
        params = QuarterCarParams()
        state = QuarterCarState()
        state, f_tire = step_quarter_car(state, 0.08, params, 0.005)
        self.assertGreater(f_tire, 0.0)
        self.assertGreater(state.z_u, 0.0)
        state, _ = step_quarter_car(state, 0.08, params, 0.005)
        self.assertGreater(state.z_s, 0.0)

    def test_zero_input_stays_at_rest(self) -> None:
        state, f_tire = step_quarter_car(QuarterCarState(), 0.0, QuarterCarParams(), 0.005)
        self.assertEqual(f_tire, 0.0)
        self.assertEqual(state, QuarterCarState())

    def test_damper_resists_relative_velocity(self) -> None:
        params = QuarterCarParams(spring_k=1.0, damper_c=1000.0)
        moving = QuarterCarState(v_s=1.0, v_u=0.0)
        state, _ = step_quarter_car(moving, 0.0, params, 0.01)
        self.assertLess(state.v_s, moving.v_s)

    def test_invalid_road_config_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RoadConfig(shape="bogus")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RoadConfig(spacing_m=0.0)
        with self.assertRaises(ValueError):
            RoadConfig(bump_width_m=-1.0)
        with self.assertRaises(ValueError):
            RoadConfig(bump_height_m=float("nan"))
        with self.assertRaises(ValueError):
            RoadConfig(speed_mps=-1.0)

    def test_invalid_params_and_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            QuarterCarParams(sprung_mass_kg=0.0)
        with self.assertRaises(ValueError):
            QuarterCarParams(tire_k=-1.0)
        with self.assertRaises(ValueError):
            QuarterCarParams(damper_c=-1.0)
        params = QuarterCarParams()
        with self.assertRaises(ValueError):
            step_quarter_car(QuarterCarState(), 0.0, params, 0.0)
        with self.assertRaises(ValueError):
            step_quarter_car(QuarterCarState(), 0.0, params, -0.01)
        with self.assertRaises(ValueError):
            step_quarter_car(QuarterCarState(), float("inf"), params, 0.01)
        with self.assertRaises(ValueError):
            step_quarter_car(QuarterCarState(z_s=float("nan")), 0.0, params, 0.01)
        config = RoadConfig()
        with self.assertRaises(ValueError):
            sample_road_height(float("nan"), config)

    def test_configs_are_immutable(self) -> None:
        config = RoadConfig()
        with self.assertRaises(FrozenInstanceError):
            config.spacing_m = 10.0  # type: ignore[misc]

    def test_simulation_reaches_finite_bounded_state(self) -> None:
        params = QuarterCarParams()
        state = QuarterCarState()
        config = RoadConfig(shape="speed_bump", bump_height_m=0.1)
        for step in range(400):
            x = step * config.speed_mps * 0.002
            state, _ = step_quarter_car(state, sample_road_height(x, config), params, 0.002)
        self.assertTrue(math.isfinite(state.z_s) and math.isfinite(state.v_s))
        self.assertLess(abs(state.z_s), 1.0)
        self.assertLess(abs(state.z_u), 1.0)


if __name__ == "__main__":
    unittest.main()
