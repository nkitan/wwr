from __future__ import annotations

import unittest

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

    def test_quarter_car_step_responds_to_bump(self) -> None:
        params = QuarterCarParams()
        state = QuarterCarState()
        state, f_tire = step_quarter_car(state, 0.08, params, 0.005)
        self.assertGreater(f_tire, 0.0)
        self.assertGreater(state.z_u, 0.0)
        state, _ = step_quarter_car(state, 0.08, params, 0.005)
        self.assertGreater(state.z_s, 0.0)


if __name__ == "__main__":
    unittest.main()
