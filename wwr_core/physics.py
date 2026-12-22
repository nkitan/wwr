from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

BumpShape = Literal["speed_bump", "sine_wave", "pothole", "washboard", "step"]


@dataclass(frozen=True)
class RoadConfig:
    """Configurable treadmill road and bump profile."""

    speed_mps: float = 8.0
    shape: BumpShape = "speed_bump"
    bump_height_m: float = 0.08
    bump_width_m: float = 0.9
    spacing_m: float = 4.5


@dataclass(frozen=True)
class QuarterCarParams:
    """Quarter-car suspension parameters."""

    sprung_mass_kg: float = 250.0
    unsprung_mass_kg: float = 35.0
    spring_k: float = 28_000.0
    damper_c: float = 3_200.0
    tire_k: float = 180_000.0


@dataclass(frozen=True)
class QuarterCarState:
    """State vector for vertical displacement and velocity."""

    z_s: float = 0.0
    v_s: float = 0.0
    z_u: float = 0.0
    v_u: float = 0.0


def sample_road_height(x: float, config: RoadConfig) -> float:
    """Evaluate treadmill road elevation (meters) at longitudinal coordinate x."""
    if config.spacing_m <= 0 or config.bump_width_m <= 0:
        return 0.0
    if config.shape == "sine_wave":
        return config.bump_height_m * 0.5 * (1.0 + math.sin(2.0 * math.pi * x / config.spacing_m))
    if config.shape == "washboard":
        return config.bump_height_m * 0.5 * math.sin(2.0 * math.pi * x / max(0.35, config.bump_width_m))

    phase = x % config.spacing_m
    half_w = config.bump_width_m * 0.5
    center = config.spacing_m * 0.5
    dist = abs(phase - center)

    if config.shape == "speed_bump":
        if dist >= half_w:
            return 0.0
        return config.bump_height_m * math.cos((dist / half_w) * (math.pi * 0.5)) ** 2
    if config.shape == "pothole":
        if dist >= half_w:
            return 0.0
        return -config.bump_height_m * math.cos((dist / half_w) * (math.pi * 0.5)) ** 2
    # step
    return config.bump_height_m if dist < half_w else 0.0


def step_quarter_car(
    state: QuarterCarState,
    road_z: float,
    params: QuarterCarParams,
    dt: float,
) -> tuple[QuarterCarState, float]:
    """Advance quarter-car suspension using semi-implicit Euler integration."""
    rel_disp = state.z_s - state.z_u
    rel_vel = state.v_s - state.v_u
    f_susp = -params.spring_k * rel_disp - params.damper_c * rel_vel
    f_tire = params.tire_k * (road_z - state.z_u)

    a_s = f_susp / params.sprung_mass_kg
    a_u = (f_tire - f_susp) / params.unsprung_mass_kg

    v_s = state.v_s + a_s * dt
    z_s = state.z_s + v_s * dt
    v_u = state.v_u + a_u * dt
    z_u = state.z_u + v_u * dt

    return QuarterCarState(z_s=z_s, v_s=v_s, z_u=z_u, v_u=v_u), f_tire
