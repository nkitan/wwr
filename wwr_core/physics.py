from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

BumpShape = Literal["speed_bump", "sine_wave", "pothole", "washboard", "step"]
VALID_BUMPS: tuple[str, ...] = ("speed_bump", "sine_wave", "pothole", "washboard", "step")


def _require_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


@dataclass(frozen=True)
class RoadConfig:
    """Configurable treadmill road and bump profile."""

    speed_mps: float = 8.0
    shape: BumpShape = "speed_bump"
    bump_height_m: float = 0.08
    bump_width_m: float = 0.9
    spacing_m: float = 4.5

    def __post_init__(self) -> None:
        if self.shape not in VALID_BUMPS:
            raise ValueError(f"unknown bump shape {self.shape!r}; expected one of {VALID_BUMPS}")
        _require_finite("speed_mps", self.speed_mps)
        _require_finite("bump_height_m", self.bump_height_m)
        _require_finite("bump_width_m", self.bump_width_m)
        _require_finite("spacing_m", self.spacing_m)
        if self.speed_mps < 0:
            raise ValueError("speed_mps must be >= 0")
        if self.bump_height_m < 0:
            raise ValueError("bump_height_m must be >= 0")
        if self.bump_width_m <= 0:
            raise ValueError("bump_width_m must be > 0")
        if self.spacing_m <= 0:
            raise ValueError("spacing_m must be > 0")


@dataclass(frozen=True)
class QuarterCarParams:
    """Quarter-car suspension parameters."""

    sprung_mass_kg: float = 250.0
    unsprung_mass_kg: float = 35.0
    spring_k: float = 28_000.0
    damper_c: float = 3_200.0
    tire_k: float = 180_000.0

    def __post_init__(self) -> None:
        for name, value in (
            ("sprung_mass_kg", self.sprung_mass_kg),
            ("unsprung_mass_kg", self.unsprung_mass_kg),
            ("spring_k", self.spring_k),
            ("damper_c", self.damper_c),
            ("tire_k", self.tire_k),
        ):
            _require_finite(name, value)
        if self.sprung_mass_kg <= 0 or self.unsprung_mass_kg <= 0:
            raise ValueError("masses must be > 0")
        if self.spring_k <= 0 or self.tire_k <= 0:
            raise ValueError("spring_k and tire_k must be > 0")
        if self.damper_c < 0:
            raise ValueError("damper_c must be >= 0")


@dataclass(frozen=True)
class QuarterCarState:
    """State vector for vertical displacement and velocity."""

    z_s: float = 0.0
    v_s: float = 0.0
    z_u: float = 0.0
    v_u: float = 0.0


def sample_road_height(x: float, config: RoadConfig) -> float:
    """Evaluate treadmill road elevation (meters) at longitudinal coordinate x."""
    _require_finite("x", x)
    if config.shape == "sine_wave":
        return config.bump_height_m * 0.5 * (1.0 + math.sin(2.0 * math.pi * x / config.spacing_m))
    if config.shape == "washboard":
        return config.bump_height_m * 0.5 * math.sin(2.0 * math.pi * x / config.bump_width_m)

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
    """Advance quarter-car suspension using semi-implicit Euler integration.

    Returns the next state and the tire force computed for this step.
    """
    for name, value in (
        ("state.z_s", state.z_s),
        ("state.v_s", state.v_s),
        ("state.z_u", state.z_u),
        ("state.v_u", state.v_u),
        ("road_z", road_z),
        ("dt", dt),
    ):
        _require_finite(name, value)
    if dt <= 0:
        raise ValueError("dt must be > 0")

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
