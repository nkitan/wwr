// Pure road-profile and quarter-car physics shared with tests.
// Keep formulas in sync with wwr_core/physics.py.

export const DEFAULT_PARAMS = {
  shape: 'speed_bump',
  speed: 8.0,
  height: 0.12,
  width: 1.1,
  spacing: 5.0,
  springK: 28000,
  damperC: 3200,
  tireK: 180000,
  sprungMass: 250,
  unsprungMass: 35,
  paused: false,
};

export function sampleRoad(x, params) {
  if (params.shape === 'sine_wave') {
    return params.height * 0.5 * (1 + Math.sin((2 * Math.PI * x) / params.spacing));
  }
  if (params.shape === 'washboard') {
    return params.height * 0.5 * Math.sin((2 * Math.PI * x) / Math.max(0.35, params.width));
  }
  const phase = ((x % params.spacing) + params.spacing) % params.spacing;
  const halfW = params.width * 0.5;
  const dist = Math.abs(phase - params.spacing * 0.5);
  if (params.shape === 'speed_bump') {
    return dist >= halfW ? 0 : params.height * Math.pow(Math.cos((dist / halfW) * (Math.PI * 0.5)), 2);
  }
  if (params.shape === 'pothole') {
    return dist >= halfW ? 0 : -params.height * Math.pow(Math.cos((dist / halfW) * (Math.PI * 0.5)), 2);
  }
  return dist < halfW ? params.height : 0;
}

export function stepQuarterCar(state, roadZ, params, dt) {
  const fSusp =
    -params.springK * (state.zS - state.zU) - params.damperC * (state.vS - state.vU);
  const fTire = params.tireK * (roadZ - state.zU);
  const aS = fSusp / params.sprungMass;
  const aU = (fTire - fSusp) / params.unsprungMass;

  const vS = state.vS + aS * dt;
  const zS = state.zS + vS * dt;
  const vU = state.vU + aU * dt;
  const zU = state.zU + vU * dt;

  return { zS, vS, zU, vU, fSusp, fTire };
}
