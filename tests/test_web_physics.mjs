import assert from 'node:assert/strict';
import test from 'node:test';

import { DEFAULT_PARAMS, sampleRoad, stepQuarterCar } from '../web/src/physics.js';

test('road profiles match the Python reference values', () => {
  const base = { ...DEFAULT_PARAMS, height: 0.1, width: 1.0, spacing: 4.0 };
  assert.ok(Math.abs(sampleRoad(2.0, { ...base, shape: 'speed_bump' }) - 0.1) < 1e-12);
  assert.equal(sampleRoad(0.1, { ...base, shape: 'speed_bump' }), 0);
  assert.ok(Math.abs(sampleRoad(2.0, { ...base, shape: 'pothole' }) + 0.1) < 1e-12);
  assert.ok(Math.abs(sampleRoad(2.0, { ...base, shape: 'step' }) - 0.1) < 1e-12);
  assert.ok(Math.abs(sampleRoad(1.0, { ...base, height: 0.2, shape: 'sine_wave' }) - 0.2) < 1e-12);
  assert.ok(Math.abs(sampleRoad(0.125, { ...base, width: 0.5, shape: 'washboard' }) - 0.05) < 1e-12);
});

test('road profiles are periodic for negative positions', () => {
  const shapes = ['speed_bump', 'sine_wave', 'pothole', 'washboard', 'step'];
  for (const shape of shapes) {
    const params = { ...DEFAULT_PARAMS, shape, height: 0.1, width: 0.8, spacing: 3.0 };
    const period = shape === 'washboard' ? params.width : params.spacing;
    for (const x of [0.25, 1.5, 2.7]) {
      assert.ok(Math.abs(sampleRoad(x, params) - sampleRoad(x - period, params)) < 1e-12);
    }
  }
});

test('quarter-car step responds to a bump', () => {
  const state = { zS: 0, vS: 0, zU: 0, vU: 0 };
  const next = stepQuarterCar(state, 0.08, DEFAULT_PARAMS, 0.005);
  assert.ok(next.fTire > 0);
  assert.ok(next.zU > 0);
  const second = stepQuarterCar(next, 0.08, DEFAULT_PARAMS, 0.005);
  assert.ok(second.zS > 0);
});

test('quarter-car remains at rest with zero road and velocity', () => {
  const state = { zS: 0, vS: 0, zU: 0, vU: 0 };
  const next = stepQuarterCar(state, 0, DEFAULT_PARAMS, 0.005);
  assert.equal(next.fTire, 0);
  assert.equal(next.zS, 0);
  assert.equal(next.zU, 0);
});
