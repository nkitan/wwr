---
title: wwr Architecture
description: Quarter-car physics core and real-time Three.js treadmill simulator layout.
status: accepted
owner: nkitan
updated: 2026-12-23
tags: [architecture, threejs, physics, suspension]
source_of_truth_for: repo-architecture
---

# Architecture

- `wwr_core/physics.py`: Pure Python quarter-car integrator and bump profile generator with validated, immutable config dataclasses.
- `wwr_core/suspension.py`: Stdlib 6x6 Gaussian-elimination reaction-force solver, default hardpoints, and degree-based force resolution.
- `tests/`: Offline unit tests for road profiles, quarter-car response, input validation, suspension equilibrium, and JS/Python physics parity (`test_web_physics.mjs`).
- `web/`: Vite + Three.js real-time treadmill simulation. `web/src/physics.js` holds pure road/quarter-car functions so they can be tested without WebGL; `web/src/main.js` renders scene, models, sliders, and telemetry.
- `scripts/`: Force calculator CLIs (`calculate_suspension_forces.py`, `calculate_forces_resolved.py`), optional matplotlib plot helper, and `scripts/verify.sh`.
