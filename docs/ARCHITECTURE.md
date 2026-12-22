---
title: wwr Architecture
description: Quarter-car physics core and real-time Three.js treadmill simulator layout.
status: accepted
owner: nkitan
updated: 2026-12-22
tags: [architecture, threejs, physics, suspension]
source_of_truth_for: repo-architecture
---

# Architecture

- `wwr_core/physics.py`: Pure Python quarter-car integrator and bump profile generator.
- `tests/test_physics.py`: Offline unit tests verifying road profiles and tire/chassis response.
- `web/`: Vite + Three.js real-time treadmill simulation with configurable bumps and live telemetry.
- `scripts/`: Legacy static wishbone force calculators and `scripts/verify.sh`.
