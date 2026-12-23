# wwr — Wishbone Suspension Analysis & Three.js Treadmill Simulator

Double-wishbone suspension force solver paired with an interactive **real-time Three.js moving-treadmill simulation**.

## Features

- **Three.js 3D Treadmill Simulator (`web/`)**:
  - Moving road belt with configurable **bump shapes** (`Speed Bump`, `Sine Wave`, `Pothole`, `Washboard`, `Step Curb`)
  - Live sliders for road speed, bump height/depth, width, spacing, spring rate (`k`), and damping (`c`)
  - Animated wheel, upright, upper/lower wishbones, pushrod, coilover, and chassis heave
  - Real-time telemetry HUD + OrbitControls camera
- **Pure Python Physics Core (`wwr_core/physics.py`)**: Quarter-car integrator & road profile sampler with input validation and offline unit tests; the web simulator mirrors the same formulas in `web/src/physics.js` (tested for parity in Node)
- **Force Solver (`wwr_core/suspension.py`)**: Stdlib double-wishbone reaction force solver (no numpy/sympy required)
- **CLI Calculator Scripts (`scripts/`)**: Print reaction force magnitudes, resolve them along x/y/z, or optionally plot hardpoint geometry with matplotlib

## Quick Start

### 3D Treadmill Simulator
```bash
cd web
bun install
bun run dev
```

Production build and JS physics tests:
```bash
cd web
bun run build
bun run test
```

### Force Calculators
```bash
python3 scripts/calculate_suspension_forces.py
python3 scripts/calculate_forces_resolved.py
python3 scripts/calculate_suspension_forces.py --json
python3 scripts/calculate_suspension_forces.py --force 0 0 2000 --output forces.png
```
Plotting is opt-in via `--plot` or `--output PATH` and requires `matplotlib`.

### Python Tests & Verify
```bash
python3 -m unittest discover -s tests -v
bash scripts/verify.sh
```
`scripts/verify.sh` checks docs frontmatter, compiles Python sources, runs the Python unit tests, and runs the Node physics tests when Node is available.

## License

MIT — see [LICENSE](LICENSE).
