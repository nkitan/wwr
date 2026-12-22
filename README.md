# wwr — Wishbone Suspension Analysis & Three.js Treadmill Simulator

Double-wishbone suspension force solver paired with an interactive **real-time Three.js moving-treadmill simulation**.

## Features

- **Three.js 3D Treadmill Simulator (`web/`)**:
  - Moving road belt with configurable **bump shapes** (`Speed Bump`, `Sine Wave`, `Pothole`, `Washboard`, `Step Curb`)
  - Live sliders for road speed, bump height/depth, width, spacing, spring rate (`k`), and damping (`c`)
  - Animated wheel, upright, upper/lower wishbones, pushrod, coilover, and chassis heave
  - Real-time telemetry HUD + OrbitControls camera
- **Pure Python Physics Core (`wwr_core/physics.py`)**: Quarter-car integrator & road profile sampler with offline unit tests
- **Force Solver Scripts (`scripts/`)**: Double-wishbone pushrod static force resolution

## Quick Start

### 3D Treadmill Simulator
```bash
cd web
bun install
bun run dev
```

### Python Tests & Verify
```bash
python3 -m unittest discover -s tests -v
bash scripts/verify.sh
```

## License

MIT — see [LICENSE](LICENSE).
