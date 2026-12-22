# AGENTS.md

Operational and engineering standards for wwr.

- **Python core**: Pure quarter-car & road-profile physics in `wwr_core/physics.py` (`python3 -m unittest discover -s tests -v`).
- **3D simulator**: Three.js + Vite real-time treadmill simulation in `web/` (`bun install && bun run build`).
- **Docs**: Keep architecture notes in `docs/` with YAML frontmatter.
- **Git**: Conventional Commits (`<= 50` chars, imperative, no AI `Co-authored-by`).
