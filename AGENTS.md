# AGENTS.md

Operational and engineering standards for wwr.

- **Python core**: Pure quarter-car & road-profile physics in `wwr_core/physics.py` and stdlib suspension solver in `wwr_core/suspension.py` (`python3 -m unittest discover -s tests -v`).
- **3D simulator**: Three.js + Vite real-time treadmill simulation in `web/`; shared JS physics lives in `web/src/physics.js` (`bun install && bun run build && bun run test`).
- **Docs**: Keep architecture notes in `docs/` with YAML frontmatter; `scripts/verify.sh` validates frontmatter, compilation, and tests.
- **Git**: Conventional Commits (`<= 50` chars, imperative, no AI `Co-authored-by`).
