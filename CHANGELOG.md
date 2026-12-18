# Changelog

## [0.4.1] - 2026-12-18
### Changed
- Archived on Zenodo for a citable DOI; citation metadata updated.

## [0.4.0] - 2026-12-01
### Added
- Robustness study: actuator-lag mismatch, radar latency, radar dropouts, actuator dead time, road grade (`scripts/robustness.py`).
- Platoon simulation and string-stability analysis across time gaps, including a platoon behind a real NGSIM driver (`neurocruise/platoon.py`).
- Multi-seed training (GRU and SAC) and bootstrap confidence intervals on the benchmark.
- Embedded C99 code generation for the neural MPC, bit-level verification against Python and timing (`scripts/export_c.py`, `embedded/`).
- ROS 2 package `neurocruise_ros` (controller and simulator nodes, launch file, software-in-the-loop test run in a `ros:jazzy` container in CI).
- Dockerfile, mypy type checking, test coverage, CITATION.cff, demo GIF, technical report.

## [0.3.0] - 2026-11-15
### Added
- Real-world validation on 406 NGSIM US-101 drivers; sim-to-real study and fine-tuned GRU forecaster.

## [0.2.0] - 2026-11-14
### Added
- Soft Actor-Critic agent with RSS-style safety shield; neural MPC (DAgger); Optuna auto-tuning;
  quantile GRU and uncertainty-aware MPC; Streamlit dashboard.

## [0.1.0] - 2026-11-13
### Added
- Python port of the MSc dissertation model, spacing-aware OSQP MPC, PID baseline, GRU lead-vehicle forecaster,
  Monte-Carlo benchmark and CI.
