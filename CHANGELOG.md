# Changelog

All notable changes to Industrial-DT will be documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.0.0] — 2025-XX-XX

Initial public release accompanying the DTT-RF paper.

### Added
- Synthetic digital-twin generator (`src/generator.py`) supporting:
  - Configurable number of assets, action catalogue size, and simulation horizon
  - Three-regime stochastic switching state-space model
  - Weibull(k = 2.4, λ = 720 h) time-to-first-failure
  - Closed-form fingerprint computation (with optional exact AR rollout)
  - Behavioural-similarity trust graph with tunable density
- Pre-generated default dataset (1 000 assets × 90 days, seed = 42):
  - `regimes.npz`, `fingerprints.npy`, `trust_edges.{npy,csv}`,
    `interactions.{npy,csv}`, `config.json`, `summary.json`
- Examples for NumPy, pandas, and PyTorch Geometric
- Unit-test suite (11 tests) covering determinism, shapes, save/load,
  statistical sanity, and reward-by-regime ordering
- Documentation: README, formal data-model spec, reproducibility checklist
- MIT License and CITATION.cff
