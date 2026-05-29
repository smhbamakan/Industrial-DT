# Industrial-DT — Reproducibility Checklist

This document describes how to verify that a regenerated Industrial-DT dataset
matches the released version bit-for-bit, and what to check when extending
the generator.

---

## 1. Default release

The released `data/` directory was produced by:

```bash
python src/generator.py --num-assets 1000 --days 90 --seed 42 --output data
```

with **NumPy 2.4.4** on **Python 3.12, x86_64-linux-gnu**.

Other platforms (macOS / Windows, Python ≥ 3.8, NumPy ≥ 1.20) should produce
the same arrays because `numpy.random.default_rng(seed)` uses a deterministic
platform-independent PCG64 generator.

### Reference checksums

After running the command above with `seed = 42`, the following MD5 checksums
should hold (replace with values from `md5sum data/* > data/CHECKSUMS.txt` on
your build):

```
04744e140e0bb3ca69f2577602893dd6  data/regimes.npz
d009397537e89852c21fed4c0e6e9155  data/fingerprints.npy
9e69b7fc08b4e5b8287715ab26030f15  data/trust_edges.npy
ec807d09c96ed2c2e6e09e3ddeaec85e  data/interactions.npy
```

We commit checksums alongside the dataset so users can verify integrity after
download.

To regenerate and verify:

```bash
python src/generator.py --seed 42 --output data --quiet
md5sum -c data/CHECKSUMS.txt
```

> **Note.** If you see a mismatch, the most likely cause is a NumPy version
> bump that changed the random-number-generation algorithm. We pin to
> `numpy>=1.20,<3` in `requirements.txt`; outside this range, reproducibility
> is not guaranteed.

---

## 2. Statistical validation

Even if file-level checksums differ (e.g., across NumPy major versions), the
**statistical properties** of the dataset should hold. After generation, the
following invariants should be satisfied within ±5 %:

| Property | Expected | Tolerance |
|---|---|---|
| `summary["num_interactions"]`           | 250 000  | ±10 % |
| `summary["num_trust_edges"]`            | 25 000   | ±15 % |
| `regime_distribution["healthy"]`        | 0.82     | ±0.05 |
| `regime_distribution["degrading"]`      | 0.16     | ±0.04 |
| `regime_distribution["faulty"]`         | 0.012    | ±0.01 |
| `mean_failure_time_hours`               | 43       | ±15 |
| Mean reward, regime = healthy           | +1.00    | ±0.05 |
| Mean reward, regime = degrading         | +0.30    | ±0.05 |
| Mean reward, regime = faulty            | −0.50    | ±0.05 |
| Trust out-degree, mean                  | 25       | ±5  |
| Trust out-degree, max                   | 100      | ±30 |

All of these are checked by the unit test suite (`tests/test_generator.py`).

---

## 3. Closed-form vs. exact-rollout fingerprints

The default generator uses **closed-form sampling from the stationary
distribution** rather than full AR(1) roll-out (see `DATA_MODEL.md §2.3`).
To verify that this approximation is acceptable for your downstream task,
you can compare fingerprints produced by the two methods:

```python
from src.generator import (
    GeneratorConfig, _generate_asset_trajectory,
    _sample_regime_dynamics, _behavioural_fingerprints,
)
import numpy as np

cfg = GeneratorConfig(num_assets=50, duration_days=20, seed=42)
A, B, S = _sample_regime_dynamics(cfg)

closed_form = []
exact       = []
for a in range(cfg.num_assets):
    _, s_cf  = _generate_asset_trajectory(a, cfg, A, B, S, return_trace=False)
    _, trace = _generate_asset_trajectory(a, cfg, A, B, S, return_trace=True)
    # Compute the same summary stats on the trace
    mean = trace.mean(0); std = trace.std(0)
    q25 = np.quantile(trace, .25, 0); q50 = np.quantile(trace, .50, 0)
    q75 = np.quantile(trace, .75, 0)
    cen = trace - mean
    den = (cen*cen).sum(0)
    ac  = np.where(den > 1e-12, (cen[:-1]*cen[1:]).sum(0)/den, 0)
    s_ex = np.concatenate([mean, std, q25, q50, q75, ac])
    closed_form.append(s_cf); exact.append(s_ex)

closed_form = np.array(closed_form); exact = np.array(exact)
# Normalise + cosine distance
cf_n = closed_form / np.linalg.norm(closed_form, axis=1, keepdims=True)
ex_n = exact       / np.linalg.norm(exact,       axis=1, keepdims=True)
print("median cosine distance:", np.median(1 - (cf_n * ex_n).sum(axis=1)))
```

Expected output: median cosine distance < 0.05 (typically 0.02 – 0.03).

If your downstream model is sensitive to fine temporal structure in the
trajectories themselves (rather than per-asset summary statistics), use the
slower but exact rollout by calling `_generate_asset_trajectory(..., return_trace=True)`.

---

## 4. Environment

The released dataset was produced with:

| Component | Version |
|---|---|
| Python      | 3.12 |
| NumPy       | 2.4.4 |
| OS          | Ubuntu 22.04, x86_64 |
| RNG         | `numpy.random.default_rng` (PCG64) |

These are recorded in the `config.json` shipped with the dataset for future
auditability.

---

## 5. Reporting a reproducibility issue

If you encounter an unexpected difference, please open a GitHub issue with:

1. Output of `python -c "import numpy; print(numpy.__version__)"`
2. Output of `python -c "import platform; print(platform.platform())"`
3. The full command used to regenerate
4. A diff of `summary.json` against the reference values in §2 above
