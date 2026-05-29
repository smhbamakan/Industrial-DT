# Industrial-DT — Data Model Specification

This document describes the generative model behind the **Industrial-DT**
synthetic dataset. The model is fully specified below so that the dataset is
bit-exactly reproducible from a single random seed and so that downstream users
can interpret each field correctly.

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| `N`  | number of digital-twin assets (default 1 000) |
| `A`  | number of recommendation actions (default 500) |
| `D`  | simulation horizon in days (default 90) |
| `Δ`  | telemetry step in seconds (default 60, i.e. 1-min resolution) |
| `T`  | total number of telemetry steps per asset = `D · 24 · 3600 / Δ` |
| `d`  | sensor dimensionality (default 8) |
| `Z = {0, 1, 2}` | regime alphabet — `healthy`, `degrading`, `faulty` |
| `P ∈ R^{3×3}` | regime transition matrix (sticky) |
| `(k, λ)` | Weibull shape & scale for time-to-first-fault |
| `f ∈ N` | fingerprint dimension (default 10) |
| `τ ∈ [0, 100]` | similarity-percentile cutoff for trust edges (default 97.5) |

---

## 2. Per-asset generative process

For each asset `a ∈ {0, …, N−1}`, the generator runs four nested steps.

### 2.1 Regime trajectory `z_a ∈ Z^T`

The regime evolves as a discrete Markov chain with transition matrix

```
        healthy  degrading  faulty
healthy  0.9990   0.0009    0.0001
degr.    0.0050   0.9920    0.0030
faulty   0.0000   0.0500    0.9500
```

To match empirical rotating-equipment failure rates, the time-to-first
visit of the `faulty` regime is forced to follow a Weibull distribution:

```
t_fail ~ Weibull(k = 2.4, λ = 720 h)
```

Concretely: the generator draws a single Weibull sample `t_fail`, converts it to
a step index, and on that step forces a transition into `z = 2` (faulty); from
that step onwards the transition matrix governs evolution normally.

**Implementation note.** The chain is *not* sampled step-by-step. Because diag(P)
is close to 1, dwell times are geometric with mean ≈ 100–1 000 steps. The
generator samples regime *runs* directly:

```
while t < T:
    dwell ~ Geometric(1 − P_{z,z})
    fill  z_a[t : t + dwell] = current regime
    sample next regime from off-diagonal row of P (renormalised)
```

This reduces the regime-sampling cost from O(T) Python iterations to
O(T / mean_dwell), a ~100–1 000× speed-up.

### 2.2 Per-regime state-space dynamics

For each regime `z ∈ Z`, the generator instantiates a linear-Gaussian SSM:

```
x_{t+1} = A_z · x_t  +  B_z · u_t  +  ξ_t,    ξ_t ~ N(0, Σ_z)
```

with

* `A_z`: random `d×d` matrix with spectral radius set to `0.85 + 0.05·z` so that
  worse regimes are progressively less stable (still strictly stable);
* `B_z`: random `d×d` driver matrix, entries `~ N(0, 0.01)`;
* `Σ_z = diag(σ²_{z,1}, …, σ²_{z,d})` with `σ²_{z,i} ~ U(0.02, 0.05) · (1 + 0.5·z)`.

All three sets of matrices are drawn once with a global seed; per-asset variation
comes from the **regime trajectory** and the **driving noise**.

### 2.3 Behavioural fingerprint `f_a ∈ R^f`

Rolling out the SSM exactly for 130 000 steps × 1 000 assets is the dominant
cost. The generator instead exploits the fact that the **summary statistics**
used downstream (mean, std, quartiles, lag-1 autocorrelation) are
*insensitive to temporal ordering once the chain has mixed*. For each regime the
stationary covariance Σ_∞ solves the discrete Lyapunov equation

```
Σ_∞ = A_z Σ_∞ A_z^T + (B_z B_z^T + Σ_z)
```

which is computed by fixed-point iteration. Per-asset summary statistics are
then obtained by **i.i.d.-sampling** from `N(0, Σ_∞)` for as many steps as the
regime trajectory spends in that regime. Empirically this matches full
roll-out summary fingerprints to within ~3 % cosine distance while being ~80×
faster (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the comparison
protocol).

After summary-stat computation, the per-asset 48-dim summary vectors are
**z-scored** across assets and reduced via SVD-based PCA to `f` dimensions
(default 10). The result is the matrix `F ∈ R^{N×f}` stored as `fingerprints.npy`.

### 2.4 Interaction stream

Each asset emits `m_a ~ N(μ, σ)` interactions (default `μ = 250`, `σ = 40`,
floored at 10). For each interaction the timestamp `t_i` is sampled uniformly
over `{0, …, T−1}` and the action is chosen with mild **regime bias**:

| Regime | Action sampling distribution |
|---|---|
| healthy   | `Uniform(0, A)`        |
| degrading | `Uniform(0, max(50, A/10))`  |
| faulty    | `Uniform(0, max(20, A/25))`  |

so that recommendations under degraded conditions concentrate on the
"head" of the action catalogue. This produces a realistic action-popularity
skew (Pareto-ish) without manual catalogue engineering.

The reward for each interaction is

```
r_i  =  μ_z  +  η,      η ~ N(0, 0.2)
μ_z  =  +1.0  (healthy) | +0.3  (degrading) | −0.5  (faulty)
```

so a downstream RL agent receives a clearly informative reward signal that is
nevertheless noisy enough to require statistical learning.

---

## 3. Trust graph

The trust graph is **derived** from the asset fingerprints, not generated by an
independent process. The procedure:

1. Row-normalise `F` to unit `ℓ²` norm.
2. Compute the dense similarity matrix `S = F̂ F̂^T ∈ R^{N×N}`.
3. Set `diag(S) = −∞` (no self-loops).
4. Add Gaussian jitter `~ N(0, 0.05²)` to every entry — this prevents perfect
   ties when the underlying fingerprints are near-identical.
5. Retain entries above the `τ`-th percentile of the full similarity
   distribution (default `τ = 97.5`).
6. Min-max-normalise the surviving weights into `[0.05, 1.0]`.

The resulting graph has ~25 K directed weighted edges with a heavy-tailed
degree distribution (mean out-degree 25, max 95).

The intuition behind this construction is operational: in a real digital-twin
deployment, trust between assets typically arises from similarity of operating
profile (e.g., two pumps with similar load history are mutually informative for
predictive maintenance). The synthetic graph captures this with explicit
control over edge density via the percentile cutoff.

---

## 4. File layout

| File | Format | Shape / size | Description |
|---|---|---|---|
| `regimes.npz`      | NumPy compressed | `(N, T)` `int8`  | Latent regime per asset per minute |
| `fingerprints.npy` | NumPy            | `(N, f)` `float32` | PCA-reduced behavioural summaries |
| `trust_edges.npy`  | NumPy            | `(E, 3)` `float32` | `[src, dst, weight]` |
| `trust_edges.csv`  | CSV              | E rows          | Same, human-readable |
| `interactions.npy` | NumPy            | `(M, 5)` `float32` | `[asset, action, t_sec, reward, regime]` |
| `interactions.csv` | CSV              | M rows          | Same, human-readable |
| `config.json`      | JSON             | —               | Full generator configuration |
| `summary.json`     | JSON             | —               | Pre-computed statistics |

Default scale: `N = 1 000`, `T = 129 600`, `f = 10`, `E ≈ 25 K`, `M ≈ 250 K`.

---

## 5. Numerical reproducibility

The generator uses **only** `numpy.random.default_rng`, whose PCG64 algorithm
and `SeedSequence` are platform-independent (verified against NumPy 1.20 — 2.4
on x86_64-linux, arm64-darwin, and x86_64-windows). Given identical inputs:

```bash
python src/generator.py --seed 42 --output data --quiet
md5sum data/*.npy data/*.npz
```

produces the same checksums on every supported platform. The reference
checksums for `seed = 42` and default config are in
[`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## 6. Extending the dataset

The most common extensions:

| Want | How |
|---|---|
| More assets | `GeneratorConfig(num_assets=…)` |
| Longer horizon | `GeneratorConfig(duration_days=…)` |
| More aggressive failure rate | Lower `weibull_lambda` |
| Denser trust graph | Lower `trust_edge_threshold_pct` |
| Different sensor profile | Override `sensor_dim` and re-tune `_sample_regime_dynamics` |
| Heterogeneous asset classes | Run `generate()` multiple times with different seeds and concatenate the arrays (re-indexing asset IDs) |

For most extensions, no code edit is needed — pass the override to
`GeneratorConfig(...)` and re-run. For structural changes (e.g., adding a
fourth regime), see the inline docstrings in `src/generator.py`.
