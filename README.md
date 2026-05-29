# Industrial-DT

> Synthetic digital-twin dataset for benchmarking trust-aware recommendation
> frameworks in industrial settings.

**Industrial-DT** is the synthetic dataset released alongside the paper
*"Digital Twin Trust-Based Recommendation Framework (DTT-RF): A Multi-Layered
Architecture for Intelligent Decision-Making."* It simulates 1 000 industrial
digital-twin instances over 90 days with three latent operating regimes,
Weibull-distributed time-to-failure, a catalogue of 500 maintenance / operational
actions, and an inter-asset trust graph induced by behavioural-fingerprint
similarity.

This repository contains the **generator code**, the **pre-generated default
dataset**, **examples** (NumPy / pandas / PyTorch Geometric), and a full **data
model specification** so that the dataset is bit-exactly reproducible from a
single seed.

---

## Quick links

| | |
|---|---|
| **Default dataset** (1 000 × 90 days, seed = 42)  | [`data/`](data/) — ≈13 MB |
| **Generator source** | [`src/generator.py`](src/generator.py) |
| **Quickstart example** | [`examples/01_quickstart.py`](examples/01_quickstart.py) |
| **Data model spec** | [`docs/DATA_MODEL.md`](docs/DATA_MODEL.md) |
| **Reproducibility checklist** | [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) |
| **Companion paper** | *DTT-RF*, [arXiv link forthcoming] |

---

## At a glance

| Property | Value |
|---|---|
| Number of assets (digital twins) | 1 000 |
| Number of actions (recommendation catalogue) | 500 |
| Simulated horizon | 90 days |
| Telemetry resolution | 1-minute step (downsampled from 1 Hz) |
| Sensor channels per asset | 8 |
| Total interactions | **248 563** |
| Total trust edges | **24 975** |
| Latent regimes | healthy (82 %), degrading (16 %), faulty (1.2 %) |
| Mean time-to-first-failure | 43 hours (Weibull k = 2.4, λ = 720 h) |
| Disk footprint | ≈13 MB (compressed) |
| Generation wall-clock (single CPU core) | ≈100 seconds |

---

## Installation

The generator depends only on **NumPy ≥ 1.20** and the standard library.

```bash
git clone https://github.com/<your-org>/industrial-dt.git
cd industrial-dt
pip install numpy        # only hard dependency
```

Optional dependencies for the examples:

```bash
pip install pandas                  # examples/03
pip install torch torch-geometric   # examples/02
pip install pytest                  # running the test suite
```

---

## Quickstart

### Load the pre-generated dataset

```python
from src.generator import load
bundle = load("data/")
print(bundle["summary"])
# {'num_assets': 1000, 'num_interactions': 248563, ...}
```

`bundle` is a plain `dict` with the following keys (all NumPy arrays):

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `regimes`      | `(N, T)`   | `int8`   | Latent operating regime per asset per 1-min step |
| `fingerprints` | `(N, 10)`  | `float32` | PCA-reduced behavioural signature per asset |
| `trust_edges`  | `(E, 3)`   | `float32` | `[src_asset, dst_asset, trust_weight]` |
| `interactions` | `(M, 5)`   | `float32` | `[asset, action, t_sec, reward, regime]` |
| `config`       | `dict`     | —        | Full generator configuration (for reproducibility) |
| `summary`      | `dict`     | —        | Pre-computed dataset statistics |

`N = 1000`, `T = 129 600` (1-minute steps × 90 days), `E ≈ 25 K`, `M ≈ 250 K`.

### Regenerate from scratch

```bash
python src/generator.py --output data --num-assets 1000 --days 90 --seed 42
```

Or programmatically:

```python
from src.generator import GeneratorConfig, generate, save

cfg = GeneratorConfig(num_assets=1000, duration_days=90, seed=42)
bundle = generate(cfg)
save(bundle, "data/")
```

### Smaller or larger variants

```bash
# Lightweight preview (5 s)
python src/generator.py --num-assets 100 --days 10 --output data-preview

# Stress-test scale (~10 min)
python src/generator.py --num-assets 5000 --days 90 --output data-large
```

---

## Data model (summary)

Every digital-twin asset follows a stochastic switching state-space model:

```
x_{t+1} = A_{z_t} · x_t  +  B_{z_t} · u_t  +  ξ_t,    ξ_t ~ N(0, Σ_{z_t})
```

where `z_t ∈ {healthy, degrading, faulty}` is a discrete latent regime evolving
according to a sticky Markov chain (`P_{ii} ≈ 0.99–0.999`). The time-to-first-
fault is biased to follow a Weibull(k = 2.4, λ = 720 h) distribution typical of
rotating equipment.

Inter-asset **trust edges** are induced post-hoc by cosine-similarity ranking
of 10-dimensional behavioural fingerprints (PCA of mean / std / quartile /
autocorrelation channel statistics). Edges with similarity above the 97.5 th
percentile are retained, yielding ≈25 K directed weighted edges with a
heavy-tailed degree distribution (mean out-degree 25, max 95).

**Interactions** are sampled per-asset (`~250 ± 40` per asset) with a mild
regime bias: healthy assets sample uniformly over the action catalogue,
degrading assets concentrate on the top 50 actions, and faulty assets concentrate
on the top 20. Rewards reflect the regime: `r ≈ +1` (healthy), `+0.3`
(degrading), `−0.5` (faulty), each with `σ ≈ 0.2`.

See [`docs/DATA_MODEL.md`](docs/DATA_MODEL.md) for the full formal specification.

---

## Examples

```bash
# 1) Print summary statistics + array shapes
python examples/01_quickstart.py

# 2) Convert to a PyTorch Geometric HeteroData graph
python examples/02_pytorch_geometric.py

# 3) Pandas-based analysis: cold-start, reward-by-regime, trust degrees
python examples/03_pandas_analysis.py
```

---

## Reproducibility

The dataset is **bit-exactly reproducible** from a single seed:

```bash
python src/generator.py --seed 42 --output data --quiet
md5sum data/*.npy data/*.npz
```

should always produce the same checksums on any platform with NumPy ≥ 1.20
(the `numpy.random.default_rng` SeedSequence is platform-independent).

The full reproducibility checklist — including how to verify regime statistics,
trust-graph properties, and time-to-failure distribution — is in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Intended use

Industrial-DT was built to be **deliberately lightweight**: it is a *proof-of-
concept* dataset designed to exercise every layer of the DTT-RF framework
without the legal and engineering burden of a real industrial deployment.
It is appropriate for:

- benchmarking GNN-based trust-propagation models;
- evaluating reinforcement-learning recommendation agents in the presence of
  closed-loop feedback and regime drift;
- testing federated-learning and differential-privacy mechanisms on
  graph-structured data;
- studying robustness to Sybil-style attacks on synthetic trust networks.

It is **not** appropriate for:

- claiming results that transfer to specific real-world plant data without
  follow-up empirical validation;
- training models intended for safety-critical deployment;
- inferring properties of any real industrial equipment.

---

## Citation

If you use Industrial-DT in a publication, please cite the companion paper:

```bibtex
@article{hosseinibamakan2025dttrf,
  title  = {Digital Twin Trust-Based Recommendation Framework (DTT-RF):
            A Multi-Layered Architecture for Intelligent Decision-Making},
  author = {Hosseini Bamakan, Seyed Mojtaba and Banaeian Far, Saeed
            and Mirzabagheri, Mahboubeh},
  year   = {2025},
  note   = {Industrial-DT synthetic dataset},
}
```

---

## Tests

```bash
python -m unittest tests.test_generator -v
```

Eleven behavioural tests cover determinism, shape correctness, save/load
roundtripping, statistical sanity checks, and reward-by-regime ordering.
The full suite runs in under 20 seconds.

---

## Contributing

Issues and PRs are welcome. Please run the test suite before submitting and
include a short note in `CHANGELOG.md` describing the change.

---

## License

MIT — see [`LICENSE`](LICENSE).
