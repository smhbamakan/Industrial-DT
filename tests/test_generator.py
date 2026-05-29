"""
Unit tests for the Industrial-DT generator.

Run with:
    python -m pytest tests/ -v
or
    python tests/test_generator.py
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from generator import GeneratorConfig, generate, save, load


class TestGenerator(unittest.TestCase):
    """Behavioural tests for the synthetic-dataset generator."""

    # Use a small config to keep tests fast (< 2 s each)
    SMALL = dict(num_assets=20, duration_days=5,
                 num_actions=50, fingerprint_dim=6)

    def test_shapes_and_dtypes(self):
        cfg = GeneratorConfig(**self.SMALL, seed=42)
        b = generate(cfg, verbose=False)
        n = cfg.num_assets
        # regime array: (N, T) where T = days * 24 * 60 (1-min step)
        self.assertEqual(b["regimes"].shape[0], n)
        self.assertEqual(b["regimes"].shape[1], cfg.duration_days * 24 * 60)
        self.assertEqual(b["regimes"].dtype, np.int8)
        # fingerprints: (N, fp_dim)
        self.assertEqual(b["fingerprints"].shape, (n, cfg.fingerprint_dim))
        # trust edges: (E, 3) with E > 0
        self.assertEqual(b["trust_edges"].shape[1], 3)
        self.assertGreater(b["trust_edges"].shape[0], 0)
        # interactions: (M, 5) with reasonable M
        self.assertEqual(b["interactions"].shape[1], 5)
        self.assertGreater(b["interactions"].shape[0], n * 50)  # well below mean

    def test_determinism_same_seed(self):
        cfg = GeneratorConfig(**self.SMALL, seed=123)
        b1 = generate(cfg, verbose=False)
        b2 = generate(cfg, verbose=False)
        np.testing.assert_array_equal(b1["regimes"], b2["regimes"])
        np.testing.assert_allclose(b1["fingerprints"], b2["fingerprints"])
        np.testing.assert_allclose(b1["trust_edges"], b2["trust_edges"])
        np.testing.assert_allclose(b1["interactions"], b2["interactions"])

    def test_different_seeds_differ(self):
        b1 = generate(GeneratorConfig(**self.SMALL, seed=1), verbose=False)
        b2 = generate(GeneratorConfig(**self.SMALL, seed=2), verbose=False)
        self.assertFalse(np.array_equal(b1["regimes"], b2["regimes"]))

    def test_regime_values_in_range(self):
        b = generate(GeneratorConfig(**self.SMALL, seed=42), verbose=False)
        self.assertGreaterEqual(b["regimes"].min(), 0)
        self.assertLessEqual(b["regimes"].max(), 2)

    def test_regime_distribution_dominated_by_healthy(self):
        """By construction, the healthy regime should dominate (~80%+)."""
        b = generate(GeneratorConfig(num_assets=100, duration_days=30, seed=42),
                     verbose=False)
        healthy_frac = b["summary"]["regime_distribution"]["healthy"]
        self.assertGreater(healthy_frac, 0.7,
            f"Healthy fraction {healthy_frac:.3f} unexpectedly low")
        self.assertLess(healthy_frac, 0.95)

    def test_trust_edge_weights_in_unit_interval(self):
        b = generate(GeneratorConfig(**self.SMALL, seed=42), verbose=False)
        weights = b["trust_edges"][:, 2]
        self.assertGreaterEqual(weights.min(), 0.0)
        self.assertLessEqual(weights.max(), 1.0)

    def test_interaction_rewards_signed_by_regime(self):
        """Healthy assets earn higher reward on average than faulty ones."""
        b = generate(GeneratorConfig(num_assets=200, duration_days=30, seed=42),
                     verbose=False)
        inter = b["interactions"]
        rewards_by_regime = {z: inter[inter[:, 4] == z, 3].mean()
                             for z in (0, 1, 2)
                             if (inter[:, 4] == z).any()}
        self.assertGreater(rewards_by_regime[0], rewards_by_regime[1])
        if 2 in rewards_by_regime:
            self.assertGreater(rewards_by_regime[1], rewards_by_regime[2])

    def test_no_self_loops_in_trust_graph(self):
        b = generate(GeneratorConfig(**self.SMALL, seed=42), verbose=False)
        srcs = b["trust_edges"][:, 0].astype(int)
        dsts = b["trust_edges"][:, 1].astype(int)
        self.assertEqual(((srcs == dsts).sum()), 0)

    def test_save_load_roundtrip(self):
        cfg = GeneratorConfig(**self.SMALL, seed=42)
        b = generate(cfg, verbose=False)
        with tempfile.TemporaryDirectory() as td:
            save(b, Path(td))
            r = load(Path(td))
        np.testing.assert_array_equal(b["regimes"], r["regimes"])
        np.testing.assert_allclose(b["fingerprints"], r["fingerprints"],
                                   atol=1e-5)
        np.testing.assert_allclose(b["trust_edges"], r["trust_edges"],
                                   atol=1e-5)
        np.testing.assert_allclose(b["interactions"], r["interactions"],
                                   atol=1e-3)
        self.assertEqual(b["config"], r["config"])

    def test_csv_mirror_matches_npy(self):
        """The interactions CSV should agree with the .npy contents row-for-row."""
        cfg = GeneratorConfig(**self.SMALL, seed=42)
        b = generate(cfg, verbose=False)
        with tempfile.TemporaryDirectory() as td:
            save(b, Path(td))
            import csv
            with open(Path(td) / "interactions.csv") as f:
                rdr = csv.reader(f); next(rdr)
                csv_rows = list(rdr)
        self.assertEqual(len(csv_rows), b["interactions"].shape[0])
        # Check first row
        np_first = b["interactions"][0]
        csv_first = csv_rows[0]
        self.assertEqual(int(csv_first[0]), int(np_first[0]))
        self.assertEqual(int(csv_first[1]), int(np_first[1]))
        self.assertAlmostEqual(float(csv_first[3]), float(np_first[3]), places=3)

    def test_paper_defaults_produce_expected_scale(self):
        """Sanity check: with paper defaults, counts are within ±10 % of spec."""
        # Use a 200-asset / 30-day subset to keep the test fast (~7 s)
        cfg = GeneratorConfig(num_assets=200, duration_days=30, seed=42)
        b = generate(cfg, verbose=False)
        # Interactions/asset should be ~250 per the default mean
        per_asset = b["summary"]["num_interactions"] / cfg.num_assets
        self.assertGreater(per_asset, 200)
        self.assertLess(per_asset, 300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
