"""
Load the Industrial-DT dataset as pandas DataFrames and run a few basic analyses
that mirror Sections 6.5–6.7 of the paper (cold-start statistics, regime-specific
reward distributions, trust-graph degree distribution).

Run:
    python examples/03_pandas_analysis.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from generator import load

DATA_DIR = Path(__file__).parent.parent / "data"


def main():
    bundle = load(DATA_DIR)

    # --- 1. Build DataFrames ---
    interactions = pd.DataFrame(
        bundle["interactions"],
        columns=["asset_id", "action_id", "t_seconds", "reward", "regime"]
    )
    interactions[["asset_id", "action_id", "regime"]] = (
        interactions[["asset_id", "action_id", "regime"]].astype(int))

    trust = pd.DataFrame(
        bundle["trust_edges"],
        columns=["src_asset", "dst_asset", "trust_weight"]
    )
    trust[["src_asset", "dst_asset"]] = trust[["src_asset", "dst_asset"]].astype(int)

    print("interactions head():")
    print(interactions.head(), "\n")

    # --- 2. Cold-start analysis ---
    inter_per_asset = interactions.groupby("asset_id").size()
    cold_assets = inter_per_asset[inter_per_asset <= 5]
    print(f"Cold-start assets (≤5 interactions): {len(cold_assets):>5d}  "
          f"({100 * len(cold_assets) / bundle['summary']['num_assets']:.1f} % of total)")

    # --- 3. Reward by regime ---
    print("\nReward distribution by latent regime:")
    by_regime = interactions.groupby("regime")["reward"].agg(
        ["mean", "std", "count"])
    regime_names = bundle["config"]["regime_names"]
    by_regime.index = [regime_names[z] for z in by_regime.index]
    print(by_regime.round(3))

    # --- 4. Action popularity (head/tail items) ---
    print("\nTop-5 most-recommended actions:")
    top_actions = interactions["action_id"].value_counts().head(5)
    for act, n in top_actions.items():
        print(f"  action {act:>3d}  recommended {n:>5d} times")

    # --- 5. Trust-graph degree distribution ---
    out_deg = trust.groupby("src_asset").size()
    in_deg  = trust.groupby("dst_asset").size()
    print(f"\nTrust graph:")
    print(f"  out-degree:  mean={out_deg.mean():.2f}  std={out_deg.std():.2f}"
          f"  max={out_deg.max()}")
    print(f"  in-degree:   mean={in_deg.mean():.2f}  std={in_deg.std():.2f}"
          f"  max={in_deg.max()}")
    print(f"  mean trust weight: {trust['trust_weight'].mean():.3f}")


if __name__ == "__main__":
    main()
