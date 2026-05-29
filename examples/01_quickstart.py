"""
Quickstart example: load the Industrial-DT dataset and print summary statistics.

Run:
    python examples/01_quickstart.py
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from generator import load

DATA_DIR = Path(__file__).parent.parent / "data"


def main():
    bundle = load(DATA_DIR)

    print("=" * 60)
    print("Industrial-DT dataset — quickstart")
    print("=" * 60)

    summary = bundle["summary"]
    print(f"\nNumber of assets       : {summary['num_assets']:>10,}")
    print(f"Number of actions      : {summary['num_actions']:>10,}")
    print(f"Duration (days)        : {summary['duration_days']:>10}")
    print(f"Total interactions     : {summary['num_interactions']:>10,}")
    print(f"Total trust edges      : {summary['num_trust_edges']:>10,}")
    print(f"Mean failure time (h)  : {summary['mean_failure_time_hours']:>10.1f}")
    print(f"Generation wall-clock  : {summary['wall_clock_seconds']:>10.1f} s")

    print("\nRegime distribution (mean across assets):")
    for name, frac in summary["regime_distribution"].items():
        bar = "█" * int(frac * 50)
        print(f"  {name:>10s} {frac:6.3%}  {bar}")

    print("\nArray shapes / dtypes:")
    for k in ("regimes", "fingerprints", "trust_edges", "interactions"):
        a = bundle[k]
        print(f"  {k:>14s}  {str(a.shape):>20s}  {a.dtype}")

    # First few interactions
    print("\nFirst 5 interactions  [asset, action, t_sec, reward, regime]:")
    for row in bundle["interactions"][:5]:
        print(f"  asset={int(row[0]):4d}  action={int(row[1]):3d}  "
              f"t={int(row[2]):7d}s  r={row[3]:+.3f}  z={int(row[4])}")

    # Trust-graph node-degree distribution
    src = bundle["trust_edges"][:, 0].astype(int)
    out_deg = np.bincount(src, minlength=summary["num_assets"])
    print(f"\nTrust out-degree:  mean={out_deg.mean():.1f}  "
          f"min={out_deg.min()}  max={out_deg.max()}  "
          f"std={out_deg.std():.1f}")


if __name__ == "__main__":
    main()
