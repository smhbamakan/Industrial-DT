"""
Convert the Industrial-DT dataset into a PyTorch Geometric heterogeneous graph
suitable for GNN-based trust propagation (e.g., the GAT module described in
Section 4.1 of the paper).

Requires:
    pip install torch torch-geometric

If you don't have PyG installed, the script will run a *mock* conversion that
prints the graph structure instead.

Run:
    python examples/02_pytorch_geometric.py
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from generator import load

DATA_DIR = Path(__file__).parent.parent / "data"


def build_pyg_data(bundle: dict):
    """
    Build a HeteroData object with two node types ('asset', 'action') and three
    edge types:
        ('asset', 'trusts', 'asset')         — directed trust edges
        ('asset', 'interacts', 'action')     — interaction edges (with reward)
        ('action', 'rev_interacts', 'asset') — reverse interaction edges
    """
    try:
        import torch
        from torch_geometric.data import HeteroData
    except ImportError:
        print("PyTorch Geometric not installed — running in mock mode.\n")
        return _mock_summary(bundle)

    fp     = bundle["fingerprints"]
    trust  = bundle["trust_edges"]
    inter  = bundle["interactions"]
    n_assets  = bundle["summary"]["num_assets"]
    n_actions = bundle["summary"]["num_actions"]

    data = HeteroData()

    # Asset features: 10-dim behavioural fingerprint
    data["asset"].x = torch.from_numpy(fp).float()
    # Action features: one-hot for simplicity; replace with learned embeddings as needed
    data["action"].x = torch.eye(n_actions, dtype=torch.float32)

    # Trust edges
    trust_src = torch.from_numpy(trust[:, 0].astype(np.int64))
    trust_dst = torch.from_numpy(trust[:, 1].astype(np.int64))
    trust_w   = torch.from_numpy(trust[:, 2].astype(np.float32))
    data["asset", "trusts", "asset"].edge_index = torch.stack([trust_src, trust_dst])
    data["asset", "trusts", "asset"].edge_weight = trust_w

    # Interaction edges (asset -> action, with reward as edge feature)
    inter_a = torch.from_numpy(inter[:, 0].astype(np.int64))
    inter_x = torch.from_numpy(inter[:, 1].astype(np.int64))
    inter_r = torch.from_numpy(inter[:, 3].astype(np.float32)).unsqueeze(-1)
    data["asset", "interacts", "action"].edge_index = torch.stack([inter_a, inter_x])
    data["asset", "interacts", "action"].edge_attr  = inter_r

    # Reverse edges for message passing
    data["action", "rev_interacts", "asset"].edge_index = torch.stack([inter_x, inter_a])
    data["action", "rev_interacts", "asset"].edge_attr  = inter_r

    return data


def _mock_summary(bundle: dict):
    """Print graph structure without instantiating PyG objects."""
    print(f"Heterogeneous graph schema:")
    print(f"  node types:")
    print(f"    asset:   {bundle['summary']['num_assets']:>6d}  "
          f"x = (n, {bundle['fingerprints'].shape[1]})")
    print(f"    action:  {bundle['summary']['num_actions']:>6d}  "
          f"x = (n, {bundle['summary']['num_actions']}) one-hot")
    print(f"  edge types:")
    print(f"    (asset, trusts, asset):     "
          f"{bundle['trust_edges'].shape[0]:>6d} edges, weighted")
    print(f"    (asset, interacts, action): "
          f"{bundle['interactions'].shape[0]:>6d} edges, reward attr")
    print(f"    (action, rev_interacts, asset): "
          f"{bundle['interactions'].shape[0]:>6d} edges (reverse)")


def main():
    bundle = load(DATA_DIR)
    out = build_pyg_data(bundle)
    if out is not None:                 # PyG installed
        print(out)
        print("\nReady for GNN training. Example next steps:")
        print("  from torch_geometric.nn import GATConv, to_hetero")
        print("  model = to_hetero(GAT(...), out.metadata())")


if __name__ == "__main__":
    main()
