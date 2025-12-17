"""
Alternative Deep Learning Architectures for Dead Code Detection

This file is intentionally minimal for the course experiments:
- TransformerClassifier: self-attention over feature tokens/groups
- GNNClassifier: message passing on the call graph (PyTorch Geometric)

Usage:
    from alternative_models import create_model
    model = create_model("transformer", input_dim=9)
    model = create_model("gnn", input_dim=9)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Optional dependency: PyTorch Geometric (needed only for GNN) ----
try:
    from torch_geometric.nn import GCNConv, global_mean_pool
    _PYG_AVAILABLE = True
except Exception:  # ImportError or other env issues
    GCNConv = None
    global_mean_pool = None
    _PYG_AVAILABLE = False


class TransformerClassifier(nn.Module):
    """Transformer-based classifier with self-attention.

    Input:
      - x can be (batch, features)              -> treated as seq_len=1
      - or      (batch, seq_len, input_dim)     -> proper token/group sequence
    Output:
      - logits of shape (batch, 2)
    """

    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.3):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        # If x is 2D: (batch, features) -> (batch, 1, d_model)
        if x.dim() == 2:
            x = self.input_projection(x)   # (batch, d_model)
            x = x.unsqueeze(1)             # (batch, 1, d_model)
        # If x is 3D: (batch, seq_len, input_dim) -> (batch, seq_len, d_model)
        elif x.dim() == 3:
            x = self.input_projection(x)   # (batch, seq_len, d_model)
        else:
            raise ValueError(
                f"TransformerClassifier expected 2D or 3D input, got shape {tuple(x.shape)}"
            )

        x = self.transformer(x)            # (batch, seq_len, d_model)
        x = x.mean(dim=1)                  # (batch, d_model)

        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


class GNNClassifier(nn.Module):
    """Graph Neural Network (GCN) for callgraph-based classification (node classification).

    Forward signature:
        logits = model(x, edge_index, batch=None)

    - x: (N, input_dim) node features
    - edge_index: (2, E) COO edge list (PyG format)
    - batch: optional (N,) vector for graph batching; if provided, global_mean_pool is used.

    NOTE: Requires torch_geometric.
    """

    def __init__(self, input_dim, hidden_dim=64, num_layers=3, dropout=0.3):
        super().__init__()
        if not _PYG_AVAILABLE:
            raise ImportError(
                "torch_geometric is required for GNNClassifier. Install torch-geometric first."
            )

        self.input_projection = nn.Linear(input_dim, hidden_dim)

        self.convs = nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden_dim, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x, edge_index, batch=None):
        x = self.input_projection(x)

        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = self.dropout(x)

        if batch is not None:
            x = global_mean_pool(x, batch)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def create_model(model_type, input_dim, **kwargs):
    """Factory function to create model architectures used in experiments.

    Args:
        model_type: "transformer" or "gnn"
        input_dim: number of input features (per node)
        kwargs: forwarded to the model constructor

    Returns:
        torch.nn.Module
    """

    models = {
        "transformer": TransformerClassifier,
        "gnn": GNNClassifier,
    }

    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")

    return models[model_type](input_dim, **kwargs)


if __name__ == "__main__":
    # Quick sanity checks (does not train)
    input_dim = 9
    batch_size = 4

    x = torch.randn(batch_size, input_dim)
    model = create_model("transformer", input_dim)
    y = model(x)
    print("Transformer (2D input) output:", y.shape)

    x_seq = torch.randn(batch_size, 3, input_dim)  # (batch, seq_len, input_dim)
    y_seq = model(x_seq)
    print("Transformer (3D input) output:", y_seq.shape)

    if _PYG_AVAILABLE:
        # Tiny 3-node graph
        x_nodes = torch.randn(3, input_dim)
        edge_index = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]], dtype=torch.long)  # (2, E)
        gnn = create_model("gnn", input_dim)
        out = gnn(x_nodes, edge_index)
        print("GNN output:", out.shape)
    else:
        print("torch_geometric not installed; skipping GNN sanity check.")
