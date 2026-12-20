"""PyTorch classifiers for MLP and D-MPNN baselines."""
import torch
from chemprop.data import BatchMolGraph
from chemprop.nn import BondMessagePassing, MeanAggregation
from torch import nn


class MolecularClassifier(nn.Module):
    def __init__(self, name, graph_shape, config, descriptor_dim=200):
        super().__init__()
        self.encoder = None
        if name == "mlp":
            model_config = config["mlp"]
            width = descriptor_dim
            hidden = model_config["hidden_sizes"]
            dropout = model_config["dropout"]
        else:
            model_config = config["dmpnn"][name]
            hidden_size = model_config["hidden_size"]
            dropout = model_config["dropout"]
            self.encoder = BondMessagePassing(
                d_v=graph_shape[0],
                d_e=graph_shape[1],
                d_h=hidden_size,
                depth=model_config["depth"],
                dropout=dropout,
            )
            self.pool = MeanAggregation()
            width = descriptor_dim + hidden_size
            hidden = [hidden_size] * (model_config["ffn_layers"] - 1)

        layers = []
        for size in hidden:
            layers.extend([nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)])
            width = size
        self.head = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x, graphs, ids):
        if self.encoder is not None:
            batch = BatchMolGraph([graphs[i] for i in ids])
            batch.to(x.device)
            pooled = self.pool(self.encoder(batch), batch.batch)
            x = torch.cat([pooled, x], dim=1)
        return self.head(x).flatten()
