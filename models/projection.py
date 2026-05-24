import torch.nn as nn


class ProjectionHead(nn.Module):
    def __init__(self, in_dim=64, hidden_dim=128, out_dim=64):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.mlp(x)