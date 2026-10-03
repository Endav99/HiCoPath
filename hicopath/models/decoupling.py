import torch
from torch import nn


class ResidualBranch(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, output_dim)
        self.fc2 = nn.Linear(output_dim, output_dim)
        self.residual = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.gelu(self.fc1(x))
        h = self.dropout(h)
        return self.norm(self.fc2(h) + self.residual(x))


class ComplementaryDecoupling(nn.Module):
    def __init__(self, input_dim: int, feature_dim: int, dropout: float):
        super().__init__()
        self.morphology = ResidualBranch(input_dim, feature_dim, dropout)
        self.semantic = ResidualBranch(input_dim, feature_dim, dropout)

    def forward(self, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.morphology(g), self.semantic(g)
