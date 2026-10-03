import torch
from torch import nn


class ReliabilityAwareFusion(nn.Module):
    def __init__(self, input_dim: int, fusion_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.morphology_proj = nn.Linear(input_dim, fusion_dim)
        self.semantic_proj = nn.Linear(input_dim, fusion_dim)
        self.reliability = nn.Sequential(
            nn.Linear(fusion_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, m: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mt = self.morphology_proj(m)
        st = self.semantic_proj(s)
        interaction = torch.cat([mt, st, torch.abs(mt - st), mt * st], dim=-1)
        rho = self.reliability(interaction)
        gamma = torch.softmax(rho, dim=-1)
        h = gamma[:, :1] * mt + gamma[:, 1:] * st
        return h, gamma
