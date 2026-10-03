import torch
from torch import nn


class ABMIL(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, attention_dim: int, dropout: float):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.attention_v = nn.Linear(hidden_dim, attention_dim)
        self.attention_u = nn.Linear(hidden_dim, attention_dim)
        self.attention_w = nn.Linear(attention_dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.project(x)
        a = torch.tanh(self.attention_v(h)) * torch.sigmoid(self.attention_u(h))
        a = self.attention_w(a).squeeze(-1)
        a = a.masked_fill(~mask, torch.finfo(a.dtype).min)
        a = torch.softmax(a, dim=1)
        g = torch.sum(a.unsqueeze(-1) * h, dim=1)
        return g, a
