import torch
from torch import nn

from .abmil import ABMIL
from .decoupling import ComplementaryDecoupling
from .fusion import ReliabilityAwareFusion
from .pat_router import HierarchicalSemanticRouter


class HiCoPath(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        attention_dim: int,
        text_dim: int,
        routing_dim: int,
        fusion_dim: int,
        reliability_hidden_dim: int,
        num_classes: int,
        temperature: float,
        dropout: float,
    ):
        super().__init__()
        self.abmil = ABMIL(input_dim, hidden_dim, attention_dim, dropout)
        self.decoupling = ComplementaryDecoupling(hidden_dim, routing_dim, dropout)
        self.router = HierarchicalSemanticRouter(routing_dim, text_dim, routing_dim, temperature)
        self.fusion = ReliabilityAwareFusion(routing_dim, fusion_dim, reliability_hidden_dim, dropout)
        self.morphology_head = nn.Linear(routing_dim, num_classes)
        self.classification_head = nn.Linear(fusion_dim, num_classes)
        self.survival_head = nn.Linear(fusion_dim, 1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor, pat_bank: dict, task: str) -> dict:
        g, attention = self.abmil(features, mask)
        m, s = self.decoupling(g)
        routing = self.router(s, pat_bank, task)
        h, reliability = self.fusion(m, routing["semantic"])
        out = {
            "g": g,
            "attention": attention,
            "m": m,
            "s": s,
            "semantic": routing["semantic"],
            "semantic_logits": routing["semantic_logits"],
            "alpha": routing["alpha"],
            "beta": routing["beta"],
            "eta": routing["eta"],
            "h": h,
            "reliability": reliability,
        }
        if task == "classification":
            out["logits"] = self.classification_head(h)
            out["morphology_logits"] = self.morphology_head(m)
        elif task == "survival":
            out["risk"] = self.survival_head(h).squeeze(-1)
        else:
            raise ValueError(f"Unsupported task: {task}")
        return out
