import math

import torch
import torch.nn.functional as F
from torch import nn


def masked_softmax(logits: torch.Tensor, mask: torch.Tensor, dim: int, temperature: float) -> torch.Tensor:
    scaled = logits / temperature
    scaled = scaled.masked_fill(~mask, torch.finfo(scaled.dtype).min)
    probs = torch.softmax(scaled, dim=dim)
    probs = probs * mask.to(probs.dtype)
    return probs / probs.sum(dim=dim, keepdim=True).clamp_min(1e-8)


class HierarchicalSemanticRouter(nn.Module):
    def __init__(self, visual_dim: int, text_dim: int, routing_dim: int, temperature: float):
        super().__init__()
        self.temperature = temperature
        self.routing_dim = routing_dim
        self.text_adapter = nn.Identity() if text_dim == routing_dim else nn.Linear(text_dim, routing_dim)
        self.query = nn.Linear(visual_dim, routing_dim)
        self.root_query = nn.Linear(routing_dim, routing_dim)
        self.root_text = nn.Linear(routing_dim, routing_dim)
        self.root_norm = nn.LayerNorm(routing_dim)
        self.attr_q = nn.Linear(routing_dim, routing_dim)
        self.attr_k = nn.Linear(routing_dim, routing_dim)
        self.parent = nn.Linear(routing_dim, routing_dim)
        self.attr_query_norm = nn.LayerNorm(routing_dim)
        self.desc_q = nn.Linear(routing_dim, routing_dim)
        self.desc_k = nn.Linear(routing_dim, routing_dim)
        self.desc_v = nn.Linear(routing_dim, routing_dim)
        self.attr_value_norm = nn.LayerNorm(routing_dim)
        self.attr_v = nn.Linear(routing_dim, routing_dim)
        self.path_norm = nn.LayerNorm(routing_dim)
        self.score_q = nn.Linear(routing_dim, routing_dim)
        self.score_p = nn.Linear(routing_dim, routing_dim)
        self.fuse_q = nn.Linear(routing_dim, routing_dim)
        self.fuse_p = nn.Linear(routing_dim, routing_dim)
        self.fuse_norm = nn.LayerNorm(routing_dim)

    def _adapt_text(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.text_adapter(x), dim=-1)

    def forward(self, s: torch.Tensor, bank: dict, task: str) -> dict:
        root = self._adapt_text(bank["root"])
        attributes = self._adapt_text(bank["attributes"])
        descriptions = self._adapt_text(bank["descriptions"])
        attr_mask = bank["attribute_mask"].bool()
        desc_mask = bank["description_mask"].bool()
        q = F.normalize(self.query(s), dim=-1)
        q_root = self.root_norm(self.root_query(q).unsqueeze(1) + self.root_text(root).unsqueeze(0))
        aq = self.attr_q(q_root).unsqueeze(2)
        ak = self.attr_k(attributes).unsqueeze(0)
        attr_logits = (aq * ak).sum(dim=-1) / math.sqrt(self.routing_dim)
        alpha = masked_softmax(attr_logits, attr_mask.unsqueeze(0), dim=-1, temperature=self.temperature)
        q_attr = self.attr_query_norm(q_root.unsqueeze(2) + self.parent(attributes).unsqueeze(0))
        dq = self.desc_q(q_attr).unsqueeze(3)
        dk = self.desc_k(descriptions).unsqueeze(0)
        desc_logits = (dq * dk).sum(dim=-1) / math.sqrt(self.routing_dim)
        beta = masked_softmax(desc_logits, desc_mask.unsqueeze(0), dim=-1, temperature=self.temperature)
        dv = self.desc_v(descriptions).unsqueeze(0)
        desc_agg = torch.sum(beta.unsqueeze(-1) * dv, dim=3)
        attr_tilde = self.attr_value_norm(attributes.unsqueeze(0) + desc_agg)
        path = root.unsqueeze(0) + torch.sum(alpha.unsqueeze(-1) * self.attr_v(attr_tilde), dim=2)
        path = self.path_norm(path)
        score_q = F.normalize(self.score_q(q), dim=-1).unsqueeze(1)
        score_p = F.normalize(self.score_p(path), dim=-1)
        semantic_logits = torch.sum(score_q * score_p, dim=-1)
        if task == "classification":
            eta = torch.softmax(semantic_logits, dim=-1)
            semantic = self.fuse_norm(self.fuse_q(q) + torch.sum(eta.unsqueeze(-1) * self.fuse_p(path), dim=1))
        elif task == "survival":
            if path.shape[1] != 1:
                raise ValueError("Survival routing requires exactly one cohort-specific PAT")
            eta = None
            semantic = self.fuse_norm(self.fuse_q(q) + self.fuse_p(path[:, 0]))
        else:
            raise ValueError(f"Unsupported task: {task}")
        return {
            "query": q,
            "path": path,
            "semantic": semantic,
            "semantic_logits": semantic_logits,
            "alpha": alpha,
            "beta": beta,
            "eta": eta,
        }
