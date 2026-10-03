import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hicopath.metrics.classification import classification_metrics
from hicopath.models import complementary_loss
from .common import move_batch


def train_epoch(model, loader: DataLoader, pat_bank: dict, optimizer, device: torch.device, loss_cfg: dict) -> float:
    model.train()
    total = 0.0
    count = 0
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["features"], batch["mask"], pat_bank, "classification")
        main_loss = F.cross_entropy(out["logits"], batch["label"])
        morphology_loss = F.cross_entropy(out["morphology_logits"], batch["label"])
        semantic_loss = F.cross_entropy(out["semantic_logits"], batch["label"])
        comp = complementary_loss(out["m"], out["s"], float(loss_cfg["lambda_ins"]), float(loss_cfg["lambda_cov"]))
        loss = main_loss + float(loss_cfg["lambda_m"]) * morphology_loss + float(loss_cfg["lambda_s"]) * semantic_loss + float(loss_cfg["lambda_comp"]) * comp
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * batch["label"].shape[0]
        count += batch["label"].shape[0]
    return total / max(count, 1)


@torch.no_grad()
def evaluate(model, loader: DataLoader, pat_bank: dict, device: torch.device) -> dict:
    model.eval()
    labels = []
    probs = []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["features"], batch["mask"], pat_bank, "classification")
        labels.append(batch["label"].cpu().numpy())
        probs.append(torch.softmax(out["logits"], dim=-1).cpu().numpy())
    y = np.concatenate(labels)
    p = np.concatenate(probs)
    metrics = classification_metrics(y, p)
    metrics["labels"] = y
    metrics["probs"] = p
    return metrics
