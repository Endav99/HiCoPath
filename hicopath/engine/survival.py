import numpy as np
import torch
from torch.utils.data import DataLoader

from hicopath.metrics.survival import concordance_index
from hicopath.models import complementary_loss, cox_partial_likelihood_loss
from .common import move_batch


def train_epoch(model, loader: DataLoader, pat_bank: dict, optimizer, device: torch.device, loss_cfg: dict) -> float:
    model.train()
    total = 0.0
    count = 0
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["features"], batch["mask"], pat_bank, "survival")
        survival = cox_partial_likelihood_loss(out["risk"], batch["time"], batch["event"])
        comp = complementary_loss(out["m"], out["s"], float(loss_cfg["lambda_ins"]), float(loss_cfg["lambda_cov"]))
        loss = survival + float(loss_cfg["lambda_comp"]) * comp
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * batch["time"].shape[0]
        count += batch["time"].shape[0]
    return total / max(count, 1)


@torch.no_grad()
def evaluate(model, loader: DataLoader, pat_bank: dict, device: torch.device) -> dict:
    model.eval()
    times = []
    events = []
    risks = []
    patient_ids = []
    for batch in loader:
        batch = move_batch(batch, device)
        out = model(batch["features"], batch["mask"], pat_bank, "survival")
        times.append(batch["time"].cpu().numpy())
        events.append(batch["event"].cpu().numpy())
        risks.append(out["risk"].cpu().numpy())
        patient_ids.extend(batch["patient_id"])
    t = np.concatenate(times)
    e = np.concatenate(events)
    r = np.concatenate(risks)
    return {"c_index": concordance_index(t, e, r), "time": t, "event": e, "risk": r, "patient_id": patient_ids}
