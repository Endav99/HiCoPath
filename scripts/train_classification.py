import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from hicopath.config import load_config
from hicopath.data import FeatureBagDataset, collate_bags, load_pat_bank, load_patient_records
from hicopath.engine.classification import evaluate, train_epoch
from hicopath.engine.common import build_model
from hicopath.utils.io import ensure_dir, save_checkpoint
from hicopath.utils.seed import set_seed
from hicopath.utils.split import make_patient_folds


def run_fold(config: dict, fold: int, train_idx: np.ndarray, val_idx: np.ndarray, records, device: torch.device) -> dict:
    train_cfg = config["train"]
    data_cfg = config["data"]
    pat_bank = load_pat_bank(data_cfg["pat_embeddings"], device)
    text_dim = int(pat_bank["root"].shape[-1])
    model = build_model(config, text_dim).to(device)
    train_records = [records[i] for i in train_idx]
    val_records = [records[i] for i in val_idx]
    train_set = FeatureBagDataset(train_records, data_cfg.get("max_instances"), training=True)
    val_set = FeatureBagDataset(val_records, data_cfg.get("max_instances"), training=False)
    train_loader = DataLoader(train_set, batch_size=int(train_cfg["batch_size"]), shuffle=True, num_workers=int(train_cfg["num_workers"]), collate_fn=collate_bags, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=int(train_cfg["batch_size"]), shuffle=False, num_workers=int(train_cfg["num_workers"]), collate_fn=collate_bags, pin_memory=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(train_cfg["epochs"]), eta_min=float(train_cfg["min_lr"]))
    output_dir = ensure_dir(Path(config["output_dir"]) / f"fold_{fold}")
    best_auc = -1.0
    bad_epochs = 0
    history = []
    for epoch in range(int(train_cfg["epochs"])):
        loss = train_epoch(model, train_loader, pat_bank, optimizer, device, config["loss"])
        metrics = evaluate(model, val_loader, pat_bank, device)
        scheduler.step()
        row = {"epoch": epoch + 1, "loss": loss, "auc": metrics["auc"], "acc": metrics["acc"]}
        history.append(row)
        print(json.dumps({"fold": fold, **row}))
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            bad_epochs = 0
            save_checkpoint(output_dir / "best.pt", {"model": model.state_dict(), "config": config, "fold": fold, "metrics": {"auc": metrics["auc"], "acc": metrics["acc"]}})
        else:
            bad_epochs += 1
        if bad_epochs >= int(train_cfg["patience"]):
            break
    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    return {"fold": fold, "best_auc": best_auc}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, default=-1)
    args = parser.parse_args()
    config = load_config(args.config)
    seed = int(config["seed"])
    set_seed(seed)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    records = load_patient_records(config["data"]["metadata_csv"], "classification")
    strata = [int(record.label) for record in records]
    folds = make_patient_folds(strata, int(config["train"]["folds"]), seed)
    selected = range(len(folds)) if args.fold < 0 else [args.fold]
    summaries = []
    for fold in selected:
        train_idx, val_idx = folds[fold]
        summaries.append(run_fold(config, fold, train_idx, val_idx, records, device))
    output_dir = ensure_dir(config["output_dir"])
    with open(output_dir / "cv_summary.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)


if __name__ == "__main__":
    main()
