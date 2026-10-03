import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from hicopath.config import load_config
from hicopath.data import FeatureBagDataset, collate_bags, load_pat_bank, load_patient_records
from hicopath.engine.common import build_model
from hicopath.engine.survival import evaluate
from hicopath.utils.io import load_checkpoint
from hicopath.utils.split import make_patient_folds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    records = load_patient_records(config["data"]["metadata_csv"], "survival")
    folds = make_patient_folds([int(r.event) for r in records], int(config["train"]["folds"]), int(config["seed"]))
    _, val_idx = folds[args.fold]
    dataset = FeatureBagDataset([records[i] for i in val_idx], config["data"].get("max_instances"), training=False)
    loader = DataLoader(dataset, batch_size=int(config["train"]["batch_size"]), shuffle=False, num_workers=int(config["train"]["num_workers"]), collate_fn=collate_bags)
    pat_bank = load_pat_bank(config["data"]["pat_embeddings"], device)
    model = build_model(config, int(pat_bank["root"].shape[-1])).to(device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate(model, loader, pat_bank, device)
    print(json.dumps({"c_index": metrics["c_index"]}))
    np.savez("survival_predictions.npz", patient_id=np.asarray(metrics["patient_id"]), time=metrics["time"], event=metrics["event"], risk=metrics["risk"])


if __name__ == "__main__":
    main()
