from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class PatientRecord:
    patient_id: str
    feature_paths: list[str]
    label: int | None = None
    time: float | None = None
    event: int | None = None


def load_patient_records(metadata_csv: str | Path, task: str) -> list[PatientRecord]:
    df = pd.read_csv(metadata_csv)
    required = {"patient_id", "feature_path"}
    if task == "classification":
        required.add("label")
    if task == "survival":
        required.update({"time", "event"})
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")
    records = []
    for patient_id, group in df.groupby("patient_id", sort=False):
        paths = group["feature_path"].astype(str).tolist()
        if task == "classification":
            labels = group["label"].astype(int).unique().tolist()
            if len(labels) != 1:
                raise ValueError(f"Inconsistent labels for patient {patient_id}")
            records.append(PatientRecord(str(patient_id), paths, label=int(labels[0])))
        else:
            times = group["time"].astype(float).unique().tolist()
            events = group["event"].astype(int).unique().tolist()
            if len(times) != 1 or len(events) != 1:
                raise ValueError(f"Inconsistent survival data for patient {patient_id}")
            records.append(PatientRecord(str(patient_id), paths, time=float(times[0]), event=int(events[0])))
    return records


class FeatureBagDataset(Dataset):
    def __init__(self, records: list[PatientRecord], max_instances: int | None = None, training: bool = False):
        self.records = records
        self.max_instances = max_instances
        self.training = training

    def __len__(self) -> int:
        return len(self.records)

    def _load_features(self, paths: list[str]) -> torch.Tensor:
        tensors = []
        for path in paths:
            obj = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(obj, dict):
                tensor = obj.get("features", obj.get("x"))
            else:
                tensor = obj
            if tensor is None:
                raise ValueError(f"No feature tensor found in {path}")
            tensors.append(tensor.float())
        x = torch.cat(tensors, dim=0)
        if self.max_instances is not None and x.shape[0] > self.max_instances:
            if self.training:
                idx = torch.randperm(x.shape[0])[: self.max_instances]
            else:
                idx = torch.linspace(0, x.shape[0] - 1, self.max_instances).long()
            x = x[idx]
        return x

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        item = {"patient_id": record.patient_id, "features": self._load_features(record.feature_paths)}
        if record.label is not None:
            item["label"] = torch.tensor(record.label, dtype=torch.long)
        if record.time is not None:
            item["time"] = torch.tensor(record.time, dtype=torch.float32)
        if record.event is not None:
            item["event"] = torch.tensor(record.event, dtype=torch.float32)
        return item


def collate_bags(batch: list[dict]) -> dict:
    max_len = max(item["features"].shape[0] for item in batch)
    dim = batch[0]["features"].shape[1]
    features = torch.zeros(len(batch), max_len, dim, dtype=torch.float32)
    mask = torch.zeros(len(batch), max_len, dtype=torch.bool)
    for i, item in enumerate(batch):
        n = item["features"].shape[0]
        features[i, :n] = item["features"]
        mask[i, :n] = True
    out = {"patient_id": [item["patient_id"] for item in batch], "features": features, "mask": mask}
    for key in ("label", "time", "event"):
        if key in batch[0]:
            out[key] = torch.stack([item[key] for item in batch])
    return out
