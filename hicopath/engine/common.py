import torch

from hicopath.models import HiCoPath


def build_model(config: dict, text_dim: int) -> HiCoPath:
    m = config["model"]
    return HiCoPath(
        input_dim=int(m["input_dim"]),
        hidden_dim=int(m["hidden_dim"]),
        attention_dim=int(m["attention_dim"]),
        text_dim=int(text_dim),
        routing_dim=int(m["routing_dim"]),
        fusion_dim=int(m["fusion_dim"]),
        reliability_hidden_dim=int(m["reliability_hidden_dim"]),
        num_classes=int(m.get("num_classes", 2)),
        temperature=float(m["tau"]),
        dropout=float(m["dropout"]),
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    result = {}
    for key, value in batch.items():
        result[key] = value.to(device) if torch.is_tensor(value) else value
    return result
