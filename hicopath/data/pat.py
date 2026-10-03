from pathlib import Path

import torch


def load_pat_bank(path: str | Path, device: torch.device | str = "cpu") -> dict:
    bank = torch.load(path, map_location="cpu", weights_only=False)
    result = {"category_names": bank["category_names"]}
    for key in ("root", "attributes", "descriptions", "attribute_mask", "description_mask"):
        result[key] = bank[key].to(device)
    return result
