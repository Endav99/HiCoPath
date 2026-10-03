import torch

from hicopath.models import HiCoPath


def build_bank(classes: int = 2, attributes: int = 5, descriptions: int = 2, dim: int = 512) -> dict:
    return {
        "category_names": [f"c{i}" for i in range(classes)],
        "root": torch.randn(classes, dim),
        "attributes": torch.randn(classes, attributes, dim),
        "descriptions": torch.randn(classes, attributes, descriptions, dim),
        "attribute_mask": torch.ones(classes, attributes, dtype=torch.bool),
        "description_mask": torch.ones(classes, attributes, descriptions, dtype=torch.bool),
    }


def test_classification_forward() -> None:
    model = HiCoPath(512, 512, 256, 512, 512, 512, 256, 2, 0.05, 0.1)
    x = torch.randn(3, 32, 512)
    mask = torch.ones(3, 32, dtype=torch.bool)
    out = model(x, mask, build_bank(), "classification")
    assert out["logits"].shape == (3, 2)
    assert out["semantic_logits"].shape == (3, 2)
    assert out["reliability"].shape == (3, 2)


def test_survival_forward() -> None:
    model = HiCoPath(512, 512, 256, 512, 512, 512, 256, 2, 0.1, 0.1)
    x = torch.randn(2, 16, 512)
    mask = torch.ones(2, 16, dtype=torch.bool)
    out = model(x, mask, build_bank(classes=1), "survival")
    assert out["risk"].shape == (2,)
