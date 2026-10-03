import torch

from hicopath.models.losses import complementary_loss, cox_partial_likelihood_loss


def test_complementary_loss() -> None:
    m = torch.randn(8, 32)
    s = torch.randn(8, 32)
    loss = complementary_loss(m, s, 1.0, 0.1)
    assert torch.isfinite(loss)
    assert loss.ndim == 0


def test_cox_loss() -> None:
    risk = torch.tensor([0.2, 0.1, -0.3, 0.7])
    time = torch.tensor([8.0, 5.0, 10.0, 3.0])
    event = torch.tensor([1.0, 0.0, 1.0, 1.0])
    loss = cox_partial_likelihood_loss(risk, time, event)
    assert torch.isfinite(loss)
    assert loss.ndim == 0
