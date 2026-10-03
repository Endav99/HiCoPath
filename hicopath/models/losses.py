import torch
import torch.nn.functional as F


def complementary_loss(m: torch.Tensor, s: torch.Tensor, lambda_ins: float, lambda_cov: float) -> torch.Tensor:
    cos = F.cosine_similarity(m, s, dim=-1)
    instance_term = cos.pow(2).mean()
    if m.shape[0] < 2:
        covariance_term = m.new_zeros(())
    else:
        mc = m - m.mean(dim=0, keepdim=True)
        sc = s - s.mean(dim=0, keepdim=True)
        cross_cov = mc.transpose(0, 1) @ sc / (m.shape[0] - 1)
        covariance_term = cross_cov.pow(2).sum()
    return lambda_ins * instance_term + lambda_cov * covariance_term


def cox_partial_likelihood_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(time, descending=True)
    risk = risk[order]
    event = event[order]
    log_cumsum = torch.logcumsumexp(risk, dim=0)
    partial = risk - log_cumsum
    denom = event.sum().clamp_min(1.0)
    return -(partial * event).sum() / denom
