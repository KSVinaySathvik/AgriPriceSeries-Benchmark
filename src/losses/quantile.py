from __future__ import annotations

import torch

from . import register_loss


def _pinball(pred, target, quantiles):
    if pred.ndim != target.ndim + 1:
        raise ValueError("Quantile predictions must have one extra trailing dimension")
    quantiles_t = torch.as_tensor(quantiles, dtype=pred.dtype, device=pred.device)
    if pred.shape[-1] != len(quantiles_t):
        raise ValueError("Prediction last dimension must match number of quantiles")
    target = target.unsqueeze(-1)
    errors = target - pred
    q = quantiles_t.view(*([1] * (pred.ndim - 1)), -1)
    return torch.maximum(q * errors, (q - 1.0) * errors)


@register_loss("quantile")
def quantile_loss(pred, target, quantiles=(0.1, 0.5, 0.9), **kwargs):
    return _pinball(pred, target, quantiles).mean()

