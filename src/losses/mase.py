from __future__ import annotations

import torch

from . import register_loss


def _seasonal_naive_scale(train_series: torch.Tensor, seasonality: int, eps: float = 1e-8):
    if train_series.ndim == 1:
        train_series = train_series.unsqueeze(-1)
    if train_series.shape[0] <= seasonality:
        return torch.ones(train_series.shape[-1], device=train_series.device, dtype=train_series.dtype)
    diffs = torch.abs(train_series[seasonality:] - train_series[:-seasonality])
    scale = diffs.mean(dim=0)
    return torch.clamp(scale, min=eps)


@register_loss("mase")
def mase_loss(pred, target, train_series=None, seasonality: int = 1, scale=None, **kwargs):
    if scale is None:
        if train_series is None:
            raise ValueError("mase loss needs train_series or scale")
        scale = _seasonal_naive_scale(train_series, seasonality=seasonality)
    if not torch.is_tensor(scale):
        scale = torch.as_tensor(scale, dtype=pred.dtype, device=pred.device)
    else:
        scale = scale.to(device=pred.device, dtype=pred.dtype)
    while scale.ndim < pred.ndim:
        scale = scale.unsqueeze(0)
    return torch.mean(torch.abs(pred - target) / scale)

