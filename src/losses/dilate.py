from __future__ import annotations

import torch

from . import register_loss


def _pairwise_distances(x, y):
    if x.ndim == 2:
        x = x.unsqueeze(-1)
    if y.ndim == 2:
        y = y.unsqueeze(-1)
    x = x.float()
    y = y.float()
    return torch.cdist(x, y, p=2) ** 2


def _soft_dtw(distances, gamma: float):
    batch, n, m = distances.shape
    r = torch.full((batch, n + 1, m + 1), float("inf"), device=distances.device, dtype=distances.dtype)
    r[:, 0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            prev = torch.stack((r[:, i - 1, j], r[:, i, j - 1], r[:, i - 1, j - 1]), dim=-1)
            softmin = -gamma * torch.logsumexp(-prev / gamma, dim=-1)
            r[:, i, j] = distances[:, i - 1, j - 1] + softmin
    return r[:, n, m]


def _temporal_penalty(pred, target):
    pred_cum = torch.cumsum(pred, dim=1)
    target_cum = torch.cumsum(target, dim=1)
    return torch.mean(torch.abs(pred_cum - target_cum))


@register_loss("dilate")
def dilate_loss(pred, target, alpha: float = 0.5, gamma: float = 0.01, **kwargs):
    if pred.ndim == 2:
        pred = pred.unsqueeze(-1)
    if target.ndim == 2:
        target = target.unsqueeze(-1)
    losses = []
    for channel in range(pred.shape[-1]):
        distances = _pairwise_distances(pred[:, :, channel], target[:, :, channel])
        shape = _soft_dtw(distances, gamma=gamma)
        temporal = _temporal_penalty(pred[:, :, channel], target[:, :, channel])
        losses.append(alpha * shape.mean() + (1.0 - alpha) * temporal)
    return torch.stack(losses).mean()

