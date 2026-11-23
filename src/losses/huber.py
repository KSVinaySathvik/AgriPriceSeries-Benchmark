from __future__ import annotations

import torch
import torch.nn.functional as F

from . import register_loss


@register_loss("huber")
def huber_loss(pred, target, delta: float = 1.0, **kwargs):
    """
    Huber loss (a.k.a. smooth L1 loss).

    Behaves like MSE for small errors (|pred - target| <= delta) and like
    MAE for large errors (|pred - target| > delta), which makes it more
    robust to outliers/spikes than plain MSE while still being smooth
    (differentiable everywhere) unlike plain MAE.

    pred, target: any matching shape, e.g. (batch, seq_len) or
    (batch, seq_len, n_channels).
    """
    pred = pred.float()
    target = target.float()
    return F.huber_loss(pred, target, delta=delta, reduction="mean")
