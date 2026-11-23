from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import register_loss


@register_loss("mse")
def mse_loss(pred, target, **kwargs):
    return F.mse_loss(pred, target)


@register_loss("mae")
def mae_loss(pred, target, **kwargs):
    return F.l1_loss(pred, target)


@register_loss("huber")
def huber_loss(pred, target, delta: float = 1.0, **kwargs):
    return F.huber_loss(pred, target, delta=delta)


@register_loss("logcosh")
def logcosh_loss(pred, target, **kwargs):
    error = pred - target
    abs_error = torch.abs(error)
    return torch.mean(abs_error + F.softplus(-2.0 * abs_error) - math.log(2.0))

