import torch
from . import register_loss
from .dilate_loss import dilate_loss
from .tildeq_loss import tildeq_loss

@register_loss("dilate_tildeq_loss")
def dilate_tildeq_loss(
    outputs, targets,
    w_dilate: float = 0.5,
    w_tildeq: float = 0.6,
    dilate_alpha: float = 0.5,
    dilate_gamma: float = 0.01,
    tildeq_alpha: float = 0.5,
    tildeq_gamma: float = 0.0,
):
    l_dilate = dilate_loss(outputs, targets, alpha=dilate_alpha, gamma=dilate_gamma)
    l_tildeq = tildeq_loss(outputs, targets, alpha=tildeq_alpha, gamma=tildeq_gamma)

    loss = w_dilate * l_dilate + w_tildeq * l_tildeq
    assert loss == loss, "Loss Nan!"
    return loss
