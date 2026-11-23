import torch
from . import register_loss
from .dilate_loss import dilate_loss
from .tildeq_loss import tildeq_loss
from .tdalign_loss import tdalign_loss

@register_loss("dilate_tildeq_tdalign_loss")
def dilate_tildeq_tdalign_loss(
    outputs, targets, last_input_step=None,
    w_dilate: float = 0.4,
    w_tildeq: float = 0.3,
    w_tdalign: float = 1.0,
    dilate_alpha: float = 0.5,
    dilate_gamma: float = 0.01,
    tildeq_alpha: float = 0.5,
    tildeq_gamma: float = 0.0,
    tdalign_base_loss: str = "mse",
):
    l_dilate = dilate_loss(outputs, targets, alpha=dilate_alpha, gamma=dilate_gamma)
    l_tildeq = tildeq_loss(outputs, targets, alpha=tildeq_alpha, gamma=tildeq_gamma)
    l_tdalign = tdalign_loss(outputs, targets, last_input_step, base_loss=tdalign_base_loss)

    loss = w_dilate * l_dilate + w_tildeq * l_tildeq + w_tdalign * l_tdalign
    assert loss == loss, "Loss Nan!"
    return loss
