from __future__ import annotations

import torch

from . import register_loss


@register_loss("fredf_loss")
def fredf_loss(pred, target, alpha: float = 0.6, **kwargs):
    """
    FreDF loss (Wang et al., "Learning to Forecast in the Frequency Domain").
    Aligns predictions and targets via FFT along the forecast horizon instead
    of comparing them pointwise in time, to avoid the label-autocorrelation
    bias in the standard direct-forecast objective.

    pred, target: shape [batch, pred_len, channels]
    alpha: weight on the frequency-domain term.
           alpha=1.0 -> pure frequency loss (a validated standalone option in the paper)
           alpha=0.0 -> falls back to plain time-domain MSE
           0 < alpha < 1 -> fused; the paper's ablation shows gains at both extremes and in between
    """
    freq_loss = torch.abs(
        torch.fft.rfft(pred, dim=1) - torch.fft.rfft(target, dim=1)
    ).mean()

    if alpha >= 1.0:
        return freq_loss

    time_loss = ((pred - target) ** 2).mean()
    return alpha * freq_loss + (1.0 - alpha) * time_loss
