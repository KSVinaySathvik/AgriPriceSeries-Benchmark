from __future__ import annotations

import torch
import torch.nn.functional as F

from . import register_loss


def _extract_trend(x, window: int):
    """x: (batch, seq_len). Centered moving-average trend, same length as x."""
    if window <= 1:
        return x
    x_ = x.unsqueeze(1)  # (B, 1, L) for conv1d
    pad_left = (window - 1) // 2
    pad_right = window - 1 - pad_left
    x_padded = F.pad(x_, (pad_left, pad_right), mode="reflect")
    kernel = torch.ones(1, 1, window, device=x.device, dtype=x.dtype) / window
    trend = F.conv1d(x_padded, kernel)
    return trend.squeeze(1)


def _trend_term(pred, target, window: int, base: str):
    pred_trend = _extract_trend(pred, window)
    target_trend = _extract_trend(target, window)
    if base == "mae":
        return F.l1_loss(pred_trend, target_trend)
    return F.mse_loss(pred_trend, target_trend)


def _short_term_term(pred, target, base: str):
    pred_diff = pred[:, 1:] - pred[:, :-1]
    target_diff = target[:, 1:] - target[:, :-1]
    if base == "mae":
        return F.l1_loss(pred_diff, target_diff)
    return F.mse_loss(pred_diff, target_diff)


def _freq_term(pred, target):
    pred_mag = torch.abs(torch.fft.rfft(pred, dim=1))
    target_mag = torch.abs(torch.fft.rfft(target, dim=1))
    return F.l1_loss(pred_mag, target_mag)


@register_loss("triplet_decomposition")
def td_loss(
    pred,
    target,
    trend_window: int = 5,
    base_loss: str = "mse",
    w_trend: float = 1.0,
    w_short: float = 1.0,
    w_freq: float = 1.0,
    **kwargs,
):
    if pred.ndim == 2:
        pred = pred.unsqueeze(-1)
    if target.ndim == 2:
        target = target.unsqueeze(-1)

    losses = []
    for channel in range(pred.shape[-1]):
        p = pred[:, :, channel]
        t = target[:, :, channel]
        trend = _trend_term(p, t, trend_window, base_loss)
        short = _short_term_term(p, t, base_loss)
        freq = _freq_term(p, t)
        losses.append(w_trend * trend + w_short * short + w_freq * freq)

    return torch.stack(losses).mean()
