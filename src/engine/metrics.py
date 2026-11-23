from __future__ import annotations

import numpy as np


def mae(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    return float(np.mean(np.abs(pred - true)))


def mse(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    return float(np.mean((pred - true) ** 2))


def rmse(pred, true):
    return float(np.sqrt(mse(pred, true)))


def mape(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    return float(np.mean(np.abs((pred - true) / (true + 1e-8))))


def mspe(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    return float(np.mean(np.square((pred - true) / (true + 1e-8))))


def rse(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    denom = np.sqrt(np.sum((true - true.mean()) ** 2)) + 1e-8
    return float(np.sqrt(np.sum((true - pred) ** 2)) / denom)


def corr(pred, true):
    pred = np.asarray(pred).reshape(-1)
    true = np.asarray(true).reshape(-1)
    pred = pred - pred.mean()
    true = true - true.mean()
    denom = np.sqrt(np.sum(pred ** 2) * np.sum(true ** 2)) + 1e-8
    return float(np.sum(pred * true) / denom)


def r2(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    ss_tot = np.sum((true - true.mean()) ** 2) + 1e-8
    ss_res = np.sum((true - pred) ** 2)
    return float(1.0 - ss_res / ss_tot)


def cov(pred, true):
    pred = np.asarray(pred)
    true = np.asarray(true)
    true_mean = float(np.mean(true))
    if true_mean == 0:
        return 0.0
    return float(rmse(pred, true) / true_mean)


def r2_market(pred, true, mask=None):
    """Mean of per-market (per-column) R2, so cross-market price levels don't inflate it.
    Markets with a constant target (R2 undefined) are skipped."""
    pred = np.asarray(pred)
    true = np.asarray(true)
    if true.ndim < 2:
        return r2(pred, true)
    scores = []
    for c in range(true.shape[-1]):
        p, t = pred[..., c].reshape(-1), true[..., c].reshape(-1)
        if mask is not None:
            keep = np.asarray(mask)[..., c].reshape(-1)
            p, t = p[keep], t[keep]
        if len(t) > 1 and np.ptp(t) > 0:
            scores.append(r2(p, t))
    return float(np.mean(scores)) if scores else float("nan")


def persistence_forecast(true, horizon):
    """Naive forecast for a daily nth-day series: the value `horizon` days earlier
    (the last price known when the forecast was made). First `horizon` rows are NaN."""
    true = np.asarray(true, dtype=float)
    naive = np.full_like(true, np.nan)
    if 0 < horizon < len(true):
        naive[horizon:] = true[:-horizon]
    return naive


def mase(pred, true, seasonality=1, context=None, naive=None):
    """MAE scaled by the MAE of a persistence forecast.

    naive:   persistence forecast aligned with `true` (see persistence_forecast); NaNs skipped.
    context: model input windows (batch, seq_len[, variates]); the last step is the naive forecast.
    With neither, there is no valid baseline and NaN is returned.
    """
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)

    if naive is not None:
        naive = np.asarray(naive, dtype=float)
        valid = ~np.isnan(naive)
        if not valid.any():
            return float("nan")
        mae_val = np.mean(np.abs(pred[valid] - true[valid]))
        naive_mae = np.mean(np.abs(true[valid] - naive[valid]))
    elif context is not None:
        context = np.asarray(context)
        if context.ndim == 3:
            last_observed = context[:, -1:, :]
        elif context.ndim == 2:
            last_observed = context[:, -1:]
        else:
            return float("nan")
        mae_val = np.mean(np.abs(pred - true))
        naive_mae = np.mean(np.abs(true - last_observed))
    else:
        return float("nan")

    if naive_mae == 0:
        naive_mae = 1e-8
    return float(mae_val / naive_mae)


def all_metrics(pred, true, context=None, naive=None):
    return {
        "MAE": mae(pred, true),
        "MSE": mse(pred, true),
        "RMSE": rmse(pred, true),
        "MAPE": mape(pred, true),
        "MSPE": mspe(pred, true),
        "RSE": rse(pred, true),
        "CORR": corr(pred, true),
        "R2": r2(pred, true),
        "R2_market": r2_market(pred, true),
        "COV": cov(pred, true),
        "MASE": mase(pred, true, context=context, naive=naive),
    }
