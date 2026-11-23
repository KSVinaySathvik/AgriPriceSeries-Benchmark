from __future__ import annotations

import numpy as np
import torch

from .metrics import all_metrics


def select_point_prediction(pred: torch.Tensor, quantiles: list[float] | None = None) -> torch.Tensor:
    if pred.ndim != 4:
        return pred
    if quantiles and 0.5 in quantiles:
        index = quantiles.index(0.5)
    else:
        index = pred.shape[-1] // 2
    return pred[..., index]


def evaluate_model(model, loader, device, criterion=None, loss_kwargs=None, quantiles=None, context_idx=None):
    loss_kwargs = loss_kwargs or {}
    model.eval()
    all_preds = []
    all_targets = []
    all_contexts = []
    losses = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x)
            if criterion is not None:
                losses.append(float(criterion(pred, y, **loss_kwargs).detach().cpu()))
            all_preds.append(select_point_prediction(pred, quantiles=quantiles).detach().cpu())
            all_targets.append(y.detach().cpu())
            all_contexts.append(x.detach().cpu())
    preds = torch.cat(all_preds, dim=0).numpy()
    targets = torch.cat(all_targets, dim=0).numpy()
    contexts = torch.cat(all_contexts, dim=0).numpy()
    if context_idx is not None:
        contexts = contexts[:, :, context_idx]
    metrics = all_metrics(preds, targets, context=contexts)
    avg_loss = float(np.mean(losses)) if losses else None
    return {"preds": preds, "targets": targets, "metrics": metrics, "loss": avg_loss}
