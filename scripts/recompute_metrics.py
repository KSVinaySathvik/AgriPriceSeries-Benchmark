"""Rebuild results.csv for finished multivariate runs from their saved preds.npy / targets.npy.

Applies the current metric definitions (persistence-based MASE, R2_market) without retraining
and keeps only the `multivariate` and `multivariate_real` rows.

Usage: python3 scripts/recompute_metrics.py results/sweep_pchip
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.engine.metrics import all_metrics, persistence_forecast, r2_market  # noqa: E402


def first_test_date(config):
    if config["training_method"] == "sliding":
        return pd.to_datetime(config["test_start"])
    test_dates = pd.read_csv(os.path.join(config["processed_dir"], "test_dates.csv"))["Date"]
    return pd.to_datetime(test_dates.iloc[config["seq_len"] + config["pred_len"] - 1])


def real_mask(config, n_rows):
    processed_dir = config["processed_dir"]
    mask_path = os.path.join(processed_dir, "real_mask_full.pt")
    dates_path = os.path.join(processed_dir, "full_dates.csv")
    if not (os.path.exists(mask_path) and os.path.exists(dates_path)):
        return None
    real_mask_full = torch.load(mask_path, map_location="cpu", weights_only=True).numpy()
    full_dates = pd.to_datetime(pd.read_csv(dates_path)["Date"])
    matches = full_dates[full_dates == first_test_date(config)].index
    if len(matches) == 0:
        return None
    start = matches[0]
    mask_slice = real_mask_full[start:min(start + n_rows, len(real_mask_full))]
    with open(os.path.join(processed_dir, "column_names.txt"), encoding="utf-8") as f:
        all_cols = [line.strip() for line in f if line.strip()]
    with open(os.path.join(processed_dir, "target_columns.txt"), encoding="utf-8") as f:
        target_cols = [line.strip() for line in f if line.strip()]
    return mask_slice[:, [all_cols.index(c) for c in target_cols]]


def recompute(run_dir):
    with open(os.path.join(run_dir, "run_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    if config.get("setting") != "multivariate":
        return False
    old = pd.read_csv(os.path.join(run_dir, "results.csv"))
    loss_val = old["loss"].iloc[0] if "loss" in old.columns else None

    preds = np.load(os.path.join(run_dir, "preds.npy"))
    targets = np.load(os.path.join(run_dir, "targets.npy"))
    naive = persistence_forecast(targets, config["pred_len"])
    rows = [{"scope": "multivariate", **all_metrics(preds, targets, naive=naive), "loss": loss_val}]

    mask = real_mask(config, len(targets))
    if mask is not None:
        n = len(mask)
        if mask.any():
            metrics_real = all_metrics(preds[:n][mask], targets[:n][mask], naive=naive[:n][mask])
            metrics_real["R2_market"] = r2_market(preds[:n], targets[:n], mask=mask)
            rows.append({"scope": "multivariate_real", **metrics_real, "loss": loss_val})

    pd.DataFrame(rows).to_csv(os.path.join(run_dir, "results.csv"), index=False)
    return True


if __name__ == "__main__":
    results_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "results/sweep_pchip")
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # processed_dir paths are repo-relative
    done = skipped = 0
    for root, _, files in os.walk(results_dir):
        if {"results.csv", "preds.npy", "targets.npy", "run_config.json"} <= set(files):
            if recompute(root):
                done += 1
            else:
                skipped += 1
    print(f"Recomputed {done} runs ({skipped} non-multivariate skipped) under {results_dir}")
