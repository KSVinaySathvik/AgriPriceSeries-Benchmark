from __future__ import annotations

import numpy as np
import pandas as pd
import torch

try:
    import shap
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "shap is required for explainer.py -- install with `pip install shap`"
    ) from exc


class _SingleOutputWrapper(torch.nn.Module):
    """
    Wraps a seq2seq model so it returns a single scalar per sample:
    the prediction for one target column at one horizon step.
    SHAP's GradientExplainer expects scalar (or fixed small-vector) outputs.
    """

    def __init__(self, base_model: torch.nn.Module, col_idx: int, h_idx: int):
        super().__init__()
        self.base_model = base_model
        self.col_idx = col_idx
        self.h_idx = h_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_model(x)
        return out[:, self.h_idx, self.col_idx]


def explain_model(
    model: torch.nn.Module,
    train_loader,
    test_loader,
    device: torch.device,
    target_col_idx: int,
    horizon_idx: int = -1,
    n_background: int = 100,
    n_explain: int = 200,
    seed: int = 0,
):
    """
    Run SHAP GradientExplainer against a trained multivariate model.

    target_col_idx: index into the model's OUTPUT channels, i.e. an index
        into `target_columns` / `columns` as used in run_multivariate
        (NOT an index into all_columns).
    horizon_idx: which predicted day to explain (-1 = last/'nth day',
        matching the metric convention already used elsewhere).

    Returns:
        shap_values: np.ndarray [n_explain, seq_len, n_input_cols]
        explain_inputs: np.ndarray [n_explain, seq_len, n_input_cols]
            (the raw model inputs SHAP values correspond to, for reference/plots)
    """
    model.eval()
    rng = np.random.default_rng(seed)

    train_x = torch.cat([xb for xb, _ in train_loader], dim=0)
    bg_idx = rng.choice(len(train_x), size=min(n_background, len(train_x)), replace=False)
    background = train_x[bg_idx].to(device)

    test_x = torch.cat([xb for xb, _ in test_loader], dim=0)
    ex_idx = rng.choice(len(test_x), size=min(n_explain, len(test_x)), replace=False)
    explain_inputs = test_x[ex_idx].to(device)

    wrapped = _SingleOutputWrapper(model, target_col_idx, horizon_idx).to(device)
    wrapped.eval()

    explainer = shap.GradientExplainer(wrapped, background)
    shap_values = explainer.shap_values(explain_inputs)

    return np.array(shap_values), explain_inputs.detach().cpu().numpy()


def aggregate_shap_by_feature(shap_values: np.ndarray, all_columns: list[str]) -> pd.Series:
    """
    shap_values: [n_samples, seq_len, n_input_cols], aligned with all_columns
        (i.e. column i of shap_values corresponds to all_columns[i], which
        is the FULL exogenous+target column list -- load_columns(), not
        load_target_columns()).
    all_columns: names like 'Kolar_Arrivals', 'Kolar_Price', ... (market prefix).

    Returns mean(|SHAP|) per underlying feature name (market prefix stripped),
    averaged over time steps, markets, and samples -- analogous to the
    per-factor bar charts in the reference paper.
    """
    if shap_values.shape[-1] != len(all_columns):
        raise ValueError(
            f"shap_values has {shap_values.shape[-1]} columns but "
            f"all_columns has {len(all_columns)} -- these must be the same "
            f"column ordering used to build x_train.pt (load_columns())."
        )

    abs_mean_per_col = np.abs(shap_values).mean(axis=(0, 1))

    feature_names = [c.split("_", 1)[1] if "_" in c else c for c in all_columns]
    df = pd.DataFrame({"feature": feature_names, "importance": abs_mean_per_col})
    return df.groupby("feature")["importance"].mean().sort_values(ascending=False)
