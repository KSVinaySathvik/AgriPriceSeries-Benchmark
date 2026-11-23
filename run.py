from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import re
from dataclasses import dataclass
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import yaml

from src.data_provider.data_factory import provide_data
from src.data_provider.preprocess import preprocess_long_csv
from src.engine.evaluator import evaluate_model
from src.engine.metrics import all_metrics, persistence_forecast, r2_market
from src.engine.trainer import train_model
from src.losses import LOSS_REGISTRY
from src.models import MODEL_REGISTRY
from src.utils.seed import set_seed


# WPI re-inflation helpers
def load_wpi_lookup(wpi_file: str, commodity: str = "Tomato", sheet=0) -> pd.Series:
    """Read the WPI workbook and return a Series indexed by pandas
    Period('YYYY-MM') -> WPI value, for the given commodity's row.

    Expects columns named like INDX042012 (INDX + MM + YYYY) and a
    COMM_NAME column identifying each commodity's row.
    """
    if wpi_file.lower().endswith(".xls"):
        engine = "xlrd"
    elif wpi_file.lower().endswith((".xlsx", ".xlsm")):
        engine = "openpyxl"
    else:
        engine = None

    wpi_df = (
        pd.read_excel(wpi_file, sheet_name=sheet, engine=engine)
        if engine
        else pd.read_excel(wpi_file, sheet_name=sheet)
    )

    mask = wpi_df["COMM_NAME"].astype(str).str.strip().str.lower() == commodity.lower()
    if not mask.any():
        raise ValueError(f"Commodity '{commodity}' not found in WPI file '{wpi_file}'")
    row = wpi_df.loc[mask].iloc[0]

    pattern = re.compile(r"^INDX(\d{2})(\d{4})$")
    lookup = {}
    for col in wpi_df.columns:
        m = pattern.match(str(col).strip())
        if not m:
            continue
        month, year = m.group(1), m.group(2)
        lookup[pd.Period(f"{year}-{month}", freq="M")] = pd.to_numeric(row[col], errors="coerce")

    if not lookup:
        raise ValueError(f"No INDX<MM><YYYY> columns found in WPI file '{wpi_file}'")

    return pd.Series(lookup).sort_index()


def reinflate(preds: np.ndarray, targets: np.ndarray, dates: pd.DatetimeIndex, wpi_series: pd.Series):
    """Multiply deflated preds/targets back by the matching month's WPI
    (assumes WPI base = 100). Dates with no WPI match are left unscaled
    (factor = 1.0) rather than raising or producing NaNs."""
    year_months = dates.to_period("M")
    wpi_vals = year_months.map(wpi_series).to_numpy(dtype=float)
    wpi_vals = np.nan_to_num(wpi_vals, nan=100.0)
    factor = (wpi_vals / 100.0).reshape(-1, *([1] * (preds.ndim - 1)))
    return preds * factor, targets * factor


@dataclass
class RunConfig:
    data_path: str
    processed_dir: str
    output_dir: str = "results"
    setting: str = "multivariate"
    model: str = "patchtst"
    loss: str = "mse"
    seq_len: int = 96
    pred_len: int = 30
    train_start: str = "2008-01-01"
    train_end: str = "2025-12-31"
    test_start: str = "2024-12-18"
    test_end: str = "2026-01-02"
    val_start: str | None = "2026-01-01"
    val_end: str | None = "2026-01-02"
    batch_size: int = 32
    num_workers: int = 0
    epochs: int = 20
    patience: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 2021
    d_model: int = 64
    d_ff: int = 128
    n_heads: int = 4
    e_layers: int = 2
    patch_len: int = 16
    stride: int = 8
    n_layers: int = 2
    n_blocks: int = 4
    top_k: int = 2
    dropout: float = 0.1
    enc_in: int | None = None
    lradj: str = "type3"
    use_norm: bool = True
    normalize: bool = True
    no_norm: bool = False
    huber_delta: float = 1.0
    seasonality: int = 1
    alpha: float = 0.5
    gamma: float = 0.01
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    reprocess: bool = False
    smoke_test: bool = False
    training_method: str = "normal"
    sliding_window_size: int = 365
    sliding_step_size: int = 30
    sliding_val_days: int = 30
    sliding_warm_start: bool = True
    affine: int = 1
    c_out: int = 11
    fc_dropout: float = 0.05
    head_dropout: float = 0.0
    individual: int = 1
    label_len: int = 48
    padding_patch: str = "end"
    revin: int = 1
    subtract_last: int = 0
    features: str = "M"
    pct_start: float = 0.2
    use_amp: bool = False
    preprocess_only: bool = False
    wpi_file: str | None = ""
    wpi_commodity: str = "Tomato"


def load_yaml_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Unified time-series benchmark")
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--data_path")
    parser.add_argument("--processed_dir")
    parser.add_argument("--output_dir")
    parser.add_argument("--setting", "--features", dest="setting", choices=["multivariate", "univariate", "m", "s", "ms", "M", "S", "MS"], default=None)
    parser.add_argument("--model", choices=list(MODEL_REGISTRY.keys()), default=None)
    parser.add_argument("--loss", choices=list(LOSS_REGISTRY.keys()), default=None)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--pred_len", type=int, default=None)
    parser.add_argument("--train_start")
    parser.add_argument("--train_end")
    parser.add_argument("--val_start")
    parser.add_argument("--val_end")
    parser.add_argument("--test_start")
    parser.add_argument("--test_end")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--d_model", type=int, default=None)
    parser.add_argument("--d_ff", type=int, default=None)
    parser.add_argument("--n_heads", type=int, default=None)
    parser.add_argument("--e_layers", type=int, default=None)
    parser.add_argument("--patch_len", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--n_layers", type=int, default=None)
    parser.add_argument("--n_blocks", type=int, default=None)
    parser.add_argument("--top_k", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--seasonality", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--huber_delta", type=float, default=None)
    parser.add_argument("--reprocess", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--training_method", choices=["normal", "sliding"], default=None)
    parser.add_argument("--no_norm", "--no-norm", "--disable_normalization", "--disable-normalization", action="store_true", default=False, help="Disable log1p and z-score normalization during preprocessing")
    parser.add_argument("--preprocess_only", action="store_true",
                         help="Run preprocessing (respecting --reprocess) and exit "
                              "without training. Use to pre-warm a shared "
                              "--processed_dir once before a parallel sweep, so "
                              "concurrent sweep tasks never reprocess the same "
                              "directory at the same time.")
    parser.add_argument("--wpi_file", default=None,
                         help="Path to WPI workbook used to re-inflate deflated "
                              "predictions/targets back to nominal scale after "
                              "prediction. Pass an empty string to disable.")
    parser.add_argument("--wpi_commodity", default=None,
                         help="Commodity row (COMM_NAME) to look up in the WPI workbook.")
    return parser


def merge_config(base: dict, overrides: argparse.Namespace) -> RunConfig:
    data = dict(base)
    for key, value in vars(overrides).items():
        if key == "config" or value is None or value is False:
            continue
        data[key] = value

    if getattr(overrides, "no_norm", False):
        data["normalize"] = False
        data["no_norm"] = True

    # Normalize setting aliases (e.g., 'm', 's', 'ms', 'M', 'S', 'MS')
    setting_map = {
        "m": "multivariate",
        "multivariate": "multivariate",
        "s": "univariate",
        "univariate": "univariate",
        "ms": "ms",
    }
    if "setting" in data and str(data["setting"]).lower() in setting_map:
        data["setting"] = setting_map[str(data["setting"]).lower()]

    required = ["data_path", "processed_dir", "setting", "model", "loss"]
    missing = [name for name in required if name not in data or data[name] in (None, "")]
    if missing:
        raise ValueError(f"Missing required config values: {missing}")
    if data.get("val_start") in ("", None):
        data["val_start"] = None
    if data.get("val_end") in ("", None):
        data["val_end"] = None
    if "quantiles" in data and isinstance(data["quantiles"], list):
        data["quantiles"] = tuple(float(value) for value in data["quantiles"])
    import dataclasses
    valid_keys = {f.name for f in dataclasses.fields(RunConfig)}
    filtered_data = {k: v for k, v in data.items() if k in valid_keys}

    return RunConfig(**filtered_data)


def maybe_make_smoke_data(config: RunConfig) -> RunConfig:
    if not config.smoke_test:
        return config
    os.makedirs(config.processed_dir, exist_ok=True)
    dates = pd.date_range("2020-01-01", periods=180, freq="D")
    markets = ["A", "B", "C"]
    rows = []
    for market_idx, market in enumerate(markets):
        for day_idx, date in enumerate(dates):
            price = 100 + 2 * market_idx + 0.5 * day_idx + np.sin(day_idx / 4.0 + market_idx)
            rows.append({"Date": date.strftime("%Y-%m-%d"), "Market": market, "Price": price})
    raw_path = os.path.join(config.processed_dir, "_smoke_raw.csv")
    pd.DataFrame(rows).to_csv(raw_path, index=False)
    preprocess_long_csv(
        raw_path,
        config.processed_dir,
        train_start="2020-01-01",
        train_end="2020-04-30",
        val_start="2020-05-01",
        val_end="2020-05-20",
        test_start="2020-05-21",
        test_end="2020-06-30",
    )
    config.data_path = raw_path
    config.setting = "multivariate"
    config.train_start = "2020-01-01"
    config.train_end = "2020-04-30"
    config.val_start = "2020-05-01"
    config.val_end = "2020-05-20"
    config.test_start = "2020-05-21"
    config.test_end = "2020-06-30"
    config.seq_len = min(config.seq_len, 12)
    config.pred_len = min(config.pred_len, 3)
    config.epochs = min(config.epochs, 2)
    config.patience = 1
    config.wpi_file = None
    return config


def ensure_processed_data(config: RunConfig):
    required = [
        "y_train.pt", "y_test.pt", "column_names.txt", "target_columns.txt",
        "scalers.pkl", "y_full.pt", "full_dates.csv", "real_mask_full.pt",
    ]
    normalize = getattr(config, "normalize", True) and not getattr(config, "no_norm", False)
    if not config.reprocess and all(os.path.exists(os.path.join(config.processed_dir, name)) for name in required):
        return

    os.makedirs(config.processed_dir, exist_ok=True)
    lock_path = os.path.join(config.processed_dir, ".preprocess.lock")
    try:
        import fcntl
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if not config.reprocess and all(os.path.exists(os.path.join(config.processed_dir, name)) for name in required):
                    return
                preprocess_long_csv(
                    config.data_path,
                    config.processed_dir,
                    config.train_start,
                    config.train_end,
                    config.test_start,
                    config.test_end,
                    config.val_start,
                    config.val_end,
                    normalize=normalize,
                )
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except (ImportError, OSError):
        if not config.reprocess and all(os.path.exists(os.path.join(config.processed_dir, name)) for name in required):
            return
        preprocess_long_csv(
            config.data_path,
            config.processed_dir,
            config.train_start,
            config.train_end,
            config.test_start,
            config.test_end,
            config.val_start,
            config.val_end,
            normalize=normalize,
        )


def load_columns(processed_dir: str) -> list[str]:
    """ALL columns (exogenous + target) -- matches x_train.pt / x_full.pt etc."""
    with open(os.path.join(processed_dir, "column_names.txt"), "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def load_target_columns(processed_dir: str) -> list[str]:
    """Prediction-target columns only (*_Price) -- matches y_train.pt / y_test.pt."""
    with open(os.path.join(processed_dir, "target_columns.txt"), "r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def setup_logger(name: str, log_file: str, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def build_model(config: RunConfig, enc_in: int, n_vars_out: int | None = None):
    model_cls = MODEL_REGISTRY[config.model]
    n_quantiles = len(config.quantiles) if config.loss == "quantile" else 0
    return model_cls(
        seq_len=config.seq_len,
        pred_len=config.pred_len,
        enc_in=enc_in,
        n_vars_out=n_vars_out,
        d_model=config.d_model,
        d_ff=config.d_ff,
        n_heads=config.n_heads,
        e_layers=config.e_layers,
        patch_len=config.patch_len,
        stride=config.stride,
        n_layers=config.n_layers,
        n_blocks=config.n_blocks,
        top_k=config.top_k,
        dropout=config.dropout,
        use_norm=config.use_norm,
        n_quantiles=n_quantiles,
        affine=config.affine,
        fc_dropout=config.fc_dropout,
        head_dropout=config.head_dropout,
        individual=config.individual,
        padding_patch=config.padding_patch,
        revin=config.revin,
        subtract_last=config.subtract_last,
    )


def build_loss(config: RunConfig, train_tensor: torch.Tensor):
    loss_fn = LOSS_REGISTRY[config.loss]
    kwargs={}
    if config.loss == "mase":
        return loss_fn, {"train_series": train_tensor, "seasonality": config.seasonality}
    elif config.loss == "huber":
        return loss_fn, {"delta": config.huber_delta}
    elif config.loss == "dilate":
        return loss_fn, {"alpha": config.alpha, "gamma": config.gamma}
    elif config.loss == "quantile":
        return loss_fn, {"quantiles": config.quantiles}
    elif config.loss == "tildeq":
        return loss_fn, {"alpha": config.alpha, "gamma": config.gamma}
    if config.setting == "ms":
        original_loss_fn = loss_fn
        def ms_loss_fn(pred, target, **kw):
            return original_loss_fn(pred[..., -1:], target[..., -1:], **kw)
        return ms_loss_fn, kwargs
    return loss_fn, kwargs


class TargetSelector(torch.nn.Module):
    """
    Generic 'MS setting' wrapper: works around ANY model (patchtst,
    itransformer, timesnet, xlstm_mixer, ...) without touching that
    model's code.

    Most channel-per-variate architectures (PatchTST channel-independent,
    iTransformer's per-token variates, TimesNet, etc.) naturally forecast
    one output channel per INPUT channel -- i.e. output width == enc_in
    (exogenous + target columns), not just the target columns. That's
    exactly what caused the broadcast error (pred width 24 vs target
    width 12).

    Rather than adding an architecture-specific projection head to every
    model (e.g. PatchTST's Flatten_Head_Exo), this wrapper runs the base
    model completely unmodified, then slices its output down to just the
    target-column positions (dim=2, the channel dimension in this
    codebase's [B, pred_len, C] / [B, pred_len, C, n_quantiles]
    convention).

    If a model's output ALREADY matches the target width (e.g. because it
    has its own internal head, or because enc_in == n_vars_out already,
    as in univariate mode), this is a no-op passthrough -- so it's safe
    to wrap every model unconditionally.
    """

    def __init__(self, base_model: torch.nn.Module, target_idx: list[int]):
        super().__init__()
        self.base_model = base_model
        self.register_buffer(
            "target_idx", torch.as_tensor(target_idx, dtype=torch.long), persistent=False
        )

    def forward(self, *args, **kwargs):
        out = self.base_model(*args, **kwargs)
        if out.shape[2] == len(self.target_idx):
            return out
        return out.index_select(dim=2, index=self.target_idx.to(out.device))


def run_multivariate(config: RunConfig, device: torch.device, output_dir: str):
    logger = setup_logger("multivariate", os.path.join(output_dir, "training_multivariate.log"))
    logger.info(f"Starting multivariate run with model: {config.model}, loss: {config.loss}")

    columns = load_target_columns(config.processed_dir)

    if config.training_method == "sliding":
        from src.engine.sliding_trainer import run_sliding_window
        test_results = run_sliding_window(
            config,
            device,
            output_dir,
            lambda cfg, enc_in: build_model(cfg, enc_in=enc_in),
            build_loss,
            logger
        )
    else:
        train_loader, val_loader, test_loader = provide_data(config)

        real_enc_in = train_loader.dataset.x_data.shape[1]

        all_cols = load_columns(config.processed_dir)
        target_idx_in_all = [all_cols.index(c) for c in columns]

        base_model = build_model(config, enc_in=real_enc_in, n_vars_out=len(columns))
        # models emit enc_in channels; TargetSelector keeps only the price columns
        model = TargetSelector(base_model, target_idx_in_all).to(device)

        criterion, loss_kwargs = build_loss(config, next(iter(train_loader))[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

        train_model(
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            device,
            epochs=config.epochs,
            patience=config.patience,
            loss_kwargs=loss_kwargs,
            logger=logger,
            lradj=config.lradj,
            learning_rate=config.learning_rate,
        )

        test_results = evaluate_model(
            model,
            test_loader,
            device,
            criterion=criterion,
            loss_kwargs=loss_kwargs,
            quantiles=list(config.quantiles) if config.loss == "quantile" else None,
            context_idx=target_idx_in_all,
        )
    if config.setting == "ms":
        test_results["preds"] = test_results["preds"][..., -1:]
        test_results["targets"] = test_results["targets"][..., -1:]
    with open(os.path.join(config.processed_dir, "scalers.pkl"), "rb") as handle:
        scalers = pickle.load(handle)

    if config.setting == "ms":
        manifest_path = os.path.join(config.processed_dir, "manifest.json")
        target_idx = -1
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
                    target_idx = manifest_data.get("target_col_idx", -1)
            except Exception:
                pass
        means = np.array([scalers[columns[target_idx]][0]])
        stds = np.array([scalers[columns[target_idx]][1]])
    else:
        means = np.array([scalers[col][0] for col in columns])
        stds = np.array([scalers[col][1] for col in columns])
    manifest_path = os.path.join(config.processed_dir, "manifest.json")
    is_log = True
    is_log_arr = None
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
                if "log_transformed_cols" in manifest_data:
                    is_log = False
                    log_cols = set(manifest_data["log_transformed_cols"])
                    if config.setting == "ms":
                        target_col_name = columns[manifest_data.get("target_col_idx", -1)]
                        is_log = target_col_name in log_cols
                    else:
                        is_log_arr = np.array([col in log_cols for col in columns])
                else:
                    is_log = bool(manifest_data.get("log_transform", manifest_data.get("normalized", True)))
        except Exception:
            pass
    elif getattr(config, "no_norm", False) or not getattr(config, "normalize", True):
        is_log = False

    preds_denorm = test_results["preds"] * stds + means
    targets_denorm = test_results["targets"] * stds + means
    if is_log_arr is not None:
        preds_denorm[..., is_log_arr] = np.expm1(preds_denorm[..., is_log_arr])
        targets_denorm[..., is_log_arr] = np.expm1(targets_denorm[..., is_log_arr])
    elif is_log:
        preds_denorm = np.expm1(preds_denorm)
        targets_denorm = np.expm1(targets_denorm)

    raw_preds = test_results["preds"]
    raw_targets = test_results["targets"]
    valid_mask = test_results.get("valid_mask", np.ones(len(raw_preds), dtype=bool))

    nth_preds = preds_denorm[valid_mask][:, -1, :]
    nth_targets = targets_denorm[valid_mask][:, -1, :]

    if config.training_method == "sliding" and len(nth_targets) > (config.pred_len - 1):
        valid_len = len(nth_targets) - (config.pred_len - 1)
        nth_preds = nth_preds[:valid_len]
        nth_targets = nth_targets[:valid_len]

    if config.training_method == "sliding":
        first_date = pd.to_datetime(config.test_start)
    else:
        test_dates_path = os.path.join(config.processed_dir, "test_dates.csv")
        test_dates = pd.read_csv(test_dates_path)["Date"]
        first_date = pd.to_datetime(test_dates.iloc[config.seq_len + config.pred_len - 1])
    plot_dates = pd.date_range(start=first_date, periods=len(nth_targets), freq='D')
    # undo WPI deflation

    if config.wpi_file:
        wpi_series = load_wpi_lookup(config.wpi_file, config.wpi_commodity)
        nth_preds, nth_targets = reinflate(nth_preds, nth_targets, plot_dates, wpi_series)

    nth_naive = persistence_forecast(nth_targets, config.pred_len)
    metrics = all_metrics(nth_preds, nth_targets, naive=nth_naive)
    test_results["preds"] = nth_preds
    test_results["targets"] = nth_targets
    test_results["metrics"] = metrics

    logger.info(f"Final Denormalized Test Metrics (nth day): {metrics}")

    mask_path = os.path.join(config.processed_dir, "real_mask_full.pt")
    dates_path = os.path.join(config.processed_dir, "full_dates.csv")
    metrics_real = None
    if os.path.exists(mask_path) and os.path.exists(dates_path):
        real_mask_full = torch.load(mask_path, map_location="cpu", weights_only=True).numpy()
        full_dates_df = pd.read_csv(dates_path)
        full_dates_dt = pd.to_datetime(full_dates_df["Date"])
        matches = full_dates_dt[full_dates_dt == first_date].index
        if len(matches) > 0:
            start_idx = matches[0]
            end_idx = min(start_idx + len(nth_targets), len(real_mask_full))
            real_mask_slice = real_mask_full[start_idx:end_idx]
            all_cols = load_columns(config.processed_dir)
            target_idx_in_all = [all_cols.index(c) for c in columns]
            real_mask_slice = real_mask_slice[:, target_idx_in_all]
            nth_preds_real = nth_preds[:len(real_mask_slice)][real_mask_slice]
            nth_targets_real = nth_targets[:len(real_mask_slice)][real_mask_slice]
            nth_naive_real = nth_naive[:len(real_mask_slice)][real_mask_slice]
            if len(nth_preds_real) > 0:
                metrics_real = all_metrics(nth_preds_real, nth_targets_real, naive=nth_naive_real)
                n_real = len(real_mask_slice)
                metrics_real["R2_market"] = r2_market(nth_preds[:n_real], nth_targets[:n_real], mask=real_mask_slice)
                test_results["metrics_real"] = metrics_real
                logger.info(f"Final Denormalized Test Metrics (NON-IMPUTED only): {metrics_real}")
    # Extract raw normalized nth day
    nth_raw_preds = raw_preds[:, -1, :]
    nth_raw_targets = raw_targets[:, -1, :]
    if config.training_method == "sliding" and len(nth_raw_targets) > (config.pred_len - 1):
        nth_raw_preds = nth_raw_preds[:valid_len]
        nth_raw_targets = nth_raw_targets[:valid_len]

    if config.setting == "ms":
        columns = [columns[target_idx]]
    for i, col in enumerate(columns):
        plt.figure(figsize=(10, 6))
        plt.plot(plot_dates, nth_targets[:, i], label='Actual', alpha=0.7)
        plt.plot(plot_dates, nth_preds[:, i], label='Predicted', alpha=0.7)
        plt.title(f'Nth Day Actual vs Predicted for {col}')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.gcf().autofmt_xdate()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'plot_{col}.png'))
        plt.close()
        # chained forecast over the full test set
        test_dates_csv = os.path.join(config.processed_dir, "test_dates.csv")
        if os.path.exists(test_dates_csv):
            test_dates_full = pd.to_datetime(pd.read_csv(test_dates_csv)["Date"])
            num_windows = len(raw_preds)
            H = config.pred_len

            # Build contiguous chained 96-step forecasts across calendar dates
            chained_dates = []
            chained_preds_list = []
            chained_targets_list = []

            for w in range(0, num_windows, H):
                end_date_idx = min(w + H, len(test_dates_full))
                curr_dates = test_dates_full.iloc[w:end_date_idx]
                curr_preds = raw_preds[w, :len(curr_dates), i]
                curr_targets = raw_targets[w, :len(curr_dates), i]

                chained_dates.extend(curr_dates)
                chained_preds_list.extend(curr_preds)
                chained_targets_list.extend(curr_targets)

            if chained_dates:
                plt.figure(figsize=(14, 6))
                plt.plot(chained_dates, chained_targets_list, label='Ground Truth (Normalized)', color='#1f77b4', linewidth=1.8)
                plt.plot(chained_dates, chained_preds_list, label=f'Model Forecast (Normalized, H={H} Chained)', color='#d62728', linewidth=1.8, linestyle='--')
                plt.title(f'Full Test Set Horizon Forecast on Calendar Dates: {col} (Normalized / TILDE-Q Scale)', fontsize=13)
                plt.xlabel('Calendar Date', fontsize=11)
                plt.ylabel('Normalized Value (Standardized)', fontsize=11)
                plt.legend(loc='best', fontsize=11)
                plt.grid(True, alpha=0.3)
                plt.gcf().autofmt_xdate()
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'plot_{col}_full_test_chained.png'), dpi=150)
                plt.close()

                # multi-horizon trajectories over the full test set
                plt.figure(figsize=(14, 6))
                plt.plot(test_dates_full[:len(raw_targets) + H - 1], test_dates_full[:len(raw_targets) + H - 1].map(lambda _: 0) * 0 + [raw_targets[min(w, len(raw_targets)-1), 0, i] for w in range(min(len(test_dates_full), len(raw_targets) + H - 1))], alpha=0)
                # Plot full ground truth
                full_gt_y = [raw_targets[w, 0, i] for w in range(len(raw_targets))]
                gt_d = test_dates_full.iloc[:len(full_gt_y)]
                plt.plot(gt_d, full_gt_y, label='Ground Truth (Test Set)', color='black', linewidth=1.5, alpha=0.85)

                step_stride = max(H, 120)
                for w in range(0, num_windows, step_stride):
                    w_dates = test_dates_full.iloc[w : min(w + H, len(test_dates_full))]
                    w_preds = raw_preds[w, :len(w_dates), i]
                    plt.plot(w_dates, w_preds, color='red', linestyle='--', linewidth=1.8, label=f'Multi-Step Forecast ({H} days)' if w == 0 else "")
                    plt.axvline(x=w_dates.iloc[0], color='gray', linestyle=':', alpha=0.4)

                plt.title(f'Full Test Set Trajectory Forecast Overlays on Calendar Dates: {col} (Normalized)', fontsize=13)
                plt.xlabel('Calendar Date', fontsize=11)
                plt.ylabel('Normalized Value (Standardized)', fontsize=11)
                plt.legend(loc='best', fontsize=11)
                plt.grid(True, alpha=0.3)
                plt.gcf().autofmt_xdate()
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'plot_{col}_full_test_overlay.png'), dpi=150)
                plt.close()


        rows = [
            {"scope": "multivariate", **metrics, "loss": test_results["loss"]},
        ]
        if "kolar" in col.lower():
            for start_str, end_str, label in [("2024-07-01", "2024-11-30", "jul2024_nov2024"), ("2025-07-01", "2025-11-30", "jul2025_nov2025")]:
                start_dt = pd.to_datetime(start_str)
                end_dt = pd.to_datetime(end_str)
                mask = (plot_dates >= start_dt) & (plot_dates <= end_dt)
                if mask.any():
                    plt.figure(figsize=(10, 6))
                    plt.plot(plot_dates[mask], nth_targets[mask, i], label='Actual', alpha=0.7)
                    plt.plot(plot_dates[mask], nth_preds[mask, i], label='Predicted', alpha=0.7)
                    plt.title(f'{col} ({label.replace("_", " to ")})')
                    plt.xlabel('Date')
                    plt.ylabel('Price')
                    plt.legend()
                    plt.gcf().autofmt_xdate()
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'plot_{col}_{label}.png'))
                    plt.close()

    if metrics_real:
        rows.append({"scope": "multivariate_real", **metrics_real, "loss": test_results["loss"]})
    return rows, test_results


def run_univariate(config: RunConfig, device: torch.device, output_dir: str):
    columns = load_target_columns(config.processed_dir)
    if config.enc_in is not None and len(columns) > config.enc_in:
        columns = columns[-config.enc_in:]

    logger = setup_logger("univariate", os.path.join(output_dir, "training_univariate.log"))
    logger.info(f"Starting univariate run with model: {config.model}, loss: {config.loss}")

    train_tensor = torch.load(os.path.join(config.processed_dir, "y_train.pt"), map_location="cpu", weights_only=True)
    per_channel_rows = []
    all_preds = []
    all_targets = []
    all_preds_real = []
    all_targets_real = []
    all_naive = []
    all_naive_real = []

    with open(os.path.join(config.processed_dir, "scalers.pkl"), "rb") as handle:
        scalers = pickle.load(handle)

    all_cols = load_columns(config.processed_dir)

    wpi_series = None

    if config.wpi_file:
        wpi_series = load_wpi_lookup(config.wpi_file, config.wpi_commodity)

    for channel_idx, column in enumerate(columns):
        logger.info(f"--- Training on Market: {column} ({channel_idx + 1}/{len(columns)}) ---")

        channel_config = SimpleNamespace(**vars(config))
        channel_config.channel_idx = channel_idx
        train_loader, val_loader, test_loader = provide_data(channel_config, channel_idx=channel_idx)

        if config.training_method == "sliding":
            from src.engine.sliding_trainer import run_sliding_window
            test_results = run_sliding_window(
                channel_config,
                device,
                output_dir,
                build_model,
                build_loss,
                logger
            )
        else:
            model = build_model(config, enc_in=1, n_vars_out=1).to(device)
            criterion, loss_kwargs = build_loss(config, train_tensor[:, channel_idx : channel_idx + 1])
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

            train_model(
                model,
                train_loader,
                val_loader,
                criterion,
                optimizer,
                device,
                epochs=config.epochs,
                patience=config.patience,
                loss_kwargs=loss_kwargs,
                logger=logger,
                lradj=config.lradj,
                learning_rate=config.learning_rate,
            )

            test_results = evaluate_model(
                model,
                test_loader,
                device,
                criterion=criterion,
                loss_kwargs=loss_kwargs,
                quantiles=list(config.quantiles) if config.loss == "quantile" else None,
            )

        mean, std = scalers[column]
        manifest_path = os.path.join(config.processed_dir, "manifest.json")
        is_log = True
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest_data = json.load(f)
                    if "log_transformed_cols" in manifest_data:
                        is_log = column in manifest_data["log_transformed_cols"]
                    else:
                        is_log = bool(manifest_data.get("log_transform", manifest_data.get("normalized", True)))
            except Exception:
                pass
        elif getattr(config, "no_norm", False) or not getattr(config, "normalize", True):
            is_log = False

        if is_log:
            preds_denorm = np.expm1(test_results["preds"] * std + mean)
            targets_denorm = np.expm1(test_results["targets"] * std + mean)
        else:
            preds_denorm = test_results["preds"] * std + mean
            targets_denorm = test_results["targets"] * std + mean

        raw_preds_ch = test_results["preds"]
        raw_targets_ch = test_results["targets"]
        valid_mask = test_results.get("valid_mask", np.ones(len(raw_preds_ch), dtype=bool))

        traj_metrics_norm = all_metrics(raw_preds_ch[valid_mask], raw_targets_ch[valid_mask])
        traj_metrics_denorm = all_metrics(preds_denorm[valid_mask], targets_denorm[valid_mask])

        nth_preds = preds_denorm[valid_mask][:, -1, ...]
        nth_targets = targets_denorm[valid_mask][:, -1, ...]

        if config.training_method == "sliding" and len(nth_targets) > (config.pred_len - 1):
            valid_len = len(nth_targets) - (config.pred_len - 1)
            nth_preds = nth_preds[:valid_len]
            nth_targets = nth_targets[:valid_len]

        if config.training_method == "sliding":
            first_date = pd.to_datetime(config.test_start)
        else:
            test_dates_path = os.path.join(config.processed_dir, "test_dates.csv")
            test_dates = pd.read_csv(test_dates_path)["Date"]
            first_date = pd.to_datetime(test_dates.iloc[config.seq_len + config.pred_len - 1])
        plot_dates = pd.date_range(start=first_date, periods=len(nth_targets), freq='D')

        # undo WPI deflation
        if wpi_series is not None:
            reshaped_preds = nth_preds.reshape(-1, 1)
            reshaped_targets = nth_targets.reshape(-1, 1)
            reshaped_preds, reshaped_targets = reinflate(reshaped_preds, reshaped_targets, plot_dates, wpi_series)
            nth_preds = reshaped_preds.reshape(nth_preds.shape)
            nth_targets = reshaped_targets.reshape(nth_targets.shape)

        nth_naive = persistence_forecast(nth_targets, config.pred_len)
        metrics = all_metrics(nth_preds, nth_targets, naive=nth_naive)
        logger.info(f"Test Metrics for {column} (Denormalized, nth day): {metrics}")
        logger.info(f"Test Metrics for {column} (Denormalized, full trajectory 1..H): {traj_metrics_denorm}")
        logger.info(f"Test Metrics for {column} (Normalized, standard TSLib/TILDE-Q 1..H): {traj_metrics_norm}")

        per_channel_rows.append({"channel": column, **metrics, "loss": test_results["loss"]})
        per_channel_rows.append({"channel": f"{column}_trajectory", **traj_metrics_denorm, "loss": test_results["loss"]})
        per_channel_rows.append({"channel": f"{column}_tildeq_norm", **traj_metrics_norm, "loss": test_results["loss"]})

        mask_path = os.path.join(config.processed_dir, "real_mask_full.pt")
        dates_path = os.path.join(config.processed_dir, "full_dates.csv")
        metrics_real = None
        if os.path.exists(mask_path) and os.path.exists(dates_path):
            real_mask_full = torch.load(mask_path, map_location="cpu", weights_only=True).numpy()
            full_dates_df = pd.read_csv(dates_path)
            full_dates_dt = pd.to_datetime(full_dates_df["Date"])
            matches = full_dates_dt[full_dates_dt == first_date].index
            if len(matches) > 0:
                start_idx = matches[0]
                end_idx = min(start_idx + len(nth_targets), len(real_mask_full))

                real_mask_slice = real_mask_full[start_idx:end_idx]
                col_idx_in_all = all_cols.index(column)
                channel_mask = real_mask_slice[:, col_idx_in_all]
                nth_preds_real = nth_preds[:len(channel_mask)][channel_mask]
                nth_targets_real = nth_targets[:len(channel_mask)][channel_mask]
                nth_naive_real = nth_naive[:len(channel_mask)][channel_mask]

                if len(nth_preds_real) > 0:
                    metrics_real = all_metrics(nth_preds_real, nth_targets_real, naive=nth_naive_real)
                    logger.info(f"Test Metrics for {column} (NON-IMPUTED only): {metrics_real}")
                    per_channel_rows.append({"channel": f"{column}_real", **metrics_real, "loss": test_results["loss"]})
                    all_preds_real.append(nth_preds_real)
                    all_targets_real.append(nth_targets_real)
                    all_naive_real.append(nth_naive_real)

        plt.figure(figsize=(10, 6))
        plt.plot(plot_dates, nth_targets.reshape(-1), label='Actual', alpha=0.7)
        plt.plot(plot_dates, nth_preds.reshape(-1), label='Predicted', alpha=0.7)
        plt.title(f'Nth Day Actual vs Predicted for {column}')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.gcf().autofmt_xdate()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'plot_{column}.png'))
        plt.close()

        if "kolar" in column.lower():
            for start_str, end_str, label in [("2024-07-01", "2024-11-30", "jul2024_nov2024"), ("2025-07-01", "2025-11-30", "jul2025_nov2025")]:
                start_dt = pd.to_datetime(start_str)
                end_dt = pd.to_datetime(end_str)
                mask = (plot_dates >= start_dt) & (plot_dates <= end_dt)
                if mask.any():
                    plt.figure(figsize=(10, 6))
                    nth_targets_flat = nth_targets.reshape(-1)
                    nth_preds_flat = nth_preds.reshape(-1)
                    plt.plot(plot_dates[mask], nth_targets_flat[mask], label='Actual', alpha=0.7)
                    plt.plot(plot_dates[mask], nth_preds_flat[mask], label='Predicted', alpha=0.7)
                    plt.title(f'{column} ({label.replace("_", " to ")})')
                    plt.xlabel('Date')
                    plt.ylabel('Price')
                    plt.legend()
                    plt.gcf().autofmt_xdate()
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, f'plot_{column}_{label}.png'))
                    plt.close()

        per_channel_rows.append({"channel": column, **metrics, "loss": test_results["loss"]})
        all_preds.append(nth_preds.reshape(-1))
        all_targets.append(nth_targets.reshape(-1))
        all_naive.append(nth_naive.reshape(-1))

    pooled_preds = np.concatenate(all_preds)
    pooled_targets = np.concatenate(all_targets)
    pooled_metrics = all_metrics(pooled_preds, pooled_targets, naive=np.concatenate(all_naive))

    base_rows = [row for row in per_channel_rows if not row["channel"].endswith("_real")]
    macro_metrics = pd.DataFrame(base_rows)[["MAE", "MSE", "RMSE", "MAPE", "MSPE", "RSE", "CORR", "R2"]].mean().to_dict()

    overall_rows = [
        {"scope": "pooled", **pooled_metrics},
        {"scope": "macro", **macro_metrics},
    ]

    if all_preds_real and len(all_preds_real) > 0:
        pooled_preds_real = np.concatenate(all_preds_real)
        pooled_targets_real = np.concatenate(all_targets_real)
        pooled_metrics_real = all_metrics(pooled_preds_real, pooled_targets_real, naive=np.concatenate(all_naive_real))

        real_rows = [row for row in per_channel_rows if row["channel"].endswith("_real")]
        if len(real_rows) > 0:
            macro_metrics_real = pd.DataFrame(real_rows)[["MAE", "MSE", "RMSE", "MAPE", "MSPE", "RSE", "CORR", "R2"]].mean().to_dict()
            overall_rows.extend([
                {"scope": "pooled_real", **pooled_metrics_real},
                {"scope": "macro_real", **macro_metrics_real},
            ])

    return per_channel_rows + overall_rows, {"preds": pooled_preds, "targets": pooled_targets, "metrics": pooled_metrics}


def save_results(config: RunConfig, rows: list[dict], test_results: dict, output_dir: str):
    results_path = os.path.join(output_dir, "results.csv")
    pd.DataFrame(rows).to_csv(results_path, index=False)
    np.save(os.path.join(output_dir, "preds.npy"), test_results["preds"])
    np.save(os.path.join(output_dir, "targets.npy"), test_results["targets"])
    with open(os.path.join(output_dir, "run_config.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(config), handle, indent=2, default=str)
    return results_path


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    yaml_config = load_yaml_config(args.config) if os.path.exists(args.config) else {}
    config = merge_config(yaml_config, args)
    config = maybe_make_smoke_data(config)
    set_seed(config.seed)
    ensure_processed_data(config)

    if config.preprocess_only:
        print(f"Preprocessing complete for {config.processed_dir} -- exiting (--preprocess_only).")
        return

    # pick up split dates from the manifest when a ratio split was used
    manifest_path = os.path.join(config.processed_dir, "manifest.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
                split_cfg = manifest_data.get("split", {})
                for k in ["train_start", "train_end", "val_start", "val_end", "test_start", "test_end"]:
                    if split_cfg.get(k):
                        setattr(config, k, split_cfg[k])
        except Exception:
            pass

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(config.output_dir, f"{config.model}_{config.loss}_{config.setting}_pl{config.pred_len}_{timestamp}")

    os.makedirs(output_dir, exist_ok=True)

    if config.setting == "multivariate":
        rows, test_results = run_multivariate(config, device, output_dir)
    else:
        rows, test_results = run_univariate(config, device, output_dir)

    results_path = save_results(config, rows, test_results, output_dir)
    print(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()


