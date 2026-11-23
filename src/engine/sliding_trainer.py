import os
import copy
import logging
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from src.data_provider.dataset_sliding import TomatoSlidingDataset
from src.engine.trainer import train_model
from src.engine.evaluator import evaluate_model

def run_sliding_window(
    config,
    device,
    output_dir,
    build_model_fn,
    build_loss_fn,
    logger
):
    """
    Orchestrates sliding window training and final evaluation.
    """
    y_full_path = os.path.join(config.processed_dir, "y_full.pt")
    full_dates_path = os.path.join(config.processed_dir, "full_dates.csv")

    if not os.path.exists(y_full_path) or not os.path.exists(full_dates_path):
        raise FileNotFoundError(f"Missing {y_full_path} or {full_dates_path}. Please re-run preprocessing.")

    data = torch.load(y_full_path, map_location="cpu", weights_only=True).numpy()
    df_dates = pd.read_csv(full_dates_path)
    dates = df_dates["Date"].astype(str).tolist()

    T, n_vars = data.shape

    window_size = config.sliding_window_size
    step_size = config.sliding_step_size
    val_days = config.sliding_val_days
    seq_len = config.seq_len
    pred_len = config.pred_len
    batch_size = config.batch_size
    num_workers = config.num_workers

    jan_1st_idx = None
    test_end_idx = None
    for i, d in enumerate(dates):
        if d >= config.test_start and jan_1st_idx is None:
            jan_1st_idx = i
        if d <= config.test_end:
            test_end_idx = i

    last_date = pd.to_datetime(dates[-1])
    test_start_dt = pd.to_datetime(config.test_start)
    test_end_dt = pd.to_datetime(config.test_end)

    if jan_1st_idx is None and test_start_dt > last_date:
        jan_1st_idx = len(dates) + (test_start_dt - last_date).days - 1

    if test_end_idx is None or test_end_dt > last_date:
        test_end_idx = len(dates) - 1

    if jan_1st_idx is None or test_end_idx is None:
        raise ValueError(f"Could not find test date range [{config.test_start}, {config.test_end}] in data.")

    # Shift test_start_idx back by (pred_len - 1) days
    test_start_idx = max(0, jan_1st_idx - (pred_len - 1))
    trainable_T = min(test_start_idx, len(data))

    min_samples = seq_len + pred_len
    window_idx = 0
    window_start = 0

    model = None
    best_model_state = None
    criterion = None
    loss_kwargs = None

    channel_idx = getattr(config, "channel_idx", None)

    enc_in = getattr(config, "enc_in", None)
    if enc_in is not None and data.shape[1] > enc_in:
        logger.info(f"Slicing data from {data.shape[1]} to last {enc_in} features to match enc_in.")
        data = data[:, -enc_in:]
        n_vars = enc_in

    while True:
        train_end = window_start + window_size
        val_start = train_end
        val_end = val_start + val_days

        if val_end > trainable_T:
            logger.info(f"Window {window_idx}: val_end ({val_end}) exceeds trainable boundary ({trainable_T}). Stopping.")
            break

        if (train_end - window_start) < min_samples or (val_end - val_start) < min_samples:
            window_start += step_size
            window_idx += 1
            continue

        logger.info(f"Window {window_idx}: Train [{window_start}:{train_end}], Val [{val_start}:{val_end}]")

        train_ds = TomatoSlidingDataset(
            data, window_start, train_end,
            seq_len=seq_len, pred_len=pred_len, label_len=seq_len//2,
            market_idx=channel_idx if config.setting == "univariate" else None
        )
        val_ds = TomatoSlidingDataset(
            data, val_start, val_end,
            seq_len=seq_len, pred_len=pred_len, label_len=seq_len//2,
            market_idx=channel_idx if config.setting == "univariate" else None
        )

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=num_workers)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers)

        if model is None:
            enc_in_model = n_vars if config.setting == "multivariate" else 1
            model = build_model_fn(config, enc_in=enc_in_model).to(device)
        else:
            if not config.sliding_warm_start:
                enc_in_model = n_vars if config.setting == "multivariate" else 1
                model = build_model_fn(config, enc_in=enc_in_model).to(device)

        train_tensor_slice = torch.from_numpy(data[window_start:train_end])
        if config.setting == "univariate" and channel_idx is not None:
            train_tensor_slice = train_tensor_slice[:, channel_idx:channel_idx+1]

        criterion, loss_kwargs = build_loss_fn(config, train_tensor_slice)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

        logger.info(f"Training window {window_idx}...")
        history = train_model(
            model,
            train_loader,
            val_loader,
            criterion,
            optimizer,
            device,
            epochs=config.epochs,
            patience=config.patience,
            loss_kwargs=loss_kwargs,
            logger=None,
            lradj=getattr(config, "lradj", "type3"),
            learning_rate=config.learning_rate,
        )
        logger.info(f"Window {window_idx} best val loss: {history.best_val:.4f} at epoch {history.best_epoch}")

        best_model_state = copy.deepcopy(model.state_dict())

        window_start += step_size
        window_idx += 1

        del train_ds, val_ds, train_loader, val_loader
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best_model_state is None:
        raise RuntimeError("No windows were successfully trained.")

    model.load_state_dict(best_model_state)

    test_ds_start = test_start_idx - seq_len
    if test_ds_start < 0:
        test_ds_start = 0

    test_ds = TomatoSlidingDataset(
        data, test_ds_start, test_end_idx + 1,
        seq_len=seq_len, pred_len=pred_len, label_len=seq_len//2,
        market_idx=channel_idx if config.setting == "univariate" else None,
        is_test=True
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers)

    test_results = evaluate_model(
        model,
        test_loader,
        device,
        criterion=criterion,
        loss_kwargs=loss_kwargs,
        quantiles=list(config.quantiles) if config.loss == "quantile" else None,
    )

    return test_results
