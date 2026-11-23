from __future__ import annotations

import os
import json
from dataclasses import dataclass

from torch.utils.data import DataLoader

from .dataset import WindowDataset


@dataclass
class DataSpec:
    root_path: str
    seq_len: int
    pred_len: int
    setting: str = "multivariate"
    batch_size: int = 32
    num_workers: int = 0
    channel_idx: int | None = None


def _has_validation(root_path: str) -> bool:
    manifest_path = os.path.join(root_path, "manifest.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        return bool(manifest.get("has_validation", False))
    return os.path.exists(os.path.join(root_path, "y_val.pt"))


def provide_data(config, split: str | None = None, channel_idx: int | None = None):
    mode = getattr(config, "setting", "multivariate")
    root_path = getattr(config, "processed_dir", None) or getattr(config, "data_dir")
    seq_len = int(getattr(config, "seq_len"))
    pred_len = int(getattr(config, "pred_len"))
    batch_size = int(getattr(config, "batch_size", 32))
    num_workers = int(getattr(config, "num_workers", 0))
    channel_idx = channel_idx if channel_idx is not None else getattr(config, "channel_idx", None)

    def _build(split_name: str):
        dataset = WindowDataset(root_path, split_name, seq_len, pred_len, mode=mode, channel_idx=channel_idx)
        shuffle = split_name == "train"
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=False)

    train_loader = _build("train")
    val_loader = _build("val") if _has_validation(root_path) else None
    test_loader = _build("test")

    if split is None:
        return train_loader, val_loader, test_loader
    if split == "train":
        return train_loader
    if split == "val":
        return val_loader
    if split == "test":
        return test_loader
    raise ValueError("split must be train, val, test, or None")


