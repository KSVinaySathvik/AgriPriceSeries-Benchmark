from __future__ import annotations

import os

import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    def __init__(self, root_path: str, split: str, seq_len: int, pred_len: int, mode: str = "multivariate", channel_idx: int | None = None):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train/val/test")
        if mode not in {"multivariate", "univariate"}:
            raise ValueError("mode must be multivariate/univariate")
        self.root_path = root_path
        self.split = split
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.mode = mode
        self.channel_idx = channel_idx

        x_split_file = {"train": "x_train.pt", "val": "x_val.pt", "test": "x_test.pt"}[split]
        y_split_file = {"train": "y_train.pt", "val": "y_val.pt", "test": "y_test.pt"}[split]

        x_path = os.path.join(root_path, x_split_file)
        y_path = os.path.join(root_path, y_split_file)
        if not os.path.exists(x_path):
            raise FileNotFoundError(x_path)
        if not os.path.exists(y_path):
            raise FileNotFoundError(y_path)

        x_data = torch.load(x_path, map_location="cpu")
        y_data = torch.load(y_path, map_location="cpu")
        if not torch.is_tensor(x_data):
            x_data = torch.as_tensor(x_data)
        if not torch.is_tensor(y_data):
            y_data = torch.as_tensor(y_data)
        x_data = x_data.float()
        y_data = y_data.float()

        if mode == "univariate":
            if channel_idx is None:
                raise ValueError("channel_idx is required in univariate mode")

            target_columns_path = os.path.join(root_path, "target_columns.txt")
            all_columns_path = os.path.join(root_path, "column_names.txt")
            if not os.path.exists(target_columns_path):
                raise FileNotFoundError(target_columns_path)
            if not os.path.exists(all_columns_path):
                raise FileNotFoundError(all_columns_path)

            with open(target_columns_path, "r", encoding="utf-8") as handle:
                target_columns = [line.strip() for line in handle if line.strip()]
            with open(all_columns_path, "r", encoding="utf-8") as handle:
                all_columns = [line.strip() for line in handle if line.strip()]

            if channel_idx >= len(target_columns):
                raise IndexError(f"channel_idx {channel_idx} out of range for {len(target_columns)} target columns")

            target_col_name = target_columns[channel_idx]
            if target_col_name not in all_columns:
                raise ValueError(f"Target column '{target_col_name}' not found in column_names.txt")
            col_idx_in_all = all_columns.index(target_col_name)

            x_data = x_data[:, col_idx_in_all : col_idx_in_all + 1]
            y_data = y_data[:, channel_idx : channel_idx + 1]

        self.x_data = x_data
        self.y_data = y_data

    def __len__(self):
        return max(0, self.x_data.shape[0] - self.seq_len - self.pred_len + 1)

    def __getitem__(self, index):
        start = index
        mid = start + self.seq_len
        end = mid + self.pred_len
        x = self.x_data[start:mid]
        y = self.y_data[mid:end]
        return x, y

