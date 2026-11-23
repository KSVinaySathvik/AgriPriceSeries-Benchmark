from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class TomatoSlidingDataset(Dataset):

    def __init__(
        self,
        data: np.ndarray,
        start_idx: int,
        end_idx: int,
        seq_len: int,
        pred_len: int,
        label_len: int | None = None,
        market_idx: int | None = None,
        is_test: bool = False,
    ) -> None:
        super().__init__()

        assert end_idx > start_idx, (
            f"end_idx ({end_idx}) must be > start_idx ({start_idx})"
        )
        assert end_idx <= len(data), (
            f"end_idx ({end_idx}) exceeds data length ({len(data)})"
        )

        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len if label_len is not None else seq_len // 2
        self.is_test = is_test

        # contiguous copy so DataLoader workers don't share the full array
        slice_data = data[start_idx:end_idx].copy()

        if market_idx is not None:
            slice_data = slice_data[:, market_idx : market_idx + 1]

        self.data = slice_data


    def __len__(self) -> int:
        """Number of valid (input, target) pairs in this slice."""
        if self.is_test:
            # in test mode slide to the end of the series and pad the target
            return max(len(self.data) - self.seq_len, 0)
        return max(len(self.data) - self.seq_len - self.pred_len + 1, 0)

    def __getitem__(self, index: int):
        """Return ``(seq_x, seq_y)`` tensors for the given index.

        Shapes
        ------
        seq_x : (seq_len, n_vars)
        seq_y : (label_len + pred_len, n_vars)
        """
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end
        r_end = r_begin + self.pred_len

        seq_x = torch.from_numpy(self.data[s_begin:s_end].copy()).float()

        # Handle padding for seq_y if it extends past the dataset end (only in test mode)
        if r_end > len(self.data):
            padding_len = r_end - len(self.data)
            target_data = self.data[r_begin:].copy()
            pad = np.zeros((padding_len, target_data.shape[1]), dtype=target_data.dtype)
            if len(target_data) > 0:
                target_data = np.concatenate([target_data, pad], axis=0)
            else:
                target_data = pad
        else:
            target_data = self.data[r_begin:r_end]

        seq_y = torch.from_numpy(target_data.copy()).float()

        return seq_x, seq_y
