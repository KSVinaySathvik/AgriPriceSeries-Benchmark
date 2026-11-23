from __future__ import annotations

import torch
from torch import nn


class ForecastModel(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, enc_in: int, n_quantiles: int = 0):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.enc_in = enc_in
        self.n_quantiles = n_quantiles

    @property
    def output_multiplier(self) -> int:
        return self.n_quantiles if self.n_quantiles and self.n_quantiles > 1 else 1

    def reshape_output(self, output: torch.Tensor) -> torch.Tensor:
        if self.n_quantiles and self.n_quantiles > 1:
            return output.view(output.shape[0], self.pred_len, self.enc_in, self.n_quantiles)
        return output.view(output.shape[0], self.pred_len, self.enc_in)

