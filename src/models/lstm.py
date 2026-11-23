from __future__ import annotations

import torch
import torch.nn as nn
from .base import ForecastModel
from . import register_model

@register_model("lstm")
class LSTMModel(ForecastModel):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        d_model: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
        n_quantiles: int = 0,
        **kwargs
    ):
        super().__init__(seq_len, pred_len, enc_in, n_quantiles)

        self.lstm = nn.LSTM(
            input_size=enc_in,
            hidden_size=d_model,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0
        )

        self.fc = nn.Linear(d_model, pred_len * enc_in * self.output_multiplier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        out, (hn, cn) = self.lstm(x)

        last_out = out[:, -1, :]

        pred = self.fc(last_out)

        return self.reshape_output(pred)

