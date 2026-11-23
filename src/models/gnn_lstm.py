from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import DenseSAGEConv
from .base import ForecastModel
from . import register_model

@register_model("gnn_lstm")
class GNNLSTMModel(ForecastModel):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        gnn_hidden: int = 16,
        lstm_hidden: int = 32,
        n_quantiles: int = 0,
        **kwargs
    ):
        super().__init__(seq_len, pred_len, enc_in, n_quantiles)

        # each market is a node in a fully connected graph with one input feature
        self.gnn = DenseSAGEConv(1, gnn_hidden)
        self.lstm = nn.LSTM(input_size=gnn_hidden, hidden_size=lstm_hidden, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, pred_len * self.output_multiplier)

        adj = torch.ones(enc_in, enc_in)
        self.register_buffer("adj", adj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, N = x.shape

        # Reshape for GNN: we treat each of the enc_in features as a node with 1 feature.
        x_flat = x.view(B * S, N, 1)

        adj_batched = self.adj.unsqueeze(0).expand(B * S, N, N)
        out = self.gnn(x_flat, adj_batched)

        x_g = F.relu(out)
        x_g = x_g.view(B, S, N, -1)

        # Process sequence for each node with LSTM
        # Reshape to [B*N, S, gnn_hidden]
        x_g = x_g.transpose(1, 2).contiguous().view(B * N, S, -1)

        lstm_out, (hn, cn) = self.lstm(x_g)
        final_state = lstm_out[:, -1, :]

        preds = self.fc(final_state)
        preds = preds.view(B, N, self.pred_len, self.output_multiplier)

        # Target shape is [Batch, pred_len, enc_in, output_multiplier]
        if self.n_quantiles and self.n_quantiles > 1:
            preds = preds.permute(0, 2, 1, 3).contiguous()
            return preds
        else:
            preds = preds.squeeze(-1).permute(0, 2, 1).contiguous()
            return preds
