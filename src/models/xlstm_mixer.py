from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from . import register_model
from .base import ForecastModel


class moving_avg(nn.Module):
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x

class series_decomp(nn.Module):
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean

class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=False, subtract_last=False):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def forward(self, x, mode: str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else:
            raise NotImplementedError
        return x

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim - 1))
        if self.subtract_last:
            self.last = x[:, -1, :].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps * self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x


@register_model("xlstm_mixer")
class XLSTMMixer(ForecastModel):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        enc_in: int,
        d_model: int = 256,
        n_layers: int = 1,
        n_quantiles: int = 0,
        use_norm: bool = True,
        **kwargs,
    ):
        super().__init__(seq_len, pred_len, enc_in, n_quantiles=n_quantiles)

        # xlstm is optional, import only when used
        import os
        if "CUDA_HOME" not in os.environ:
            os.environ["CUDA_HOME"] = os.environ.get("CONDA_PREFIX", "/usr/local/cuda")

        try:
            from xlstm.blocks.mlstm.block import mLSTMBlockConfig
            from xlstm.xlstm_block_stack import xLSTMBlockStack, xLSTMBlockStackConfig
        except OSError as e:
            raise RuntimeError(
                "Failed to load xLSTM due to a missing CUDA_HOME environment variable. "
                "Ensure the CUDA toolkit is installed and the path is set."
            ) from e

        self.is_univariate = (enc_in == 1)
        self.target_points = pred_len * self.output_multiplier
        self.embedding_dim = d_model

        mlstm_config = mLSTMBlockConfig()

        if self.is_univariate:
            config_m = xLSTMBlockStackConfig(
                mlstm_block=mlstm_config,
                num_blocks=n_layers,
                embedding_dim=d_model,
                add_post_blocks_norm=True,
                _block_map=1,
                context_length=seq_len,
            )
            self.input_proj = nn.Linear(enc_in, d_model)
            self.xlstm_stack = xLSTMBlockStack(config_m)
            self.head = nn.Linear(seq_len * d_model, self.target_points)

        else:
            config_m = xLSTMBlockStackConfig(
                mlstm_block=mlstm_config,
                num_blocks=n_layers,
                embedding_dim=d_model,
                add_post_blocks_norm=True,
                _block_map=1,
                context_length=enc_in,
            )
            self.decomposition = series_decomp(kernel_size=25)
            self.Linear_Seasonal = nn.Linear(seq_len, self.target_points)
            self.Linear_Trend = nn.Linear(seq_len, self.target_points)

            self.Linear_Seasonal.weight = nn.Parameter(
                (1 / seq_len) * torch.ones([self.target_points, seq_len])
            )
            self.Linear_Trend.weight = nn.Parameter(
                (1 / seq_len) * torch.ones([self.target_points, seq_len])
            )

            self.mm = nn.Linear(self.target_points, d_model)
            self.mm2 = nn.Linear(d_model, self.target_points)
            self.batch_norm = nn.BatchNorm1d(enc_in)
            self.xlstm_stack = xLSTMBlockStack(config_m)

        self.reversible_instance_norm = RevIN(enc_in, affine=False) if use_norm else None

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        x = x_enc

        if self.reversible_instance_norm is not None:
            x = self.reversible_instance_norm(x, "norm")

        if self.is_univariate:
            h = self.input_proj(x)
            h = self.xlstm_stack(h)
            h = h.reshape(h.shape[0], -1)
            out = self.head(h).unsqueeze(-1)

        else:
            seasonal_init, trend_init = self.decomposition(x)

            seasonal_init = seasonal_init.permute(0, 2, 1)
            trend_init = trend_init.permute(0, 2, 1)

            seasonal_output = self.Linear_Seasonal(seasonal_init)
            trend_output = self.Linear_Trend(trend_init)
            h = seasonal_output + trend_output

            h = self.mm(h)
            h = self.batch_norm(h)

            h = self.xlstm_stack(h)

            h = self.mm2(h)
            out = rearrange(h, "b v n -> b n v")

        if self.reversible_instance_norm is not None:
            out = self.reversible_instance_norm(out, "denorm")

        out = out.view(x_enc.shape[0], self.pred_len, self.output_multiplier, self.enc_in)
        out = out.permute(0, 1, 3, 2)

        if self.output_multiplier == 1:
            return out.squeeze(-1)
        return out
