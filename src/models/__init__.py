from __future__ import annotations

from ..utils.registry import Registry


MODEL_REGISTRY = Registry("model")
register_model = MODEL_REGISTRY.register

from . import patchtst  # noqa: E402,F401
from . import itransformer  # noqa: E402,F401
from . import nbeats  # noqa: E402,F401
from . import timesnet  # noqa: E402,F401
from . import xlstm_mixer  # noqa: E402,F401
from . import DLinear # noqa: E402,F401
from . import gnn_lstm  # noqa: E402,F401
from . import lstm
