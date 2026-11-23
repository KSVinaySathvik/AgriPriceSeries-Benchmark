from __future__ import annotations

from ..utils.registry import Registry


LOSS_REGISTRY = Registry("loss")
register_loss = LOSS_REGISTRY.register

from . import basic  # noqa: E402,F401
from . import quantile  # noqa: E402,F401
from . import mase  # noqa: E402,F401
from . import dilate  # noqa: E402,F401
from . import triplet_decomposition  # noqa: E402,F401
from . import dilate_loss
from . import tildeq_loss
from . import dilate_tildeq_loss
from . import tdalign_loss
from . import dilate_tildeq_tdalign_loss
from . import fredf_loss
