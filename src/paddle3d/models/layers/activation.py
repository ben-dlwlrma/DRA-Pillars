"""Activation construction used by the recovered PointPillars graph."""

import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class Mish(nn.Layer):
    """Historical Mish activation used by DRA-Pillars."""

    def forward(self, x):
        return x * paddle.tanh(F.softplus(x))


def build_activation(name="mish"):
    """Build an explicitly named activation without changing model topology."""
    normalized = str(name).lower()
    if normalized == "mish":
        return Mish()
    if normalized == "relu":
        return nn.ReLU()
    raise ValueError("Unsupported activation {!r}; use 'mish' or 'relu'.".format(name))
