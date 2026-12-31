"""Radial expansion-velocity profile.

Smooth accelerating outflow reaching a terminal speed via a hyperbolic tangent:

    v(r) = v_terminal * tanh(r / scale)

`v > 0` for all `r > 0` (the density profile divides by `v`); `v -> v_terminal`
far from the nucleus.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Profiles as kernels
from ..Utils.Backend import NUMPY


class VelocityProfile:
    def __init__(self, v_terminal=750.0, scale=1.5e5):
        if not np.isfinite(v_terminal) or v_terminal <= 0.0:
            raise ValueError("v_terminal must be finite and positive")
        if not (scale > 0.0) or not np.isfinite(scale):
            raise ValueError("scale must be finite and positive")
        self.v_terminal = float(v_terminal)
        self.scale = float(scale)

    def evaluate(self, xcell):
        r = np.asarray(xcell, dtype=np.float64)
        if not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError("xcell must be finite and positive")
        v = kernels.velocity(r, self.v_terminal, self.scale, NUMPY)
        if not np.all(np.isfinite(v)) or np.any(v < 0.0):
            raise ValueError("velocity profile produced non-physical values")
        return np.ascontiguousarray(v, dtype=np.float64)
