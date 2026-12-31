"""Radial gas kinetic-temperature profile.

Inverse-distance law:

    T(r) = t0 * (a * r0 / r + b)

With `b = 0` this is a pure `1/r` cooling; `b > 0` adds a constant floor `t0 * b`.
Choose `t0, a, b > 0` to keep `T > 0` at all radii.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Profiles as kernels
from ..Utils.Backend import NUMPY


class TemperatureProfile:
    def __init__(self, t0=150.0, r0=2.0e3, a=1.0, b=0.06):
        if not np.isfinite(t0) or t0 <= 0.0:
            raise ValueError("t0 must be finite and positive")
        if not np.isfinite(r0) or r0 <= 0.0:
            raise ValueError("r0 must be finite and positive")
        if not np.isfinite(a) or a < 0.0:
            raise ValueError("a must be finite and non-negative")
        if not np.isfinite(b) or b < 0.0:
            raise ValueError("b must be finite and non-negative")
        if a == 0.0 and b == 0.0:
            raise ValueError("at least one of a or b must be positive")
        self.t0 = float(t0)
        self.r0 = float(r0)
        self.a = float(a)
        self.b = float(b)

    def evaluate(self, xcell):
        r = np.asarray(xcell, dtype=np.float64)
        if not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError("xcell must be finite and positive")
        T = kernels.temperature(r, self.t0, self.r0, self.a, self.b, NUMPY)
        if not np.all(np.isfinite(T)) or np.any(T <= 0.0):
            raise ValueError("temperature profile produced non-positive values")
        return np.ascontiguousarray(T, dtype=np.float64)
