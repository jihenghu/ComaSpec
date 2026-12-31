"""Temperature-tabulated collisional rate coefficients."""

from __future__ import annotations

import numpy as np

from ..Kernels import Rates as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Validation import ValidationError, as_float64_c


class CollisionData:
    """Interpolation-ready de-excitation coefficients for one transition."""

    def __init__(
        self,
        *,
        partner,
        level_upper,
        level_lower,
        temperatures,
        k_ul,
        source=None,
        metadata=None,
    ):
        if not partner:
            raise ValidationError("partner must be non-empty")
        self.partner = str(partner)
        self.level_upper = int(level_upper)
        self.level_lower = int(level_lower)
        if self.level_upper < 0 or self.level_lower < 0 or self.level_upper == self.level_lower:
            raise ValidationError("level indices must be distinct and non-negative")
        self.temperatures = as_float64_c(temperatures, name="temperatures", ndim=1)
        self.k_ul = as_float64_c(k_ul, name="k_ul", shape=self.temperatures.shape)
        if self.temperatures.size < 1:
            raise ValidationError("temperatures must not be empty")
        if np.any(self.temperatures <= 0.0):
            raise ValidationError("temperatures must be positive")
        if np.any(np.diff(self.temperatures) <= 0.0):
            raise ValidationError("temperatures must be strictly increasing")
        if np.any(self.k_ul < 0.0):
            raise ValidationError("k_ul must be non-negative")
        self.source = source
        self.metadata = {} if metadata is None else dict(metadata)

    def deexcitation_rate(self, temperature):
        """Interpolate `k_ul(T)` onto scalar or array temperatures."""
        T = np.asarray(temperature, dtype=np.float64)
        if not np.all(np.isfinite(T)) or np.any(T <= 0.0):
            raise ValidationError("temperature must be finite and positive")
        return kernels.tabulated_coefficient(T, self.temperatures, self.k_ul, NUMPY)

    def excitation_rate(self, temperature, line):
        """Detailed-balance excitation coefficient for a matching line."""
        k_ul = self.deexcitation_rate(temperature)
        T = np.asarray(temperature, dtype=np.float64)
        delta_E = line.E_upper - line.E_lower
        k_lu, _ = kernels.detailed_balance(k_ul, line.g_upper / line.g_lower, delta_E, T, NUMPY)
        return k_lu


__all__ = ["CollisionData"]
