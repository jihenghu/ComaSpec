"""Neutral (modeled-species) number-density profile — isotropic Haser outflow.

    n(r) = Q / (4 pi r^2 v(r)) * exp[ -(beta / r_h^2) * r / v(r) ]

The photodissociation attenuation is measured from the nucleus centre (`r`, the
standard Haser form), not from the nucleus surface; `r_nucleus` bounds the grid
but does not offset the exponent. The term is optional
(`photodissociation=False` gives the free-outflow limit `Q / (4 pi r^2 v)`,
which is inverse-square when `v` is constant). `props[IDEN]` is the total number
density of the modeled species.

The travel time is approximated by `r / v(r)`, with the local velocity; Lee et
al. (2011, Eq. 9) use the same form. For constant `v` it is exact, up to the constant
`r_nucleus / v`.
Gas that starts slowly takes longer, so away from the nucleus the density is too high,
by a constant factor beyond the region of acceleration. For a 2 km nucleus at 1 AU:

    velocity profile                          H2O      NH3    H2S
    default, 10 m/s at the surface            0.8 %    14 %   26 %
    240 m/s at the surface, 750 m/s far out   0.01 %   0.2 %  0.4 %

For short-lived gases (NH3, H2CO, H2S) use a velocity profile with a realistic speed at
the surface. An integral along the path is a possible future option (issue #46).
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Profiles as kernels
from ..Utils.Backend import NUMPY


class DensityProfile:
    def __init__(self, beta=1.042e-5, photodissociation=True):
        if not np.isfinite(beta) or beta < 0.0:
            raise ValueError("beta (photodissociation rate at 1 AU) must be finite and non-negative")
        self.beta = float(beta)
        self.photodissociation = bool(photodissociation)

    @classmethod
    def from_photorates(cls, species, activity="quiet", processes="all"):
        """Haser profile with beta from the bundled Huebner & Mukherjee (2015) rates.

        See `ComaSpec.Spectroscopy.Photorates.rate` for the arguments.
        """
        from ..Spectroscopy.Photorates import Photorates

        return cls(beta=Photorates.rate(species, activity, processes))

    def evaluate(
        self,
        xcell,
        velocity,
        *,
        production_rate,
        heliocentric_distance,
        r_nucleus=0.0,
    ):
        r = np.asarray(xcell, dtype=np.float64)
        v = np.broadcast_to(np.asarray(velocity, dtype=np.float64), r.shape)
        r_h = float(heliocentric_distance)
        r_N = float(r_nucleus)
        if not np.isfinite(production_rate) or production_rate <= 0.0:
            raise ValueError("production_rate must be finite and positive")
        if not np.isfinite(r_h) or r_h <= 0.0:
            raise ValueError("heliocentric_distance must be finite and positive")
        if not np.isfinite(r_N) or r_N < 0.0:
            raise ValueError("r_nucleus must be finite and non-negative")
        if not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError("xcell must be finite and positive")
        if np.any(r < r_N):
            raise ValueError("xcell must be outside the nucleus")
        if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
            raise ValueError("velocity must be finite and strictly positive")
        beta = self.beta if self.photodissociation else 0.0
        n = kernels.haser_density(r, v, production_rate, beta, r_h, NUMPY)
        if not np.all(np.isfinite(n)) or np.any(n < 0.0):
            raise ValueError("density profile produced non-physical values")
        return np.ascontiguousarray(n, dtype=np.float64)
