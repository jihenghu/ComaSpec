"""Elliptical Gaussian beam.

With full widths at half maximum `bmaj >= bmin` and the major axis at position
angle `bpa` (north through east),

    ``u = x sin(bpa) + y cos(bpa)``          along the major axis
    ``w = x cos(bpa) - y sin(bpa)``          along the minor axis
    ``B(x, y) = exp[-4 ln2 (u²/bmaj² + w²/bmin²)]``

    ``Omega_beam = pi bmaj bmin / (4 ln2)``

Writing ``a = 4 ln2/bmaj²``, ``b = 4 ln2/bmin²`` (``a <= b``), the azimuthal
average at radius `theta` is analytic,

    ``<B>(theta) = exp[-theta² (a+b)/2] I0[theta² (b-a)/2] = exp(-a theta²) i0e[theta² (b-a)/2]``

with `i0e` the exponentially scaled Bessel function, finite at any radius.

About a point `theta0` away from the beam centre (a beam pointed off the
nucleus) a circular beam, ``a = b``, averages to

    ``<B>(theta) = exp[-a (theta - theta0)²] i0e[2 a sin(theta) sin(theta0)]``

from ``sin²(gamma/2) = sin²((theta - theta0)/2) + sin(theta) sin(theta0) sin²(phi/2)``
for the separation `gamma` on the sphere: the offset may be large, only the beam
has to be narrow. An elliptical beam would also need the direction of the offset
and is not supported off centre.

This is the restoring beam of an ALMA image (FITS `BMAJ`, `BMIN`, `BPA`) and the main
lobe of a single-dish antenna.
"""

from __future__ import annotations

import numpy as np
from scipy.special import i0e

from ..Utils.Units import ARCSEC, DEGREE
from ..Utils.Validation import ValidationError
from .BeamPattern import BeamPattern

FOUR_LN2 = 4.0 * np.log(2.0)


class GaussianBeam(BeamPattern):
    """Elliptical Gaussian beam from its FWHMs [rad] and position angle [rad]."""

    def __init__(self, *, bmaj, bmin=None, bpa=0.0):
        bmin = bmaj if bmin is None else bmin
        bmaj, bmin, bpa = float(bmaj), float(bmin), float(bpa)
        if not (np.isfinite(bmaj) and np.isfinite(bmin) and bmaj > 0.0 and bmin > 0.0):
            raise ValidationError("bmaj and bmin must be finite and positive")
        if bmin > bmaj:
            raise ValidationError(f"bmin ({bmin}) must not exceed bmaj ({bmaj})")
        if not np.isfinite(bpa):
            raise ValidationError("bpa must be finite")
        self.bmaj = bmaj
        self.bmin = bmin
        self.bpa = bpa

    @classmethod
    def from_arcsec(cls, bmaj, bmin=None, bpa_deg=0.0):
        """FWHMs in arcsec and position angle in degrees, as quoted in papers."""

        return cls(bmaj=bmaj * ARCSEC,
                   bmin=None if bmin is None else bmin * ARCSEC,
                   bpa=bpa_deg * DEGREE)

    @property
    def bmean(self):
        """Geometric-mean FWHM `sqrt(bmaj bmin)` [rad]."""
        return float(np.sqrt(self.bmaj * self.bmin))

    @property
    def solid_angle(self):
        return float(np.pi * self.bmaj * self.bmin / FOUR_LN2)

    @property
    def extent(self):
        # exp(-4 ln2 (t/bmaj)²) = 1e-10  ->  t = bmaj sqrt(ln 1e10 / 4 ln2) ≈ 2.58 bmaj
        return float(self.bmaj * np.sqrt(np.log(1.0e10) / FOUR_LN2))

    def response(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        u = x * np.sin(self.bpa) + y * np.cos(self.bpa)
        w = x * np.cos(self.bpa) - y * np.sin(self.bpa)
        return np.exp(-FOUR_LN2 * ((u / self.bmaj) ** 2 + (w / self.bmin) ** 2))

    def radial_response(self, theta, offset=0.0):
        a = FOUR_LN2 / self.bmaj**2
        b = FOUR_LN2 / self.bmin**2
        if offset != 0.0:
            if self.bmaj != self.bmin:
                raise ValidationError("an elliptical beam cannot be averaged off its centre: "
                                      "use a circular beam with a pointing offset")
            theta = np.asarray(theta, dtype=np.float64)
            return (np.exp(-a * (theta - offset) ** 2)
                    * i0e(2.0 * a * np.sin(theta) * np.sin(offset)))
        theta2 = np.asarray(theta, dtype=np.float64) ** 2
        return np.exp(-a * theta2) * i0e(0.5 * (b - a) * theta2)

    def __repr__(self) -> str:
        return (f"GaussianBeam(bmaj={self.bmaj / ARCSEC:.3f}\", "
                f"bmin={self.bmin / ARCSEC:.3f}\", bpa={self.bpa / DEGREE:.1f} deg)")


__all__ = ["GaussianBeam"]
