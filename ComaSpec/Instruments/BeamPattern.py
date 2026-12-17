"""Common beam-pattern interface.

A beam pattern is the instrument's angular response on the sky, normalized to
one at its peak, so that the beam-weighted sky brightness

    ``S_beam(nu) = ∫ I_nu(theta) B(theta) dOmega``   [W m^-2 Hz^-1 per beam]

is a flux density per beam: the single-dish antenna response, or the value of
a deconvolved interferometric image (sky convolved with the restoring beam) in
Jy/beam. Sky offsets are angles in radians, `x` towards east and `y` towards
north, with position angles measured from north through east (the FITS `BPA`
convention).
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BeamPattern(ABC):
    """Abstract peak-normalized angular response `B(x, y)`."""

    @abstractmethod
    def response(self, x, y):
        """`B(x, y)` at sky offsets `x` (east), `y` (north) [rad]; peak one."""

    @abstractmethod
    def radial_response(self, theta, offset=0.0):
        """Average of `B` over the circle of angular radius `theta` [rad] about a
        point `offset` [rad] away from the beam centre.

        For a source that is symmetric about that point (a spherical coma about
        its nucleus) the beam-weighted flux reduces to
        ``S = ∫ I(theta) <B>(theta) 2 pi sin(theta) dtheta``. With `offset` zero
        the beam points at the nucleus.
        """

    @property
    @abstractmethod
    def solid_angle(self):
        """`Omega_beam = ∫ B dOmega` [sr]."""

    @property
    @abstractmethod
    def extent(self):
        """Angular radius [rad] beyond which `B` is negligible (< 1e-10)."""


__all__ = ["BeamPattern"]
