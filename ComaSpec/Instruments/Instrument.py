"""Common instrument interface: the observer as the formal solver sees it.

An `Instrument` is an `Observer` — it is what the formal solver receives as
``observer`` — with a beam, a distance to the coma and its own spectral
sampling. It splits the synthetic observation into the two steps that belong
to the instrument, around the step that belongs to the formal solver:

1. `sky_quadrature(r_min=..., r_max=...)` tells the formal solver which lines
   of sight to trace: impact parameters `b_k` [m] in the coma, with weights
   `w_k` [sr] such that a spherically symmetric sky brightness gives the beam
   flux

       ``S_beam(nu) = ∫ I_nu(b) <B>(b/Delta) 2 pi b db / Delta² ≈ sum_k w_k I_nu(b_k)``

   with `Delta` the observer-coma distance and `<B>` the beam averaged about the
   nucleus (`BeamPattern.radial_response`), from which it may point away by
   `pointing_offset`;
2. the formal solver integrates the intensity along those rays on the model
   frequencies the instrument asks for;
3. `observe(...)` reduces the ray intensities to the instrument's `Spectrum`.

The intensity handed back is the *line* intensity: the continuum and background
(CMB, nucleus) are removed first, as an ON-OFF single-dish spectrum or a
continuum-subtracted interferometric cube do. The continuum is handed over
separately (`boundary`) for an instrument that also reports it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from ..Core.Observer import Observer
from ..Kernels import Instruments as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Validation import ValidationError, as_float64_c
from .BeamPattern import BeamPattern
from .SpectralWindow import SpectralWindow


@dataclass(frozen=True)
class SkyQuadrature:
    """Lines of sight and their beam weights for a spherically symmetric source."""

    impact_parameter: np.ndarray    #: (nray,) [m], ascending, measured in the coma
    weight: np.ndarray              #: (nray,) [sr]; sum = beam solid angle within r_max
    metadata: dict = field(default_factory=dict)

    @property
    def nray(self):
        return int(self.impact_parameter.size)


class Instrument(Observer, ABC):
    """Abstract instrument: an observer at `distance` [m] with a `beam`.

    `distance` is measured from the nucleus centre and may lie inside the coma.
    `pointing_offset` [rad] is the angle between the beam centre and the nucleus
    centre as the observer sees them; by symmetry its direction does not matter.
    `spectral_windows` is one `SpectralWindow` or several with different names.
    """

    def __init__(self, *, distance, beam, pointing_offset=0.0, spectral_windows=None,
                 metadata=None):
        if distance is None:
            raise ValidationError("an instrument needs the observer-coma distance [m]")
        if not isinstance(beam, BeamPattern):
            raise ValidationError("beam must be a BeamPattern")
        super().__init__(distance=distance, beam=beam, metadata=metadata)
        self.pointing_offset = float(pointing_offset)
        if not (np.isfinite(self.pointing_offset) and self.pointing_offset >= 0.0
                and self.pointing_offset + beam.extent < 0.5 * np.pi):
            raise ValidationError("pointing_offset must be non-negative, and the whole beam "
                                  "must look toward the nucleus side (within 90 deg of it)")
        if isinstance(spectral_windows, SpectralWindow):
            spectral_windows = [spectral_windows]
        self.spectral_windows = [] if spectral_windows is None else list(spectral_windows)
        if spectral_windows is not None and not self.spectral_windows:
            raise ValidationError("at least one spectral window is required")
        if not all(isinstance(w, SpectralWindow) for w in self.spectral_windows):
            raise ValidationError("spectral_windows must be SpectralWindow objects")
        names = [w.name for w in self.spectral_windows]
        if len(set(names)) != len(names):
            raise ValidationError(f"spectral window names must be unique, got {names}")

    def projected(self, angle):
        """Projected length at the coma [m] of a sky angle [rad] (small angles)."""
        return np.asarray(angle, dtype=np.float64) * self.distance

    def sky_quadrature(self, *, r_min, r_max=None, n_ray=64, n_inner=4):
        """Impact parameters and weights covering the beam.

        A direction at angle `psi` from the nucleus centre has impact parameter
        ``b = D sin(psi)`` and solid angle ``2 pi sin(psi) dpsi``. The range is
        where the beam responds, `beam.extent` on either side of
        `pointing_offset`, cut at `r_max` (the outer coma radius). It is split
        at `r_min`, normally the nucleus radius, inside which rays end on the
        nucleus:

        * ``b > r_min``: `n_ray` Gauss-Legendre nodes in `ln b`, which follow
          the ~1/b coma column density;
        * ``b < r_min``: nodes in `b`, `n_ray` of them if the nucleus is a
          noticeable part of the beam range, `n_inner` if it is a speck in it.

        A beam that lies on one side of `r_min` has only that piece.
        """

        return self._beam_quadrature(self.beam, r_min=r_min, r_max=r_max, n_ray=n_ray,
                                     n_inner=n_inner)

    def _beam_quadrature(self, beam, *, r_min, r_max, n_ray, n_inner):
        """`sky_quadrature` for one `beam` at the instrument's pointing."""

        r_min = float(r_min)
        D, extent, offset = self.distance, beam.extent, self.pointing_offset
        if not (np.isfinite(r_min) and 0.0 < r_min < D):
            raise ValidationError(f"need 0 < r_min < distance, got r_min={r_min}, distance={D}")
        b_lo = float(D * np.sin(max(0.0, offset - extent)))
        b_beam = float(D * np.sin(offset + extent))
        b_max = b_beam
        if r_max is not None:
            if not r_min < float(r_max):
                raise ValidationError(f"need r_min < r_max, got r_min={r_min}, r_max={r_max}")
            b_max = min(float(r_max), b_beam)
        if not b_lo < b_max:
            raise ValidationError(f"the beam misses the coma: it starts at b = {b_lo:g} m")

        b, w = [], []
        n_in = n_out = 0
        if b_lo < r_min:
            b_hi = min(r_min, b_max)
            n_in = int(n_ray if b_hi - b_lo > 0.01 * (b_max - b_lo) else n_inner)
            x, weight = np.polynomial.legendre.leggauss(n_in)
            half = 0.5 * (b_hi - b_lo)
            b.append(b_lo + half * (x + 1.0))
            w.append(half * weight * b[-1])
        if b_max > r_min:
            n_out = int(n_ray)
            x, weight = np.polynomial.legendre.leggauss(n_out)
            s_lo, s_hi = np.log(max(r_min, b_lo)), np.log(b_max)
            half = 0.5 * (s_hi - s_lo)
            b.append(np.exp(s_lo + half * (x + 1.0)))
            w.append(half * weight * b[-1] ** 2)

        b = np.concatenate(b)
        psi = np.arcsin(b / D)
        # 2 pi sin(psi) dpsi = 2 pi b db / (D² cos(psi))
        weight = (2.0 * np.pi * np.concatenate(w) / (D**2 * np.cos(psi))
                  * beam.radial_response(psi, offset))
        return SkyQuadrature(
            impact_parameter=np.ascontiguousarray(b),
            weight=np.ascontiguousarray(weight),
            metadata={"r_min": r_min, "b_min": b_lo, "b_max": b_max,
                      "truncated_by_r_max": b_max < b_beam, "n_inner": n_in, "n_ray": n_out,
                      "pointing_offset": offset},
        )

    @staticmethod
    def beam_flux(intensity, quadrature, *, continuum=None):
        """``S_beam(nu) = sum_k w_k [I_k(nu) - I_cont]`` [W m^-2 Hz^-1 per beam].

        `intensity` is `(nray, nnu)` [W m^-2 Hz^-1 sr^-1] on the quadrature's
        rays; `continuum` (broadcastable to it) is subtracted when given.
        """

        intensity = as_float64_c(intensity, name="intensity", ndim=2)
        if intensity.shape[0] != quadrature.nray:
            raise ValidationError(f"intensity has {intensity.shape[0]} rays, "
                                  f"quadrature has {quadrature.nray}")
        if continuum is not None:
            intensity = intensity - np.asarray(continuum, dtype=np.float64)
        return kernels.beam_flux(quadrature.weight, intensity, NUMPY)

    # --- windows ---------------------------------------------------------------
    def spectral_window(self, window=None):
        """A window by name (or the window itself); the only one if `None`."""

        if isinstance(window, SpectralWindow):
            return window
        if window is None:
            if len(self.spectral_windows) != 1:
                raise ValidationError("several spectral windows: name the one to use")
            return self.spectral_windows[0]
        for w in self.spectral_windows:
            if w.name == window:
                return w
        raise KeyError(f"no spectral window {window!r}; have {[w.name for w in self.spectral_windows]}")

    def model_frequencies(self, window=None, **kwargs):
        """Model grid [Hz] the formal solver should evaluate for `window`."""
        return self.spectral_window(window).model_frequencies(**kwargs)

    @abstractmethod
    def observe(self, intensity, *, quadrature, nu, **kwargs):
        """Reduce ray intensities `(nray, nnu)` on model frequencies `nu` to a `Spectrum`.

        The formal solver passes the line intensity, and as `boundary` the
        continuum `(nray, nnu)` each ray started from.
        """


__all__ = ["Instrument", "SkyQuadrature"]
