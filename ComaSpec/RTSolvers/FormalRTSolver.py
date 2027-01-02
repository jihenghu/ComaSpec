"""`FormalRTSolver` — the observed spectrum from converged populations (design D19).

Once the populations are known, emission and opacity are fixed everywhere and
the transfer equation along a line of sight, ``dI/ds = -alpha I + j``, is an
ordinary linear integration: its *formal solution*. This is the last step of a
model. It runs once, reads `coma.population` (whichever population solver
produced it) and never changes it.

Every formal solver does the same around that integration, and this template
does it once:

1. the lines of sight and the model frequencies come from the instrument —
   `observer.sky_quadrature(r_min=R_N, r_max=R_out)` and
   `observer.model_frequencies(window)` (design D17). An observer closer than
   `R_out` is inside the coma and sees only the gas in front of it (design D20);
2. the molecule's lines that can emit in the window are selected;
3. the subclass returns ``(I, I_end)`` from :meth:`intensity`, the emergent
   intensity and the continuum that enters each ray at its far end;
4. the continuum is subtracted, ``ΔI = I - I_end`` — the CMB, or the nucleus
   continuum seen through the coma, as in a continuum-subtracted cube or an
   ON-OFF spectrum;
5. ``observer.observe(ΔI, boundary=I_end, ...)`` turns the rays into the instrument's
   `Spectrum`, which carries the `FormalSolution` in its metadata.

A subclass implements only `intensity`: `SphericalFormalSolver` by long
characteristics through the shells; a non-spherical coma, Monte Carlo imaging
or an analytic reference would implement the same method.

`velocity_offset` [m s^-1] shifts the emission of the whole coma along the line
of sight, positive away from the observer (red-shifted) — the Doppler offset
`Δv` fitted per molecule by Salazar Manzano et al. (2026), `deldot` in SUBLIME.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod

import numpy as np

from ..Results.FormalSolution import FormalSolution
from ..Spectroscopy.GaussianLineProfile import GaussianLineProfile
from ..Utils.Constants import c
from ..Utils.Validation import ValidationError
from .RTSolver import T_CMB

#: Line wings kept around each line centre, in Doppler widths.
PROFILE_REACH = 6.0


class FormalRTSolver(ABC):
    """Template: rays and frequencies from the instrument, intensity from the subclass."""

    def __init__(self, *, velocity_offset=0.0, background_temperature=T_CMB, n_ray=64):
        self.velocity_offset = float(velocity_offset)
        T = float(background_temperature)
        if not np.isfinite(self.velocity_offset):
            raise ValidationError("velocity_offset must be finite")
        if not np.isfinite(T) or T < 0.0:
            raise ValidationError("background_temperature must be finite and non-negative")
        self.background_temperature = T
        self.n_ray = int(n_ray)

    @property
    def name(self) -> str:
        return type(self).__name__

    def solve(self, coma, molecule, observer, *, window=None, lines=None):
        """The instrument's `Spectrum` of `molecule` in `coma` for one spectral window."""

        if coma.nlevel != molecule.nlevel:
            raise ValidationError(f"{self.name}: coma.nlevel ({coma.nlevel}) must match "
                                  f"{molecule.name}.nlevel ({molecule.nlevel})")
        R_N, R_out = float(np.min(coma.xbound)), float(np.max(coma.xbound))
        quadrature = observer.sky_quadrature(r_min=R_N, r_max=R_out, n_ray=self.n_ray)
        nu = observer.model_frequencies(window)
        lines = self.select_lines(coma, molecule, nu) if lines is None else list(lines)
        if not lines:
            raise ValidationError(f"{self.name}: no line of {molecule.name} falls in "
                                  f"{nu.min() / 1e9:.6f}-{nu.max() / 1e9:.6f} GHz")

        intensity, boundary = self.intensity(coma, molecule, lines, quadrature.impact_parameter, nu,
                                             distance=observer.distance)
        solution = FormalSolution(
            intensity=intensity, boundary=boundary, impact_parameter=quadrature.impact_parameter,
            frequency=nu, lines=[line.name for line in lines],
            metadata={"solver": repr(self), "velocity_offset": self.velocity_offset},
        )
        spectrum = observer.observe(solution.line_intensity, quadrature=quadrature, nu=nu,
                                    window=window, boundary=solution.boundary)
        spectrum.metadata.update({"formal_solver": repr(self), "formal_solution": solution,
                                  "lines": solution.lines, "velocity_offset": self.velocity_offset})
        return spectrum

    def select_lines(self, coma, molecule, nu):
        """Lines whose emission can reach the frequencies `nu` (outflow + wings + offset)."""

        reach = self.velocity_reach(coma, molecule)
        lo, hi = float(np.min(nu)), float(np.max(nu))
        return [line for line in molecule.transitions
                if line.nu_ul * (1.0 - reach / c) <= hi and line.nu_ul * (1.0 + reach / c) >= lo]

    def velocity_reach(self, coma, molecule, lines=()):
        """Largest ``|y|`` [m s^-1] at which a line still emits: outflow, wings, offset.

        The wings are those of the widest line of the molecule and of `lines`, turbulence included.
        They are cut at `PROFILE_REACH` widths. For an extremely thick line, with an optical depth
        of about 1e6, the gas is still visible there: the cut costs up to about 1.4 % of the peak.
        """

        turbulence = max((getattr(line.line_profile, "sigma_v_turb", 0.0) or 0.0
                          for line in [*molecule.transitions, *lines]), default=0.0)
        sigma = GaussianLineProfile.sigma_v(T=coma.gas_temperature, mass=molecule.mass,
                                            sigma_v_turb=turbulence)
        return float(np.max(np.abs(coma.radial_velocity)) + PROFILE_REACH * np.max(sigma)
                     + abs(self.velocity_offset))

    def _reach(self, coma, molecule, lines):
        """`velocity_reach`, with the lines that are not the molecule's own if the method takes them.

        A method of a user with the signature of v1.1 is called as in v1.1, and so is one whose
        signature cannot be read. A wrapper that takes ``**kwargs`` must pass `lines` on.
        """

        own = {id(line) for line in molecule.transitions}
        others = [line for line in lines if id(line) not in own]
        if others:
            try:
                # its own signature, and the one it shows if it was made with `functools.wraps`
                for follow in (False, True):
                    inspect.signature(self.velocity_reach, follow_wrapped=follow).bind(
                        coma, molecule, lines=others)
            except (TypeError, ValueError):
                others = []
        return self.velocity_reach(coma, molecule, **({"lines": others} if others else {}))

    def sample_velocity(self, line, nu):
        """Velocity-space frequency ``y = c (nu/nu_ul - 1) + Δv`` of `line` at `nu` [m s^-1]."""

        return c * (np.asarray(nu, dtype=np.float64) / line.nu_ul - 1.0) + self.velocity_offset

    @abstractmethod
    def intensity(self, coma, molecule, lines, impact_parameter, nu, *, distance=None):
        """``(I, I_end)``, each `(nray, nnu)` [W m^-2 Hz^-1 sr^-1], for the given lines.

        `distance` [m] from the nucleus centre is where the rays are received
        when it is inside the coma; `None` is an infinitely distant observer.
        """

    def __repr__(self) -> str:
        return (f"{self.name}(velocity_offset={self.velocity_offset:g}, "
                f"background_temperature={self.background_temperature:g}, n_ray={self.n_ray})")


__all__ = ["FormalRTSolver", "PROFILE_REACH"]
