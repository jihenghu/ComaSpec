"""`RTSolver` — the population-coupling radiative-transfer interface.

A population-coupling solver answers one question: given the level populations
currently stored in `coma.population`, what is the profile-integrated mean
intensity

    ``jBar_ul(r) = ∫ J_nu(r) phi_ul(r, nu) dnu``

of every transition in every cell? The answer is a `MeanRadiationField` with
`jBar (ncell, ntransition)`, column `t` belonging to `molecule.transitions[t]`.
There is no frequency grid in the contract; a solver that integrates over
frequency internally does so on the fly and keeps nothing. Solvers read line
data only through `MolecularLine` fields, so they cannot tell a built-in line
from a LAMDA one.

Shared line quantities, in **velocity space** (``y = c (nu - nu_ul)/nu_ul``,
profiles ``phi_v`` in s m^-1, so ``phi_nu dnu = phi_v dy``):

    ``K = (h c / 4pi) (n_lower B_lu - n_upper B_ul)``   opacity:   ``alpha = K phi_v``
    ``E = (h c / 4pi)  n_upper A_ul``                    emission:  ``j     = E phi_v``

so that ``S = E / K``. The solvers work with `K` and `E` rather than `S`: the
emission term of an optically thin layer is ``E Δs <phi_v>``, finite even where
``K -> 0`` and the source function is undefined, so no solver divides by the
opacity.

**Inversion.** A negative `K` (population inversion) would need maser
amplification, which none of the population-coupling solvers represents. Such cells
are given ``K = 0`` — they still emit, but neither absorb nor amplify — and are
flagged in `MeanRadiationField.inverted`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..Spectroscopy.GaussianLineProfile import GaussianLineProfile
from ..Spectroscopy.LineOptics import LineOptics
from ..Utils.Constants import c, h, k_B
from ..Utils.Validation import ValidationError

#: Cosmic microwave background temperature [K], the default incident field.
T_CMB = 2.725


class RTSolver(ABC):
    """Compute `jBar` from `coma.population`; subclasses choose the transfer model."""

    #: Whether `solve` returns `lambda_star`, which accelerated Λ-iteration needs.
    provides_lambda_star = True

    def __init__(self, *, background_temperature=T_CMB):
        T = float(background_temperature)
        if not np.isfinite(T) or T < 0.0:
            raise ValidationError("background_temperature must be finite and non-negative")
        self.background_temperature = T

    @abstractmethod
    def solve(self, coma, molecule):
        """Return the `MeanRadiationField` of `molecule` in `coma`."""

        raise NotImplementedError

    # --- shared building blocks ---------------------------------------------

    @property
    def name(self) -> str:
        return type(self).__name__

    def check_inputs(self, coma, molecule):
        if coma.nlevel != molecule.nlevel:
            raise ValidationError(
                f"{self.name}: coma.nlevel ({coma.nlevel}) must match "
                f"{molecule.name}.nlevel ({molecule.nlevel})"
            )
        if molecule.ntransition < 1:
            raise ValidationError(f"{self.name}: {molecule.name} has no transitions")

    def external_intensity(self, line):
        """``B_nu(T_bg)`` at the line's rest frequency [W m^-2 sr^-1 Hz^-1]."""

        return planck(line.nu_ul, self.background_temperature)

    def line_state(self, coma, molecule, line):
        """Per-cell `K`, `E`, Doppler width and inversion mask for one line."""

        return line_state(coma, molecule, line, background_temperature=self.background_temperature)

    def __repr__(self) -> str:
        return f"{self.name}(background_temperature={self.background_temperature})"


@dataclass(frozen=True)
class LineState:
    """What a transfer model needs to know about one line in every cell."""

    K: np.ndarray          #: opacity per unit profile, (h c/4pi) kappa, clipped at 0  [m^-1 · m s^-1]
    E: np.ndarray          #: emission per unit profile, (h c/4pi) n_upper A_ul          [I_nu · m^-1 · m s^-1]
    sigma_v: np.ndarray    #: Doppler width (standard deviation) [m s^-1]
    inverted: np.ndarray   #: bool, kappa < 0 in the populations as given
    J_ext: float           #: incident intensity B_nu(T_bg) [W m^-2 sr^-1 Hz^-1]


# --- numerics shared by the population-coupling and formal solvers -------------


def line_state(coma, molecule, line, *, background_temperature=T_CMB):
    """Per-cell `K`, `E`, Doppler width and inversion mask for one line."""

    optics = LineOptics(coma=coma, molecule=molecule, line=line)
    kappa = optics.opacity_coefficient()
    inverted = kappa < 0.0
    prefactor = h * c / (4.0 * np.pi)
    turbulence = getattr(line.line_profile, "sigma_v_turb", 0.0) or 0.0
    sigma_v = GaussianLineProfile.sigma_v(
        T=coma.gas_temperature, mass=molecule.mass, sigma_v_turb=turbulence
    )
    return LineState(
        K=np.where(inverted, 0.0, prefactor * kappa),
        E=prefactor * line.A_ul * optics.n_upper,
        sigma_v=np.ascontiguousarray(np.broadcast_to(sigma_v, (coma.ncell,)), dtype=np.float64),
        inverted=inverted,
        J_ext=planck(line.nu_ul, background_temperature),
    )


def planck(nu, temperature):
    """Planck intensity ``B_nu(T)`` [W m^-2 sr^-1 Hz^-1]; zero at ``T = 0``."""

    nu = np.asarray(nu, dtype=np.float64)
    T = np.asarray(temperature, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore"):
        x = np.where(T > 0.0, h * nu / (k_B * np.where(T > 0.0, T, 1.0)), np.inf)
        return (2.0 * h * nu**3 / c**2) / np.expm1(x)


def radiation_temperature(nu, intensity):
    """Invert ``B_nu(T) = I``; zero where ``I <= 0``. For plotting `jBar` as a temperature."""

    nu = np.asarray(nu, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    positive = intensity > 0.0
    safe = np.where(positive, intensity, 1.0)
    T = (h * nu / k_B) / np.log1p(2.0 * h * nu**3 / (c**2 * safe))
    return np.where(positive, T, 0.0)


def escape_beta(tau):
    """``beta(tau) = (1 - e^-tau)/tau`` for ``tau >= 0``, with ``beta(0) = 1``."""

    tau = np.asarray(tau, dtype=np.float64)
    small = tau < 1.0e-4
    safe = np.where(small, 1.0, tau)
    series = 1.0 - tau / 2.0 + tau**2 / 6.0
    return np.where(small, series, -np.expm1(-safe) / safe)


def trapped_per_tau(tau):
    """``(1 - beta(tau))/tau = (tau - 1 + e^-tau)/tau^2``, finite at ``tau = 0`` (= 1/2).

    Multiplying by the emission measure ``tau S`` gives the trapped term
    ``(1 - beta) S`` without ever forming ``S = E/K``.
    """

    tau = np.asarray(tau, dtype=np.float64)
    small = tau < 1.0e-2
    safe = np.where(small, 1.0, tau)
    series = 0.5 - tau / 6.0 + tau**2 / 24.0 - tau**3 / 120.0
    return np.where(small, series, (safe + np.expm1(-safe)) / safe**2)


def source_function(coma, molecule):
    """Line source functions ``S = E/K`` of the current populations, and where they exist.

    Returns `(S, defined)`, both `(ncell, ntransition)`. `S` uses the same `E` and
    `K` as every transfer model (`line_state`), so ``lambda_star * S`` is exactly
    the part of `jBar` that a solver's `lambda_star` describes. `defined` is
    false where the opacity is zero or the level populations are inverted
    (``kappa < 0``, clipped to zero opacity by `line_state`); there `S` is set to
    zero. The division is guarded by first replacing the opacity of those cells
    by one, so no 0/0 or inf is ever formed, even in the branch that is dropped.
    """

    shape = (coma.ncell, molecule.ntransition)
    S = np.zeros(shape)
    defined = np.zeros(shape, dtype=bool)
    for t, line in enumerate(molecule.transitions):
        # S does not depend on the incident field, so the default background
        # temperature of `line_state` is as good as the RT solver's own.
        state = line_state(coma, molecule, line)
        # `line_state` already zeroes K where the populations are inverted;
        # the inversion is excluded explicitly all the same.
        ok = (state.K > 0.0) & ~state.inverted
        safe_K = np.where(ok, state.K, 1.0)
        S[:, t] = np.where(ok, state.E / safe_K, 0.0)
        defined[:, t] = ok
    return S, defined


__all__ = [
    "LineState",
    "RTSolver",
    "T_CMB",
    "escape_beta",
    "line_state",
    "planck",
    "radiation_temperature",
    "source_function",
    "trapped_per_tau",
]
