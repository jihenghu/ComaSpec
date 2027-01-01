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

from ..Kernels import LineOptics as optics_kernels
from ..Kernels import Radiation as kernels
from ..Spectroscopy.GaussianLineProfile import GaussianLineProfile
from ..Spectroscopy.LineOptics import LineOptics
from ..Utils.Backend import NUMPY
from ..Utils.Constants import c, h, k_B
from ..Utils.LineTable import LineTable, only_single_line_method_replaced
from ..Utils.Validation import ValidationError, require_nonnegative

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

    def workspace(self):
        """Something to pass to every `solve` of one non-LTE iteration, as `workspace`, or `None`.

        A solver whose `solve` takes the keyword keeps there what does not depend on the level
        populations. `NonLTESolver` asks for a new one per solve, so nothing stays on the solver.
        A workspace belongs to one solve at a time; do not share it between threads.
        """

        return None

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

    def line_states(self, coma, molecule):
        """`LineStates` of every transition of the molecule; `solve` uses this.

        A subclass that replaces only `line_state` is asked line by line. Replace one of the two,
        not both: if `line_states` is replaced too, in the same class or in a parent or child
        of it, `line_state` may never be asked. A replaced `line_state` must not call
        `line_states`, which would call it again without end.
        """

        if only_single_line_method_replaced(self, "line_state", "line_states"):
            states = [self.line_state(coma, molecule, line) for line in molecule.transitions]
            if any(np.ndim(state.J_ext) for state in states):
                raise ValidationError(
                    f"{self.name}: line_state must return one number as J_ext, the same "
                    "incident intensity for every cell")
            columns = {name: np.stack([getattr(state, name) for state in states], axis=-1)
                       for name in LineStates.__dataclass_fields__}
            return LineStates(**columns)
        return line_states(coma, molecule, molecule.transitions,
                           background_temperature=self.background_temperature)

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


@dataclass(frozen=True)
class LineStates:
    """`LineState` of several lines at once: the line is the last axis."""

    K: np.ndarray          #: `(ncell, nline)`
    E: np.ndarray          #: `(ncell, nline)`
    sigma_v: np.ndarray    #: `(ncell, nline)`; the thermal part is the same for every line
    inverted: np.ndarray   #: bool `(ncell, nline)`
    J_ext: np.ndarray      #: `(nline,)`


# --- numerics shared by the population-coupling and formal solvers -------------


def line_state(coma, molecule, line, *, background_temperature=T_CMB):
    """Per-cell `K`, `E`, Doppler width and inversion mask for one line."""

    states = line_states(coma, molecule, [line], background_temperature=background_temperature)
    return LineState(
        K=states.K.ravel(),
        E=states.E.ravel(),
        sigma_v=states.sigma_v.ravel(),
        inverted=states.inverted.ravel(),
        J_ext=states.J_ext[0],
    )


def line_states(coma, molecule, lines, *, background_temperature=T_CMB):
    """`K`, `E`, Doppler width and inversion mask of `lines` in every cell, as `LineStates`."""

    try:
        table = LineTable.from_lines(lines)
        levels = np.concatenate([table.level_lower, table.level_upper])
        usable = molecule.mass is not None and not np.any(levels >= coma.nlevel)
    except AttributeError:
        _check_lines(coma, molecule, lines)
        raise
    if not usable:
        _check_lines(coma, molecule, lines)
    n_lower = require_nonnegative(coma.population[:, table.level_lower], name="n_lower")
    n_upper = require_nonnegative(coma.population[:, table.level_upper], name="n_upper")
    K, E, inverted = optics_kernels.opacity_and_emission(
        n_lower, n_upper, table.A_ul, table.B_ul, table.B_lu, NUMPY)
    turbulence = np.array([getattr(line.line_profile, "sigma_v_turb", 0.0) or 0.0 for line in lines])
    sigma_v = GaussianLineProfile.sigma_v(
        T=coma.gas_temperature[:, None], mass=molecule.mass, sigma_v_turb=turbulence)
    return LineStates(
        K=K,
        E=E,
        sigma_v=np.ascontiguousarray(np.broadcast_to(sigma_v, K.shape), dtype=np.float64),
        inverted=inverted,
        J_ext=planck(table.nu_ul, background_temperature),
    )


def common_width(states, lines, *, name):
    """Doppler width `(ncell,)` that all `lines` share; `states` are their `LineStates`.

    Turbulence is a motion of the gas and broadens every line of a molecule by the same velocity.
    The solvers therefore trace one profile for all lines, and a `ValidationError` is raised if
    the widths differ. Differences at the level of round-off are accepted.
    """

    sigma = states.sigma_v
    differs = np.abs(sigma - sigma[:, :1]) > 1.0e-9 * sigma[:, :1]
    if np.any(differs):
        t = int(np.flatnonzero(differs.any(axis=0))[0])
        cell = int(np.flatnonzero(differs[:, t])[0])
        first, other = (
            f"{line.name} ({sigma[cell, i]:.6g} m/s, sigma_v_turb = "
            f"{getattr(line.line_profile, 'sigma_v_turb', None)})"
            for i, line in ((0, lines[0]), (t, lines[t])))
        raise ValidationError(
            f"{name}: the Doppler width must be the same for all lines of a molecule, but in "
            f"cell {cell} it differs between {first} and {other}; give every line the same "
            "sigma_v_turb")
    return sigma[:, 0]


def _check_lines(coma, molecule, lines):
    """Raise the `ValidationError` that names what is missing or out of range, if any."""

    for line in lines:
        LineOptics(coma=coma, molecule=molecule, line=line)


def planck(nu, temperature):
    """Planck intensity ``B_nu(T)`` [W m^-2 sr^-1 Hz^-1]; zero at ``T = 0``.

    The NumPy entry point, like `escape_beta` and `trapped_per_tau` below; the formulas are
    in `Kernels/Radiation.py`.
    """

    nu = np.asarray(nu, dtype=np.float64)
    T = np.asarray(temperature, dtype=np.float64)
    with np.errstate(divide="ignore", over="ignore"):   # an infinite `T` gives inf, silently
        return kernels.planck(nu, T, NUMPY)[()]         # a scalar for scalar input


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

    return kernels.escape_beta(np.asarray(tau, dtype=np.float64), NUMPY)


def trapped_per_tau(tau):
    """``(1 - beta(tau))/tau = (tau - 1 + e^-tau)/tau^2``, finite at ``tau = 0`` (= 1/2).

    Multiplying by the emission measure ``tau S`` gives the trapped term
    ``(1 - beta) S`` without ever forming ``S = E/K``.
    """

    return kernels.trapped_per_tau(np.asarray(tau, dtype=np.float64), NUMPY)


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

    # S does not depend on the incident field, so the default background temperature of
    # `line_states` is as good as the RT solver's own. K is already zero where the populations
    # are inverted; the kernel excludes the inversion explicitly all the same.
    states = line_states(coma, molecule, molecule.transitions)
    return kernels.source_function(states.K, states.E, states.inverted, NUMPY)


__all__ = [
    "LineState",
    "LineStates",
    "RTSolver",
    "T_CMB",
    "common_width",
    "escape_beta",
    "line_state",
    "line_states",
    "planck",
    "radiation_temperature",
    "source_function",
    "trapped_per_tau",
]
