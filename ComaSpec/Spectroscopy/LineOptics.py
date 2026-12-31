"""Line optics — emissivity, absorption, source function, and `T_ex`.

`LineOptics` is constructed from objects only::

    optics = LineOptics(coma=coma, molecule=molecule, line=line)

and reads every physical quantity it needs from them, never from loose arrays:
level densities from `coma.population`, the LOS velocity from
`coma.props[IVEL]`, the kinetic temperature from `coma.props[ITEMP]`, the
molecular mass from `molecule`, and the transition data from `line`.

`coma`, `molecule`, and `line` are siblings, matching the solver signatures in
the design spec (`solve(coma, molecule, line, observer, bins)`). `Coma` stays
free of molecular data so one macroscopic state can be solved for different
molecules without rebuilding it, and `MolecularLine` holds no back-reference to
its molecule. The profile shape defaults to `line.line_profile`, falling back to
a Gaussian; only its *width* parameters come from `coma` and `molecule`.

For a transition ``u -> l`` it evaluates, for **every layer at once** (pure
array expressions over the `(ncell,)` axis — no per-cell loop):

* profile ``phi`` (Hz^-1), Gaussian-broadened by ``props[ITEMP]`` and centered at
  the Doppler-shifted ``nu_c = nu_ul (1 - props[IVEL]/c)``, evaluated by default
  at the rest frequency ``nu_ul``
* emissivity ``j_nu = (h nu_ul / 4pi) n_upper A_ul phi``  [W m^-3 sr^-1 Hz^-1]
* absorption ``alpha_nu = (h nu_ul / 4pi) kappa phi``  [m^-1]
* cumulative optical depth ``tau``, accumulated inward from the outer boundary
  so that ``tau = 0`` at the outermost layer
* source function ``S_nu = j_nu / alpha_nu = n_upper A_ul / kappa``
  [W m^-2 sr^-1 Hz^-1]
* excitation temperature ``T_ex = (h nu_ul / k_B) / ln(n_lower g_upper / (n_upper g_lower))`` [K]

with the profile-free *opacity coefficient*

    ``kappa = n_lower B_lu - n_upper B_ul``  [J^-1 s^-1 m^-1]

Because ``j_nu`` and ``alpha_nu`` carry the same ``phi``, the source function and
``T_ex`` are frequency-independent across the line and are returned profile-free,
one value per layer.

Two policies are load-bearing for the solvers built on top of this module:

* **Inversion is represented, never clipped.** ``kappa < 0`` yields a negative
  ``alpha_nu`` and a negative ``S``, returned as computed. Solvers that cannot
  support maser conditions must reject them explicitly.
* **Near-zero opacity is tracked, not silently divided.** ``S`` diverges as
  ``kappa -> 0`` even though the emission ``j_nu`` stays finite, so a plain
  division produces meaningless magnitudes (and NaN at ``kappa == 0``) that
  propagate untracked. :meth:`LineOptics.source_function` instead compares
  ``|kappa|`` against the cancellation scale ``n_lower B_lu + n_upper B_ul``, substitutes
  ``fill`` where the difference is numerically meaningless, and returns a boolean
  ``degenerate`` mask alongside the values. Callers must branch on that mask: in
  the ``kappa -> 0`` limit the physical content lives in ``j_nu``, since
  ``S (1 - e^-dtau) -> j_nu ds``.

Passing an array ``nu`` to any method adds the frequency as the last axis, so
profile-weighted results become ``(ncell, nbin)`` while the profile-free ones
stay ``(ncell,)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..Kernels import LineOptics as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Constants import h, k_B
from ..Utils.Indices import ITEMP, IVEL
from ..Utils.Validation import ValidationError, require_nonnegative
from .GaussianLineProfile import GaussianLineProfile

#: Relative floor on ``|kappa|`` below which the source function is degenerate.
DEFAULT_OPACITY_RTOL = 1.0e-12

_REQUIRED_LINE_FIELDS = ("nu_ul", "A_ul", "B_ul", "B_lu", "g_lower", "g_upper", "level_lower", "level_upper")


@dataclass(frozen=True)
class SourceFunction:
    """Source-function values plus the near-zero-opacity bookkeeping."""

    value: np.ndarray       #: S_nu [W m^-2 sr^-1 Hz^-1], ``fill`` where degenerate
    degenerate: np.ndarray  #: bool mask where ``|kappa|`` fell below the floor
    kappa: np.ndarray       #: n_lower B_lu - n_upper B_ul [J^-1 s^-1 m^-1], unclipped

    @property
    def any_degenerate(self) -> bool:
        """True when at least one layer hit the near-zero-opacity branch."""

        return bool(np.any(self.degenerate))


@dataclass(frozen=True)
class LineOpticsResult:
    """All line-optics fields of one transition, for every layer."""

    phi: np.ndarray                  #: profile [Hz^-1]
    emissivity: np.ndarray           #: j_nu [W m^-3 sr^-1 Hz^-1]
    absorption: np.ndarray           #: alpha_nu [m^-1]
    tau: np.ndarray                  #: cumulative optical depth, 0 at the outermost layer
    source_function: np.ndarray      #: S_nu [W m^-2 sr^-1 Hz^-1], profile-free
    excitation_temperature: np.ndarray  #: T_ex [K], diagnostic
    degenerate: np.ndarray           #: bool mask, near-zero opacity


class LineOptics:
    """Line optics of one transition through one coma, evaluated layer-wise."""

    def __init__(self, *, coma=None, molecule=None, line=None, line_profile=None):
        if coma is None:
            raise ValidationError("coma is required")
        if molecule is None:
            raise ValidationError("molecule is required")
        if line is None:
            raise ValidationError("line is required")
        if getattr(molecule, "mass", None) is None:
            raise ValidationError("molecule.mass is required for the profile width")

        missing = [field for field in _REQUIRED_LINE_FIELDS if not hasattr(line, field)]
        if missing:
            raise ValidationError(
                "line is missing required field(s): " + ", ".join(missing)
            )
        for name, index in (("level_lower", line.level_lower), ("level_upper", line.level_upper)):
            if index >= coma.nlevel:
                raise ValidationError(
                    f"line.{name}={index} is out of range for coma.nlevel={coma.nlevel}"
                )

        if line_profile is None:
            line_profile = getattr(line, "line_profile", None) or GaussianLineProfile()

        self.coma = coma
        self.molecule = molecule
        self.line = line
        self.line_profile = line_profile

    # --- state read from the coma -------------------------------------------

    @property
    def prefactor(self) -> float:
        """``h nu_ul / 4pi`` [J sr^-1], shared by emissivity and absorption."""

        return h * self.line.nu_ul / (4.0 * np.pi)

    @property
    def n_lower(self):
        """Lower-level density per layer [m^-3], a view into `coma.population`."""

        return require_nonnegative(
            self.coma.population[:, self.line.level_lower], name="n_lower"
        )

    @property
    def n_upper(self):
        """Upper-level density per layer [m^-3], a view into `coma.population`."""

        return require_nonnegative(
            self.coma.population[:, self.line.level_upper], name="n_upper"
        )

    @staticmethod
    def _align(column, phi):
        """Broadcast a per-layer column against a profile that may carry bins."""

        return column[:, np.newaxis] if np.ndim(phi) > 1 else column

    # --- profile ------------------------------------------------------------

    def profile(self, *, nu=None):
        """Line profile per layer [Hz^-1] from `props[IVEL]` and `props[ITEMP]`.

        Each layer is Doppler-shifted to its own center
        ``nu_c = nu_ul (1 - v_los/c)`` with ``v_los = coma.props[IVEL]`` and
        Gaussian-broadened at ``T = coma.props[ITEMP]``. ``nu`` defaults to the
        rest frequency ``line.nu_ul``; pass an array to add a frequency axis last.
        """

        return np.ascontiguousarray(
            self.line_profile.evaluate_from_velocity(
                nu_ul=self.line.nu_ul,
                v_los=self.coma.props[IVEL],
                nu=self.line.nu_ul if nu is None else nu,
                T=self.coma.props[ITEMP],
                mass=self.molecule.mass,
            ),
            dtype=np.float64,
        )

    def _resolve_profile(self, nu, phi):
        if phi is None:
            return self.profile(nu=nu)
        array = np.asarray(phi, dtype=np.float64)
        require_nonnegative(array, name="phi")
        return array

    # --- optics -------------------------------------------------------------

    def emissivity(self, *, nu=None, phi=None):
        """``j_nu = (h nu_ul / 4pi) n_upper A_ul phi`` [W m^-3 sr^-1 Hz^-1]."""

        profile = self._resolve_profile(nu, phi)
        n_upper = self._align(self.n_upper, profile)
        j_nu = self.prefactor * self.line.A_ul * n_upper * profile
        return np.ascontiguousarray(j_nu, dtype=np.float64)

    def opacity_coefficient(self):
        """``kappa = n_lower B_lu - n_upper B_ul`` [J^-1 s^-1 m^-1] per layer, unclipped.

        Negative values encode population inversion and are returned as computed.
        """

        kappa = kernels.opacity_coefficient(
            self.n_lower, self.n_upper, self.line.B_ul, self.line.B_lu, NUMPY)
        return np.ascontiguousarray(kappa, dtype=np.float64)

    def opacity_scale(self):
        """``n_lower B_lu + n_upper B_ul`` per layer: the cancellation scale of ``kappa``.

        ``kappa`` is a difference of two positive terms of this magnitude, so
        ``|kappa| / opacity_scale`` measures how much of the result survived
        cancellation.
        """

        scale = self.n_lower * self.line.B_lu + self.n_upper * self.line.B_ul
        return np.ascontiguousarray(scale, dtype=np.float64)

    def absorption(self, *, nu=None, phi=None):
        """``alpha_nu = (h nu_ul / 4pi) kappa phi`` [m^-1] per layer, unclipped."""

        profile = self._resolve_profile(nu, phi)
        kappa = self._align(self.opacity_coefficient(), profile)
        alpha_nu = self.prefactor * kappa * profile
        return np.ascontiguousarray(alpha_nu, dtype=np.float64)

    def tau(self, *, nu=None, alpha=None):
        """Cumulative optical depth inward, with ``tau = 0`` at the outermost layer.

        Each layer contributes ``alpha * |dx|`` over its own shell width from
        `coma.xbound`, accumulated from the outer boundary inward:

            ``tau_i = sum over layers strictly outside i of alpha_j |dx_j|``

        so the outermost layer is exactly zero and ``tau`` grows toward the
        nucleus — the optical depth a photon emitted at layer ``i`` must cross
        to escape radially. Traversal uses `coma.outer_to_inner_indices()`, so a
        grid stored inner-to-outer or outer-to-inner gives the same physics, and
        the result is returned in the coma's own storage order.

        ``alpha`` defaults to :meth:`absorption` at ``nu``; pass an array to
        reuse one already computed. Any shape whose first axis is the layer axis
        is accepted, so ``(ncell,)`` and ``(ncell, nbin)`` both work.
        """

        opacity = (
            self.absorption(nu=nu)
            if alpha is None
            else np.asarray(alpha, dtype=np.float64)
        )
        ncell = self.coma.ncell
        if opacity.ndim < 1 or opacity.shape[0] != ncell:
            raise ValidationError(
                f"alpha must have ncell={ncell} as its first dimension, "
                f"got shape {opacity.shape}"
            )

        width = np.abs(np.diff(self.coma.xbound))
        outer_to_inner = self.coma.outer_to_inner_indices()
        shape = (ncell,) + (1,) * (opacity.ndim - 1)

        contribution = opacity[outer_to_inner] * width[outer_to_inner].reshape(shape)
        # Exclusive scan: a layer does not absorb its own emission on the way out.
        ordered = np.cumsum(contribution, axis=0) - contribution

        tau = np.empty_like(ordered)
        tau[outer_to_inner] = ordered
        return np.ascontiguousarray(tau, dtype=np.float64)

    def source_function(self, *, fill=0.0, rtol=DEFAULT_OPACITY_RTOL):
        """``S = n_upper A_ul / kappa`` [W m^-2 sr^-1 Hz^-1] per layer, degeneracy tracked.

        The profile factor cancels, so ``S`` is frequency-independent within the
        line and has shape ``(ncell,)``. Layers with
        ``|kappa| <= rtol * (n_lower B_lu + n_upper B_ul)`` — which includes
        ``kappa == 0`` and empty layers — are set to ``fill`` and flagged in
        :attr:`SourceFunction.degenerate`. The returned values are always finite.
        """

        rtol = float(rtol)
        if not np.isfinite(rtol) or rtol < 0.0:
            raise ValidationError("rtol must be finite and non-negative")
        fill = float(fill)
        if not np.isfinite(fill):
            raise ValidationError("fill must be finite")

        kappa = self.opacity_coefficient()
        degenerate = np.abs(kappa) <= rtol * self.opacity_scale()
        value = np.full(kappa.shape, fill, dtype=np.float64)
        np.divide(self.line.A_ul * self.n_upper, kappa, out=value, where=~degenerate)
        return SourceFunction(
            value=np.ascontiguousarray(value),
            degenerate=np.ascontiguousarray(degenerate),
            kappa=kappa,
        )

    def excitation_temperature(self):
        """``T_ex = (h nu_ul / k_B) / ln(n_lower g_upper / (n_upper g_lower))`` [K], diagnostic only.

        ``T_ex`` is a restatement of the level ratio, not a substitute for the
        populations. Limits are returned rather than hidden: ``n_upper == 0`` gives
        ``0``, equal excitation per statistical weight gives ``+inf``, inversion
        gives a negative temperature, and a layer with no molecules in either
        level gives ``nan`` (the ratio is genuinely undefined there).
        """

        lower_weighted = self.n_lower * self.line.g_upper
        upper_weighted = self.n_upper * self.line.g_lower
        undefined = (lower_weighted == 0.0) & (upper_weighted == 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = lower_weighted / upper_weighted
            t_ex = (h * self.line.nu_ul / k_B) / np.log(ratio)
        t_ex = np.where(undefined, np.nan, t_ex)
        return np.ascontiguousarray(t_ex, dtype=np.float64)

    def evaluate(self, *, nu=None, fill=0.0, rtol=DEFAULT_OPACITY_RTOL):
        """Every line-optics field for every layer, sharing one profile evaluation."""

        profile = self.profile(nu=nu)
        source = self.source_function(fill=fill, rtol=rtol)
        absorption = self.absorption(phi=profile)
        return LineOpticsResult(
            phi=profile,
            emissivity=self.emissivity(phi=profile),
            absorption=absorption,
            tau=self.tau(alpha=absorption),
            source_function=source.value,
            excitation_temperature=self.excitation_temperature(),
            degenerate=source.degenerate,
        )

    def __repr__(self) -> str:
        return f"LineOptics({self.line.name}, ncell={self.coma.ncell})"


__all__ = [
    "DEFAULT_OPACITY_RTOL",
    "LineOptics",
    "LineOpticsResult",
    "SourceFunction",
]
