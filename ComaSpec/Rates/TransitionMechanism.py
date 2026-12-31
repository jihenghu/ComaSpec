"""Base class for excitation mechanisms — one class, one physical process.

A mechanism is constructed with **no arguments** and evaluated through one
uniform keyword-only call::

    rates = SpontaneousEmission().evaluate(
        coma=coma, molecule=molecule, radiation_field=radiation_field
    )

Everything a mechanism needs comes from those objects (and from its own
internal model): never from constructor arguments, loose arrays, or config
flags. `MolecularCollision` reads `coma.collider("H2O")`/`props[ITEMP]`,
`molecule.reduced_mass` and each `line.sigma_ul`; `ElectronCollision`
reads `coma.props[IELE]`/`props[ITEL]`; `SolarPumping` reads
`coma.heliocentric_distance` and each line's `pump_*_1au`; the radiative
mechanisms read `radiation_field.jBar`. `radiation_field` is always passed —
mechanisms that do not use it simply ignore it — so the active physics can be
written as a plain list and every element called the same way.

**Contract.** `evaluate` returns the *pair rates* it contributes,

    ``P (ncell, nlevel, nlevel)``, ``P[c, i, j]`` = rate ``i -> j`` in cell ``c``  [s^-1]

with a zero diagonal. Contributions are additive: `RateMatrixBuilder` sums the
listed mechanisms into the shared per-cell matrix, so omitting a mechanism from
the list removes exactly its own rates and nothing else.

**Optional source and sink terms.** Processes that do not move population
between levels but create or destroy it — photochemistry — are not pair rates.
They are returned by the separate hook :meth:`source_sink`, which by default
contributes nothing. Keeping them off `evaluate` means the pair-rate contract
stays exactly the ``P_ij`` of the rate equation.

**Transition axis.** The order of `molecule.transitions` defines the transition
axis: `radiation_field.jBar[:, t]` is the profile-integrated mean intensity of
`molecule.transitions[t]`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..Kernels import Rates as kernels
from ..Utils.Backend import NUMPY
from ..Utils.LineTable import LineTable, method_replaced, only_single_line_method_replaced
from ..Utils.Validation import ValidationError, require_nonnegative


class TransitionMechanism(ABC):
    """One physical excitation process contributing s^-1 rates."""

    @abstractmethod
    def evaluate(self, *, coma, molecule, radiation_field):
        """Return the pair rates `P (ncell, nlevel, nlevel)`, `P[c, i, j] = i->j` [s^-1]."""

        raise NotImplementedError

    def source_sink(self, *, coma, molecule):
        """Return `(production, destruction)` or `None` for a pure exchange process.

        `production` is `P_i (ncell, nlevel)` [m^-3 s^-1] and `destruction` is
        `D_i (ncell, nlevel)` [s^-1] in ``dn_i/dt = ... + P_i - D_i n_i``. Every
        mechanism that only moves molecules between levels — all six of the
        default model — leaves this at `None`.
        """

        return None

    # --- shared building blocks ---------------------------------------------

    @property
    def name(self) -> str:
        """Class name, used in diagnostics and error messages."""

        return type(self).__name__

    def zero_rates(self, coma, molecule):
        """Allocate a zeroed pair-rate array `(ncell, nlevel, nlevel)`."""

        return np.zeros((coma.ncell, molecule.nlevel, molecule.nlevel), dtype=np.float64)

    def add_pair(self, rates, line, *, rate_lu=0.0, rate_ul=0.0):
        """Accumulate one transition's `l->u` and `u->l` rates into `rates`.

        Both rates are scalars or `(ncell,)` arrays in s^-1. Accumulating rather
        than assigning lets several transitions share a level pair and lets one
        mechanism contribute to every transition of the molecule. For mechanisms that go
        line by line; the built-in ones use `downward` and `upward`, do not call this, and
        raise an error if a subclass replaces it.
        """

        rates[:, line.level_lower, line.level_upper] += rate_lu
        rates[:, line.level_upper, line.level_lower] += rate_ul
        return rates

    def downward(self, rate_ul, lines, molecule):
        """Pair rates `P` of the rates `(ncell, nline)` from the upper to the lower levels.

        `lines` is the `LineTable` of the molecule. The array form of `add_pair`.
        """

        self._check_pairs(lines, molecule)
        return kernels.pair_matrix(rate_ul, lines.level_upper, lines.level_lower,
                                   molecule.nlevel, NUMPY)

    def upward(self, rate_lu, lines, molecule):
        """Pair rates `P` of the rates `(ncell, nline)` from the lower to the upper levels."""

        self._check_pairs(lines, molecule)
        return kernels.pair_matrix(rate_lu, lines.level_lower, lines.level_upper,
                                   molecule.nlevel, NUMPY)

    def _check_pairs(self, lines, molecule):
        if method_replaced(self, "add_pair", TransitionMechanism):
            raise ValidationError(
                f"{self.name}: add_pair is replaced but not used, because the rates of all lines "
                "are added at once; replace evaluate, or downward and upward, instead")
        levels = np.concatenate([lines.level_lower, lines.level_upper])
        if np.any((levels < 0) | (levels >= molecule.nlevel)):
            raise ValidationError(
                f"a line of {molecule.name} has a level outside [0, {molecule.nlevel})")

    def collision_rates(self, density, molecule, *, temperature):
        """Pair rates of a thermal collider: ``C_ul = n k_ul`` and its detailed balance.

        `density` and `temperature` are those of the collider, `(ncell,)`. The class provides
        `deexcitation_coefficients(molecule, lines, temperature=...)`. A subclass that replaces
        only the coefficient of one line, `deexcitation_coefficient`, is asked line by line, and
        so is a replaced `detailed_balance`.
        """

        lines = LineTable.from_lines(molecule.transitions)
        T = np.asarray(temperature, dtype=np.float64)
        if only_single_line_method_replaced(
                self, "deexcitation_coefficient", "deexcitation_coefficients"):
            k_ul = self.coefficients_line_by_line(molecule, temperature=T)
        else:
            k_ul = self.deexcitation_coefficients(molecule, lines, temperature=T)
        C_ul = density[:, None] * k_ul
        if method_replaced(self, "detailed_balance", TransitionMechanism):
            C_lu = np.empty_like(C_ul)
            for t, line in enumerate(molecule.transitions):
                C_lu[:, t] = self.detailed_balance(C_ul[:, t], line=line, temperature=T)
        else:
            C_lu = self.detailed_balance(C_ul, line=lines, temperature=T[:, None])
        return self.upward(C_lu, lines, molecule) + self.downward(C_ul, lines, molecule)

    def coefficients_line_by_line(self, molecule, *, temperature):
        """`k_ul (ncell, nline)` from `deexcitation_coefficient`, one line after the other."""

        k_ul = np.empty((temperature.size, molecule.ntransition))
        for t, line in enumerate(molecule.transitions):
            k_ul[:, t] = self.deexcitation_coefficient(molecule, line, temperature=temperature)
        return k_ul

    def with_tables(self, k_ul, molecule, *, temperature):
        """`k_ul (ncell, nline)`, with the tabulated coefficients where the molecule has them."""

        k_ul = np.array(k_ul)
        for t, line in enumerate(molecule.transitions):
            data = self.collision_dataset(molecule, line, partner=self.partner)
            if data is not None:
                k_ul[:, t] = data.deexcitation_rate(temperature)
        return k_ul

    def mean_intensity(self, radiation_field, *, coma, molecule):
        """Return the validated `jBar (ncell, ntransition)` of a radiation field.

        `jBar_ul = ∫ J_nu phi_ul dnu` is profile-integrated: there is no
        frequency axis, and column `t` belongs to `molecule.transitions[t]`.
        """

        if radiation_field is None:
            raise ValidationError(f"{self.name} requires a radiation_field")
        jBar = getattr(radiation_field, "jBar", None)
        if jBar is None:
            raise ValidationError(
                f"{self.name} requires a radiation field exposing jBar "
                f"(got {type(radiation_field).__name__})"
            )
        jBar = np.asarray(jBar, dtype=np.float64)
        expected = (coma.ncell, molecule.ntransition)
        if jBar.shape != expected:
            raise ValidationError(
                f"{self.name}: jBar must have shape (ncell, ntransition) = "
                f"{expected}, got {jBar.shape}"
            )
        return require_nonnegative(jBar, name=f"{self.name}: jBar")

    def detailed_balance(self, rate_ul, *, line, temperature):
        """Upward rate from the downward one for a thermal collider.

        ``k_lu = k_ul (g_upper/g_lower) exp(-(E_upper - E_lower)/(k_B T))``,
        applied to whichever form of the downward quantity is passed
        (coefficient or rate), so the reverse process is never tabulated
        independently. `line` may also be a `LineTable`, with rates `(ncell, nline)`
        and a temperature `(ncell, 1)`.
        """

        T = np.asarray(temperature, dtype=np.float64)
        k_lu, valid = kernels.detailed_balance(
            rate_ul, line.g_upper / line.g_lower, line.E_upper - line.E_lower, T, NUMPY)
        if not np.all(valid):
            raise ValidationError(
                f"{self.name}: collider temperature must be finite and positive"
            )
        return k_lu

    def collision_dataset(self, molecule, line, *, partner):
        """Return the tabulated `CollisionData` for one transition and partner.

        `None` when the molecule carries no table for that pair, which lets a
        mechanism fall back to its own analytic model. A table stored for the
        reversed level pair raises instead of silently flipping direction: its
        `k_ul` would be the coefficient of the opposite transition.
        """

        for data in getattr(molecule, "collision_datasets", ()):
            if data.partner != partner:
                continue
            if data.level_upper == line.level_upper and data.level_lower == line.level_lower:
                return data
            if data.level_upper == line.level_lower and data.level_lower == line.level_upper:
                raise ValidationError(
                    f"{self.name}: {partner} collision data for {line.name} is stored "
                    f"with the level pair reversed (upper={data.level_upper}, "
                    f"lower={data.level_lower}); its k_ul is the wrong direction"
                )
        return None

    def __repr__(self) -> str:
        return f"{self.name}()"


__all__ = ["TransitionMechanism"]
