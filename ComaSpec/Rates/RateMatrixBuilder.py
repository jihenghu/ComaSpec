"""Assemble the per-cell statistical-equilibrium system from a mechanism list.

The **list is the model**: an ordered plain Python list of mechanisms, each one
physical process, is all this builder knows about the physics. There is no
`default_mechanisms()` factory and no configuration — commenting a line out of
the list removes exactly that process's rates and leaves every other term
untouched.

For each cell independently, the total rate of an ordered pair `i -> j` is the
sum of the listed contributions,

    ``P_ul = A_ul + B_ul jBar_ul + C_ul + G_ul``,
    ``P_lu = B_lu jBar_ul + C_lu + G_lu``,

and stationary statistical equilibrium ``M n = rhs`` is built from them with

    ``M_ii = -sum_{j != i} P_ij``,   ``M_ij = P_ji``  (i != j)

one row replaced by the normalization ``sum_i n_i = n_tot``, and `rhs` zero
except in that row, where it is `n_tot`. Optional photochemical terms add
``-D_i`` to the diagonal and ``-P_i`` to the right-hand side.

Working arrays are `matrix (ncell, nlevel, nlevel)` and `rhs (ncell, nlevel)`;
the builder assembles all cells at once, and a caller short of memory can build
and solve cell batches by slicing the coma instead.

Cells with no molecules (`coma.props[IDEN] == 0`) carry no statistical
equilibrium at all. Their block is replaced by the identity with a zero
right-hand side, so the system stays non-singular everywhere and those cells
solve to `n_i = 0` — matching the `Coma` policy that zero-density cells are
excluded from population solves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..Kernels import Equilibrium as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Validation import ValidationError
from .TransitionMechanism import TransitionMechanism


@dataclass(frozen=True)
class RateSystem:
    """The per-cell linear system `matrix @ n = rhs` and what went into it."""

    matrix: np.ndarray          #: M (ncell, nlevel, nlevel)
    rhs: np.ndarray             #: (ncell, nlevel), zero off the normalization row
    pair_rates: np.ndarray      #: P (ncell, nlevel, nlevel) [s^-1], P[c, i, j] = i->j
    normalization_level: int    #: index of the row replaced by sum_i n_i = n_tot
    active: np.ndarray          #: bool (ncell,), cells with n_tot > 0


class RateMatrixBuilder:
    """Accumulate an ordered mechanism list into the per-cell rate matrix."""

    def __init__(self, mechanisms):
        self.mechanisms = list(mechanisms)
        for mechanism in self.mechanisms:
            if not isinstance(mechanism, TransitionMechanism):
                raise ValidationError(
                    "each mechanism must be a TransitionMechanism instance, got "
                    f"{mechanism!r} — pass instances (`SolarPumping()`), not classes"
                )

    @property
    def mechanism_names(self):
        """Names of the listed processes, in order — the model, for diagnostics."""

        return tuple(mechanism.name for mechanism in self.mechanisms)

    def pair_rates(self, *, coma, molecule, radiation_field):
        """Return the summed pair rates `P (ncell, nlevel, nlevel)` [s^-1]."""

        shape = (coma.ncell, molecule.nlevel, molecule.nlevel)
        total = np.zeros(shape, dtype=np.float64)
        for mechanism in self.mechanisms:
            rates = np.asarray(
                mechanism.evaluate(
                    coma=coma, molecule=molecule, radiation_field=radiation_field
                ),
                dtype=np.float64,
            )
            if rates.shape != shape:
                raise ValidationError(
                    f"{mechanism.name}.evaluate must return shape {shape}, "
                    f"got {rates.shape}"
                )
            if not np.all(np.isfinite(rates)):
                raise ValidationError(f"{mechanism.name}.evaluate returned non-finite rates")
            if np.any(rates < 0.0):
                raise ValidationError(f"{mechanism.name}.evaluate returned negative rates")
            total += rates
        return total

    def source_sink(self, *, coma, molecule):
        """Return the summed photochemical `(production, destruction)` fields.

        Both are `(ncell, nlevel)`; mechanisms that are pure level exchange
        contribute nothing, so the usual result is a pair of zero fields.
        """

        shape = (coma.ncell, molecule.nlevel)
        production = np.zeros(shape, dtype=np.float64)
        destruction = np.zeros(shape, dtype=np.float64)
        for mechanism in self.mechanisms:
            terms = mechanism.source_sink(coma=coma, molecule=molecule)
            if terms is None:
                continue
            produced, destroyed = terms
            for values, into, label in (
                (produced, production, "production"),
                (destroyed, destruction, "destruction"),
            ):
                array = np.asarray(values, dtype=np.float64)
                if array.shape != shape:
                    raise ValidationError(
                        f"{mechanism.name}.source_sink {label} must have shape "
                        f"{shape}, got {array.shape}"
                    )
                into += array
        return production, destruction

    def build(self, *, coma, molecule, radiation_field, normalization_level=None):
        """Return the `RateSystem` for `M n = rhs`, one block per cell.

        `normalization_level` selects the row replaced by `sum_i n_i = n_tot`
        and defaults to the last level. Any row may be used — the choice is
        numerical, not physical — because the equilibrium rows are linearly
        dependent by construction.
        """

        rates = self.pair_rates(
            coma=coma, molecule=molecule, radiation_field=radiation_field
        )
        row = self._normalization_row(normalization_level, molecule.nlevel)
        production, destruction = self.source_sink(coma=coma, molecule=molecule)
        matrix, rhs = kernels.equilibrium_system(
            rates, production, destruction, coma.total_density, row, NUMPY)

        return RateSystem(
            matrix=np.ascontiguousarray(matrix),
            rhs=np.ascontiguousarray(rhs, dtype=np.float64),
            pair_rates=rates,
            normalization_level=row,
            active=np.ascontiguousarray(coma.population_solve_mask),
        )

    def _normalization_row(self, normalization_level, nlevel):
        if normalization_level is None:
            return nlevel - 1
        row = int(normalization_level)
        if not 0 <= row < nlevel:
            raise ValidationError(
                f"normalization_level must be in [0, {nlevel}), got {row}"
            )
        return row

    def __repr__(self) -> str:
        return f"RateMatrixBuilder({', '.join(self.mechanism_names)})"


__all__ = ["RateMatrixBuilder", "RateSystem"]
