"""Stationary statistical equilibrium, cell by cell, from a mechanism list.

Given the populations' radiation field `jBar (ncell, ntransition)`, the solver
assembles the per-cell system ``M n = rhs`` with `RateMatrixBuilder` over the
same ordered mechanism list the non-LTE controller is given, and solves every
cell in one batched call. There is no frequency grid anywhere on this path:
radiation enters only through the profile-integrated `jBar`.

The solver is a pure function of its inputs. It reads `coma` (densities,
temperatures, heliocentric distance), `molecule`, and `radiation_field`, and
returns a **new** population field `(ncell, nlevel)` — it never writes into
`coma.population` or `coma.frac`. Writing back, relaxing, and testing for
convergence belong to `NonLTESolver`.

Guarantees on the returned field:

* finite and non-negative — round-off negatives of a level that is
  essentially empty are set to zero; a genuinely negative solution raises;
* each active cell sums to its `n_tot` (`coma.props[IDEN]`), and cells with no
  molecules solve to zero, following the `Coma` zero-density policy;
* a cell whose rate matrix is singular (a level no listed process can reach)
  raises with the offending cells and the model named, instead of returning
  garbage.

`solve_two_level` is the closed-form reference for a two-level molecule,

    ``n_upper = n_tot P_lu / (P_lu + P_ul)``,  ``n_lower = n_tot P_ul / (P_lu + P_ul)``,

built from the same summed pair rates, so it checks the linear algebra rather
than the physics.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Equilibrium as kernels
from ..Rates.RateMatrixBuilder import RateMatrixBuilder
from ..Utils.Backend import NUMPY
from ..Utils.Validation import ValidationError


class StatisticalEquilibriumSolver:
    """Solve ``M n = rhs`` for every cell of a coma.

    `mechanisms` is the ordered list of `TransitionMechanism` instances that
    defines the model; `normalization_level` selects which equilibrium row is
    replaced by ``sum_i n_i = n_tot`` (default: the last level). `negative_tolerance`
    is the relative size, against `n_tot`, below which a negative level density
    is treated as round-off and set to zero.
    """

    def __init__(self, mechanisms, *, normalization_level=None, negative_tolerance=1.0e-10):
        self.builder = RateMatrixBuilder(mechanisms)
        self.normalization_level = normalization_level
        self.negative_tolerance = float(negative_tolerance)
        if not np.isfinite(self.negative_tolerance) or self.negative_tolerance < 0.0:
            raise ValidationError("negative_tolerance must be finite and non-negative")

    @property
    def mechanisms(self):
        return self.builder.mechanisms

    def build(self, coma, molecule, radiation_field):
        """Return the `RateSystem` this solver would solve, for inspection."""

        self._check_shapes(coma, molecule)
        return self.builder.build(
            coma=coma,
            molecule=molecule,
            radiation_field=radiation_field,
            normalization_level=self.normalization_level,
        )

    def solve(self, coma, molecule, radiation_field):
        """Return the equilibrium level densities `(ncell, nlevel)` [m^-3]."""

        system = self.build(coma, molecule, radiation_field)
        try:
            populations = kernels.solve_populations(system.matrix, system.rhs, NUMPY)
        except np.linalg.LinAlgError:
            raise self._singular_error(system) from None
        if not np.all(np.isfinite(populations)):
            raise self._singular_error(system)
        return self._finalize(populations, coma)

    def solve_two_level(self, coma, molecule, radiation_field):
        """Closed-form populations for a two-level molecule (reference path)."""

        self._check_shapes(coma, molecule)
        if molecule.nlevel != 2:
            raise ValidationError(
                f"solve_two_level needs a two-level molecule, {molecule.name} has "
                f"{molecule.nlevel} levels"
            )
        production, destruction = self.builder.source_sink(coma=coma, molecule=molecule)
        if np.any(production != 0.0) or np.any(destruction != 0.0):
            raise ValidationError(
                "the two-level closed form holds without photochemistry; "
                "use solve() when source/sink terms are declared"
            )
        rates = self.builder.pair_rates(
            coma=coma, molecule=molecule, radiation_field=radiation_field
        )
        lower, upper = np.argsort(molecule.energies, kind="stable")
        P_lu = rates[:, lower, upper]
        P_ul = rates[:, upper, lower]
        total = P_lu + P_ul
        n_tot = coma.total_density
        active = coma.population_solve_mask
        if np.any(active & (total <= 0.0)):
            raise ValidationError(
                "two-level system has no rate between its levels in cells "
                f"{self._cell_list(np.flatnonzero(active & (total <= 0.0)))} "
                f"(model: {', '.join(self.builder.mechanism_names) or 'empty'})"
            )

        populations = np.zeros((coma.ncell, 2), dtype=np.float64)
        populations[active, upper] = n_tot[active] * P_lu[active] / total[active]
        populations[active, lower] = n_tot[active] * P_ul[active] / total[active]
        return populations

    # --- helpers --------------------------------------------------------------

    @staticmethod
    def _check_shapes(coma, molecule):
        if coma.nlevel != molecule.nlevel:
            raise ValidationError(
                f"coma.nlevel ({coma.nlevel}) must match {molecule.name}.nlevel "
                f"({molecule.nlevel})"
            )

    def _finalize(self, populations, coma):
        """Clip round-off negatives and restore each cell's `n_tot` exactly."""

        n_tot = coma.total_density
        cleaned, valid = kernels.clean_populations(
            populations, n_tot, self.negative_tolerance, NUMPY)
        bad = np.flatnonzero(~valid)
        if bad.size:
            cell = bad[0]
            raise ValidationError(
                "statistical equilibrium produced negative or all-zero level densities in cells "
                f"{self._cell_list(bad)}; e.g. cell {cell}: {populations[cell]!r} "
                f"with n_tot = {n_tot[cell]:.6e} "
                f"(model: {', '.join(self.builder.mechanism_names)})"
            )

        return np.ascontiguousarray(cleaned, dtype=np.float64)

    def _singular_error(self, system):
        cells = [
            cell
            for cell in range(system.matrix.shape[0])
            if np.linalg.matrix_rank(system.matrix[cell]) < system.matrix.shape[1]
        ]
        where = self._cell_list(cells) if cells else "(ill-conditioned; none exactly singular)"
        return ValidationError(
            f"rate matrix is singular in cells {where}: some level is not connected "
            "to the others by any listed process "
            f"(model: {', '.join(self.builder.mechanism_names) or 'empty'})"
        )

    @staticmethod
    def _cell_list(cells, limit=8):
        cells = [int(c) for c in cells]
        shown = ", ".join(str(c) for c in cells[:limit])
        return f"[{shown}{', ...' if len(cells) > limit else ''}] ({len(cells)} total)"

    def __repr__(self) -> str:
        return f"StatisticalEquilibriumSolver({', '.join(self.builder.mechanism_names)})"


__all__ = ["StatisticalEquilibriumSolver"]
