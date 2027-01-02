"""The non-LTE iteration: make the populations and their radiation field agree.

Statistical equilibrium is linear once `jBar` is known, but `jBar` is made by
the populations themselves — the opacity and emission of every cell are built
from `n_lower`/`n_upper`. The coupled problem is therefore a fixed point in one
variable, the level populations `n_i(r)`:

    ``n^{k+1} = SE(n^k, jBar(n^k))``

and this controller is the loop that finds it. Each iteration

1. asks `rt_solver` for the `MeanRadiationField` of the populations currently in
   `coma.population`,
2. asks `StatisticalEquilibriumSolver` for the populations that field implies,
3. optionally under-relaxes the update, ``n <- (1 - w) n^k + w n_SE``,
4. writes the result back into `coma` and measures the relative change

       ``eps = max |n^{k+1} - n^k| / max(n^{k+1}, n_floor)``   over cells with gas,

and stops when `eps <= tolerance` or `max_iter` iterations have been run. A run
that hits the cap is reported, not raised: `NonLTESolution.converged` is `False`,
the achieved residual is returned with the last accepted state, and a caller who
would rather fail loudly calls `raise_if_not_converged()`.

Nothing else about the coma iterates. The grid and all five `props` rows (gas
temperature, total density, outflow velocity, electron density and temperature)
are fixed inputs: there is no thermal feedback in this layer, only excitation.

The controller owns no physics. The model is the ordered `mechanisms` list it is
handed — it passes that list straight to the statistical-equilibrium solver and
never reads it — and the transfer model is whichever `RTSolver` it is given, so
the local escape-probability solver, the spherical Λ solver and the DISORT
cross-check are interchangeable here without any change to this file.

Accelerated Λ-iteration (ALI; Rybicki & Hummer 1991) is an effective field
inserted between steps 1 and 2. Plain Λ-iteration converges for any solver but
slowly where the line is thick and the cell's coupling to its own source
function, `Λ*`, approaches one: a photon is absorbed and re-emitted in the same
cell many times, one iteration each. With `acceleration="ali"` the controller
takes `lambda_star` from the field and hands the mechanisms

    ``jBar_eff = jBar - Λ* S_old``   and   ``A_ul (1 - Λ*)``

(`MeanRadiationField.accelerated`), so the local part of the transfer is solved
together with the populations. The rate equations stay linear and the fixed
point is the same; for the local escape-probability solver, ``Λ* = <1 - beta>``
(computed as ``<(1 - beta)/tau · tau>``, the same way as its trapped term, so
it stays accurate where the line is optically thin) is the whole local
operator, and ALI becomes the net-radiative-bracket form ``A_ul <beta>``. A field without `lambda_star` (the DISORT cross-check) runs
under plain Λ-iteration with the default `acceleration="auto"`.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..Kernels import NonLTE as kernels
from ..Results.NonLTESolution import NonLTESolution
from ..RTSolvers.RTSolver import source_function
from ..Utils.Backend import NUMPY
from ..Utils.LineTable import method_replaced
from ..Utils.Numerics import safe_divide
from ..Utils.Validation import ValidationError
from .StatisticalEquilibriumSolver import StatisticalEquilibriumSolver

#: Default residual floor as a fraction of each cell's total density.
DEFAULT_FLOOR_FRACTION = 1.0e-6

#: Accepted values of `NonLTESolver(acceleration=...)`.
ACCELERATIONS = ("auto", "ali", "none")


def nonlte_update(population, *, radiation, accelerate, equilibrium):
    """Steps 1 and 2 of one iteration, without relaxation: `(n_SE, field, driving)`.

    ``radiation(n)`` gives the radiation field of the populations `n`, ``accelerate(field, n)``
    the field that drives the rates (the effective field of ALI, or `field` itself), and
    ``equilibrium(driving)`` the populations these rates imply. At the solution ``n_SE = n``.

    This holds only the order, and calls no array library. `NonLTESolver` passes the methods of
    its solvers, which check values and work with NumPy only. Functions made of kernels can be
    passed instead, and then it can be compiled and differentiated by JAX.
    """

    field = radiation(population)
    driving = accelerate(field, population)
    return equilibrium(driving), field, driving


class NonLTESolver:
    """Iterate `rt_solver` and statistical equilibrium to a common fixed point.

    Parameters
    ----------
    rt_solver
        A population-coupling `RTSolver`; it is called once per iteration as
        ``rt_solver.solve(coma, molecule)``.
    mechanisms
        The ordered `TransitionMechanism` list that defines the excitation model.
        It is handed to the statistical-equilibrium solver unchanged.
    initializer
        Optional population initializer (`LTEInitializer`, `GroundStateInitializer`,
        `PreviousSolutionInitializer`) applied once before the first iteration.
        `None` keeps whatever `coma.population` already holds, which is how a run
        is continued from an earlier solution.
    tolerance, max_iter
        Convergence threshold on the relative population residual, and the
        iteration cap.
    relaxation
        Under-relaxation weight `w` in ``(0, 1]``; `1.0` accepts the equilibrium
        populations as they come. Values below one trade iterations for
        stability where the plain update oscillates.
    floor_fraction, density_floor
        The residual floor `n_floor`, which keeps nearly-empty levels from
        dominating the convergence test: per cell,
        ``n_floor = max(floor_fraction * n_tot, density_floor)``. The relative
        part is what makes the test meaningful across a coma whose density spans
        orders of magnitude; `density_floor` is an optional absolute floor [m^-3].
    normalization_level, negative_tolerance
        Passed through to `StatisticalEquilibriumSolver`.
    acceleration
        ``"auto"`` (default): accelerated Λ-iteration whenever the radiation
        field provides `lambda_star`, plain Λ-iteration otherwise; ``"ali"``:
        always accelerated, an error for a field without `lambda_star`;
        ``"none"``: plain Λ-iteration. `NonLTESolution.metadata` records the
        request (``"acceleration_requested"``) and what was applied to the
        last field (``"acceleration"``; a solver either always or never
        returns `lambda_star`, so this holds for every iteration), and under
        ALI how often `jBar_eff` was clipped at zero: ``"ali_clipped"`` is
        summed over every iteration of the solve (clipped entries times
        iterations, so it grows with the iteration count), and
        ``"ali_clip_depth"`` is the largest relative depth seen in any
        iteration (see `MeanRadiationField.accelerated`). Both are reset by
        `solve`; calling `step` directly keeps adding to them.
    """

    def __init__(
        self,
        *,
        rt_solver,
        mechanisms,
        initializer=None,
        tolerance=1.0e-4,
        max_iter=100,
        relaxation=1.0,
        floor_fraction=DEFAULT_FLOOR_FRACTION,
        density_floor=None,
        normalization_level=None,
        negative_tolerance=1.0e-10,
        acceleration="auto",
    ):
        if acceleration not in ACCELERATIONS:
            raise ValidationError(
                f"acceleration must be one of {ACCELERATIONS}, got {acceleration!r}"
            )
        self.acceleration = acceleration
        if rt_solver is None or not callable(getattr(rt_solver, "solve", None)):
            raise ValidationError(
                "rt_solver must expose solve(coma, molecule) -> MeanRadiationField"
            )
        self.rt_solver = rt_solver
        self.se_solver = StatisticalEquilibriumSolver(
            mechanisms,
            normalization_level=normalization_level,
            negative_tolerance=negative_tolerance,
        )
        self.initializer = initializer
        self.tolerance = _positive(tolerance, name="tolerance")
        self.max_iter = int(max_iter)
        if self.max_iter < 1:
            raise ValidationError("max_iter must be at least one")
        self.relaxation = float(relaxation)
        if not np.isfinite(self.relaxation) or not 0.0 < self.relaxation <= 1.0:
            raise ValidationError("relaxation must satisfy 0 < relaxation <= 1")
        self.floor_fraction = float(floor_fraction)
        if not np.isfinite(self.floor_fraction) or self.floor_fraction < 0.0:
            raise ValidationError("floor_fraction must be finite and non-negative")
        self.density_floor = None if density_floor is None else float(density_floor)
        if self.density_floor is not None and (
            not np.isfinite(self.density_floor) or self.density_floor < 0.0
        ):
            raise ValidationError("density_floor must be finite and non-negative")
        if self.floor_fraction == 0.0 and not self.density_floor:
            raise ValidationError(
                "the residual floor cannot be zero everywhere: give a positive "
                "floor_fraction or an absolute density_floor"
            )

    @property
    def mechanisms(self):
        return self.se_solver.mechanisms

    # --- the loop -------------------------------------------------------------

    def solve(self, coma, molecule):
        """Iterate to convergence and return a `NonLTESolution`."""

        if self.acceleration == "ali" and not getattr(
            self.rt_solver, "provides_lambda_star", True
        ):
            raise ValidationError(
                f"acceleration='ali' needs a radiation field with lambda_star; "
                f"{type(self.rt_solver).__name__} does not provide one"
            )
        self.initialize(coma, molecule)
        floor = self.residual_floor(coma)
        self.ali_clipped, self.ali_clip_depth = 0, 0.0
        history = []
        field = None
        residual = float("inf")
        converged = False
        extra, methods = self._workspace(), self._step_methods()

        for _ in range(self.max_iter):
            # a `solve` or `step` replaced during the iteration may not take the keyword
            unchanged = all(a is b for a, b in zip(methods, self._step_methods()))
            field, residual = self.step(coma, molecule, floor=floor, **(extra if unchanged else {}))
            history.append(residual)
            if residual <= self.tolerance:
                converged = True
                break

        return NonLTESolution(
            coma=coma,
            molecule=molecule,
            radiation_field=field,
            population=coma.population.copy(),
            residual=residual,
            n_iter=len(history),
            converged=converged,
            tolerance=self.tolerance,
            residual_history=tuple(history),
            metadata={
                "rt_solver": getattr(self.rt_solver, "name", type(self.rt_solver).__name__),
                "mechanisms": list(self.se_solver.builder.mechanism_names),
                "acceleration": self.applied_acceleration(field),
                "acceleration_requested": self.acceleration,
                "ali_clipped": self.ali_clipped,
                "ali_clip_depth": self.ali_clip_depth,
                "relaxation": self.relaxation,
                "max_iter": self.max_iter,
                "initializer": (
                    None if self.initializer is None else type(self.initializer).__name__
                ),
                "rt_metadata": dict(getattr(field, "metadata", {}) or {}),
            },
        )

    def initialize(self, coma, molecule):
        """Apply the initializer (if any) and validate the starting state."""

        self.check_inputs(coma, molecule)
        if self.initializer is not None:
            self.initializer.apply(coma, molecule)
        coma.validate()

    def _workspace(self):
        """``{"workspace": ...}`` for the steps of one solve, empty if it cannot be used."""

        # asked from the class: an object that only forwards attributes to a solver has its own solve,
        # and an attribute of this name on the solver is the user's
        make = getattr(type(self.rt_solver), "workspace", None)
        if not callable(make) or method_replaced(self, "step", _LIBRARY):
            return {}
        workspace = make(self.rt_solver)
        return {} if workspace is None else {"workspace": workspace}

    def _step_methods(self):
        """The solver and the functions that receive the workspace, to notice a replaced one."""

        rt_solver = self.rt_solver       # its class need not define `solve`, e.g. if it forwards to a solver
        return (rt_solver, getattr(rt_solver, "__dict__", {}).get("solve"),
                getattr(type(rt_solver), "solve", None), vars(self).get("step"), type(self).step)

    def step(self, coma, molecule, *, floor=None, workspace=None):
        """Run one RT → SE → update cycle; return `(radiation_field, residual)`.

        Public so that a notebook or a test can walk the iteration one step at a
        time. `floor` is recomputed from the coma when omitted; `workspace` is what
        `rt_solver.workspace()` returned, to reuse between steps.
        """

        if floor is None:
            floor = self.residual_floor(coma)
        previous = coma.population.copy()
        extra = {} if workspace is None else {"workspace": workspace}

        # the solvers read the populations from `coma`, which holds `previous` until `accept`
        def accelerate(field, _):
            if self.applied_acceleration(field) != "ali":
                return field
            # S_old: the source functions of the populations the field was made from
            driving = field.accelerated(*source_function(coma, molecule))
            self.ali_clipped = getattr(self, "ali_clipped", 0) + driving.metadata["ali_clipped"]
            self.ali_clip_depth = max(getattr(self, "ali_clip_depth", 0.0),
                                      driving.metadata["ali_clip_depth"])
            return driving

        equilibrium, field, _ = nonlte_update(
            previous,
            radiation=lambda _: self.rt_solver.solve(coma, molecule, **extra),
            accelerate=accelerate,
            equilibrium=lambda driving: self.se_solver.solve(coma, molecule, driving))
        updated = self.relax(previous, equilibrium)
        self.accept(coma, updated)
        return field, self.residual(coma.population, previous, floor)

    def applied_acceleration(self, field):
        """``"ali"`` or ``"none"``: what this controller does with `field`."""

        if self.acceleration == "none" or field is None:
            return "none"
        has_lambda = getattr(field, "lambda_star", None) is not None
        if self.acceleration == "ali" and not has_lambda:
            raise ValidationError(
                f"acceleration='ali' needs a radiation field with lambda_star; "
                f"{type(self.rt_solver).__name__} does not provide one"
            )
        return "ali" if has_lambda else "none"

    def relax(self, previous, equilibrium):
        """``(1 - w) n^k + w n_SE``; the equilibrium field itself when `w == 1`."""

        if self.relaxation == 1.0:
            return equilibrium
        return kernels.relax(previous, equilibrium, self.relaxation, NUMPY)

    def accept(self, coma, population):
        """Write `population` into `coma`, preserving the coma's invariants.

        The update is routed through `frac` rather than `population_to_fraction()`
        on purpose: that method would overwrite `props[IDEN]` with the population
        sums, letting the total-density profile drift by a round-off every
        iteration. Normalizing by the coma's own `n_tot` instead keeps the given
        density profile exact and `frac` exactly normalized, and makes a genuine
        violation of the total density an error rather than a silent rewrite.
        """

        values = np.asarray(population, dtype=np.float64)
        if values.shape != (coma.ncell, coma.nlevel):
            raise ValidationError(
                f"population update must have shape {(coma.ncell, coma.nlevel)}, "
                f"got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValidationError("population update is not finite")
        if np.any(values < 0.0):
            raise ValidationError("population update has negative level densities")

        n_tot = coma.total_density
        active = coma.population_solve_mask
        sums = values.sum(axis=1)
        drift = np.abs(sums - n_tot)
        bad = np.flatnonzero(active & (drift > 1.0e-9 * n_tot))
        if bad.size:
            cell = int(bad[0])
            raise ValidationError(
                "population update does not preserve the per-cell total density in "
                f"{bad.size} cell(s); e.g. cell {cell}: sum {sums[cell]:.6e} vs "
                f"n_tot {n_tot[cell]:.6e}"
            )

        coma.frac[:] = safe_divide(
            values, n_tot[:, None], fill=0.0, where=active[:, None]
        )
        coma.fraction_to_population()

    # --- convergence ----------------------------------------------------------

    def residual_floor(self, coma):
        """`n_floor (ncell, 1)` [m^-3]: the scale below which a level is empty."""

        floor = self.floor_fraction * coma.total_density
        if self.density_floor is not None:
            floor = np.maximum(floor, self.density_floor)
        return np.ascontiguousarray(floor, dtype=np.float64)[:, None]

    def residual(self, population, previous, floor):
        """``max |n^{k+1} - n^k| / max(n^{k+1}, n_floor)`` over cells with gas.

        Cells with no molecules have a zero floor and zero populations, so they
        drop out of the maximum instead of dividing zero by zero.
        """

        return float(kernels.relative_change(population, previous, floor, NUMPY))

    # --- validation -----------------------------------------------------------

    @staticmethod
    def check_inputs(coma, molecule):
        if molecule is None:
            raise ValidationError("NonLTESolver requires a molecule")
        if coma.nlevel != molecule.nlevel:
            raise ValidationError(
                f"coma.nlevel ({coma.nlevel}) must match {molecule.name}.nlevel "
                f"({molecule.nlevel})"
            )

    def __repr__(self) -> str:
        return (
            f"NonLTESolver(rt_solver={self.rt_solver!r}, "
            f"mechanisms=[{', '.join(self.se_solver.builder.mechanism_names)}], "
            f"tolerance={self.tolerance:.3e}, max_iter={self.max_iter}, "
            f"relaxation={self.relaxation}, acceleration={self.acceleration!r})"
        )


def _positive(value, *, name):
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValidationError(f"{name} must be finite and positive")
    return number


#: The method as defined above, to notice one that is replaced on the class itself.
_LIBRARY = SimpleNamespace(step=NonLTESolver.step)

__all__ = ["NonLTESolver", "ACCELERATIONS", "DEFAULT_FLOOR_FRACTION", "nonlte_update"]
