"""One non-LTE iteration: its kernels, their order, and the methods a subclass may replace."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import make_coma
from ComaSpec.Core.Molecule import Molecule
from ComaSpec.Kernels import NonLTE
from ComaSpec.Populations.NonLTESolver import NonLTESolver, nonlte_update
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Rates import (ElectronCollision, MolecularCollision, RadiativeAbsorption,
                            SpontaneousEmission, StimulatedEmission)
from ComaSpec.Results.MeanRadiationField import MeanRadiationField
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver
from ComaSpec.RTSolvers.RTSolver import source_function
from ComaSpec.Spectroscopy.Lamda import Lamda
from ComaSpec.Spectroscopy.WaterCollisionRates import seven_level_collisions
from ComaSpec.Utils.Backend import NUMPY


@pytest.fixture(scope="module")
def water():
    """Seven levels of ortho water, for which the iterations below converge."""

    lamda = Lamda.parse("oh2o@daniel.dat").molecule()
    molecule = Molecule(name="oh2o-7level", levels=lamda.levels[:7], mass=lamda.mass,
                        transitions=[line for line in lamda.transitions if line.level_upper < 7],
                        reduced_mass=lamda.reduced_mass, parent="H2O", spin_isomer="ortho")
    molecule.collision_datasets = seven_level_collisions(molecule.transitions)
    return molecule


def coma_of(molecule):
    return make_coma(ncell=12, r_nucleus=2.0e3, r_outer=1.0e8, heliocentric_distance=1.3,
                     nlevel=molecule.nlevel, molecule=molecule, production_rate=1.0e28)


def nonlte(cls=NonLTESolver, **options):
    settings = dict(tolerance=1.0e-8, max_iter=200)
    settings.update(options)
    return cls(rt_solver=LocalEscapeProbabilitySolver(),
               mechanisms=[SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
                           MolecularCollision(), ElectronCollision()], **settings)


# --- kernels -----------------------------------------------------------------------


def test_effective_field_removes_the_local_part_and_reports_the_clip():
    jBar = np.array([[4.0, 1.0, 2.0, 0.0]])
    lam = np.array([[0.5, 0.5, 0.9, 0.0]])
    S = np.array([[2.0, 4.0, 7.0, 0.0]])
    defined = np.array([[True, True, False, True]])
    with np.errstate(all="raise"):
        effective, used, depth = NonLTE.effective_field(jBar, lam, S, defined, NUMPY)
    assert effective.tolist() == [[3.0, 0.0, 2.0, 0.0]]
    assert used.tolist() == [[0.5, 0.5, 0.0, 0.0]]
    assert depth.tolist() == [[0.0, 0.5, 0.0, 0.0]]       # (2 - 1)/2 where the clip binds


def test_effective_field_keeps_a_nan_visible():
    effective, used, _ = NonLTE.effective_field(
        np.ones((1, 1)), np.full((1, 1), np.nan), np.ones((1, 1)), np.ones((1, 1), dtype=bool), NUMPY)
    assert np.isnan(effective[0, 0]) and np.isnan(used[0, 0])


def test_the_clip_depth_stays_relative_for_a_very_small_field():
    _, _, depth = NonLTE.effective_field(np.array([[1.0e-15]]), np.array([[0.5]]), np.array([[4.0e-15]]),
                                         np.array([[True]]), NUMPY)
    assert depth[0, 0] == pytest.approx(0.5, rel=1.0e-12)


@pytest.mark.parametrize("where", ["population", "previous"])
def test_relative_change_keeps_a_nan_visible(where):
    values = {"population": np.array([[1.0, 2.0], [0.0, 0.0]]), "previous": np.array([[1.0, 2.0], [0.0, 0.0]])}
    floor = np.array([[1.0e-6], [0.0]])
    assert NonLTE.relative_change(**values, floor=floor, xp=NUMPY) == 0.0
    none = np.zeros((0, 2))                      # a subclass may measure a part of the cells
    assert NonLTE.relative_change(none, none, none[:, :1], NUMPY) == 0.0
    values[where][0, 1] = np.nan
    assert np.isnan(NonLTE.relative_change(**values, floor=floor, xp=NUMPY))


def test_relative_change_uses_the_floor_and_ignores_empty_cells():
    previous = np.array([[8.0, 1.0e-9], [0.0, 0.0]])
    population = np.array([[10.0, 3.0e-9], [0.0, 0.0]])
    floor = np.array([[1.0e-6], [0.0]])
    with np.errstate(all="raise"):
        assert NonLTE.relative_change(population, previous, floor, NUMPY) == pytest.approx(0.2)
        assert NonLTE.relative_change(population[1:], previous[1:], floor[1:], NUMPY) == 0.0
        # without the floor the nearly empty level would decide
        assert NonLTE.relative_change(population, previous, 0.0 * floor, NUMPY) == pytest.approx(2.0 / 3.0)


def test_relax_mixes_the_populations():
    assert NonLTE.relax(np.array([4.0]), np.array([8.0]), 0.25, NUMPY).tolist() == [5.0]


# --- order ---------------------------------------------------------------------------


def test_the_update_calls_its_functions_in_order():
    calls = []

    def radiation(n):
        calls.append(("radiation", n))
        return "field"

    def accelerate(field, n):
        calls.append(("accelerate", field, n))
        return "driving"

    def equilibrium(driving):
        calls.append(("equilibrium", driving))
        return "new"

    out = nonlte_update("old", radiation=radiation, accelerate=accelerate, equilibrium=equilibrium)
    assert out == ("new", "field", "driving")
    assert calls == [("radiation", "old"), ("accelerate", "field", "old"), ("equilibrium", "driving")]


@pytest.mark.parametrize("relaxation", [1.0, 0.6])
@pytest.mark.parametrize("acceleration", ["ali", "none"])
def test_a_step_is_the_equilibrium_in_the_field_of_the_old_populations(water, acceleration, relaxation):
    solver = nonlte(acceleration=acceleration, relaxation=relaxation)
    coma, reference = coma_of(water), coma_of(water)
    field, _ = solver.step(coma, water)

    rt = LocalEscapeProbabilitySolver()
    old = rt.solve(reference, water)
    assert np.array_equal(field.jBar, old.jBar)           # the raw field is returned, not the effective one
    assert field.ali_lambda_star is None
    if acceleration == "ali":
        S, defined = source_function(reference, water)
        lam = np.where(defined, old.lambda_star, 0.0)
        old = MeanRadiationField(np.maximum(old.jBar - lam * S, 0.0), ali_lambda_star=lam)
    expected = ((1.0 - relaxation) * reference.population
                + relaxation * solver.se_solver.solve(reference, water, old))
    assert np.allclose(coma.population, expected, rtol=1.0e-12, atol=0.0)


def test_relaxation_and_acceleration_do_not_change_the_solution(water):
    solutions = [nonlte(**options).solve(coma_of(water), water).raise_if_not_converged()
                 for options in ({}, {"relaxation": 0.6}, {"acceleration": "none"})]
    reference = solutions[0].population
    n_tot = reference.sum(axis=1, keepdims=True)
    for solution in solutions[1:]:
        assert np.max(np.abs(solution.population - reference) / n_tot) < 1.0e-6


def test_the_clip_is_counted_even_if_the_equilibrium_fails(water):
    class Clipped(LocalEscapeProbabilitySolver):
        def solve(self, coma, molecule, **options):
            field = super().solve(coma, molecule, **options)
            field.jBar[0, 0] = 0.0               # below Lambda* S: the clip binds
            return field

    def fail(coma, molecule, driving):
        raise RuntimeError("no equilibrium")

    solver, coma = nonlte(acceleration="ali"), coma_of(water)
    solver.rt_solver, solver.se_solver.solve = Clipped(), fail
    LTEInitializer().apply(coma, water)          # the ground state has no source function to remove
    with pytest.raises(RuntimeError, match="no equilibrium"):
        solver.step(coma, water)
    assert solver.ali_clipped >= 1 and solver.ali_clip_depth > 0.5


def test_the_clip_of_a_field_that_returns_itself_is_counted_once(water):
    class Itself(MeanRadiationField):
        def accelerated(self, source, defined):
            self.metadata = {"ali_clipped": 3, "ali_clip_depth": self.depth}
            return self

    class Solver(LocalEscapeProbabilitySolver):
        depths = iter([0.5, 0.25])

        def solve(self, coma, molecule, **options):
            field = super().solve(coma, molecule, **options)
            own = Itself(field.jBar, lambda_star=field.lambda_star)
            own.depth = next(self.depths)
            return own

    solver, coma = nonlte(), coma_of(water)
    solver.rt_solver = Solver()
    solver.step(coma, water)
    assert (solver.ali_clipped, solver.ali_clip_depth) == (3, 0.5)
    solver.step(coma, water)                     # the count adds up, the depth is the largest
    assert (solver.ali_clipped, solver.ali_clip_depth) == (6, 0.5)


# --- replaced methods ------------------------------------------------------------------


def test_the_methods_of_a_subclass_are_still_called(water):
    class Mine(NonLTESolver):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.calls = []

        def relax(self, previous, equilibrium):
            self.calls.append("relax")
            return 0.5 * previous + 0.5 * equilibrium

        def accept(self, coma, population):
            self.calls.append("accept")
            super().accept(coma, population)

        def residual(self, population, previous, floor):
            self.calls.append("residual")
            return 2.0 * super().residual(population, previous, floor)

        def applied_acceleration(self, field):
            return "none"

    mine, same = nonlte(Mine), nonlte(relaxation=0.5, acceleration="none")
    a, b = coma_of(water), coma_of(water)
    _, doubled = mine.step(a, water)
    _, residual = same.step(b, water)
    assert mine.calls == ["relax", "accept", "residual"]
    assert doubled == 2.0 * residual > 0.0
    assert np.array_equal(a.population, b.population)
