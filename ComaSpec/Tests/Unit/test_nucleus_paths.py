"""The nucleus term for all cells at once, and what one non-LTE solve keeps between iterations."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from ComaSpec.Core import Nucleus, make_coma
from ComaSpec.Core.Molecule import Molecule
from ComaSpec.Populations.NonLTESolver import NonLTESolver
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Rates import (MolecularCollision, RadiativeAbsorption, SpontaneousEmission,
                            StimulatedEmission)
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, NucleusPaths
from ComaSpec.RTSolvers.ShellRays import (NucleusBoundary, ShellRayTracer, SortedGrid,
                                          SurfaceField)
from ComaSpec.Spectroscopy.Lamda import Lamda
from ComaSpec.Spectroscopy.WaterCollisionRates import seven_level_collisions


class CellByCell(ShellRayTracer):
    """The library's rays under another class: the solver then asks it cell by cell, as in v1.0."""


def solver(tracer=ShellRayTracer, cls=LocalEscapeProbabilitySolver):
    made = cls(n_mu=16)
    made.tracer = tracer(n_mu_nucleus=8, n_freq=12, n_sub=3)
    return made


@pytest.fixture(scope="module")
def water():
    """Seven levels of ortho water, for which the iterations below converge."""

    lamda = Lamda.parse("oh2o@daniel.dat").molecule()
    molecule = Molecule(name="oh2o-7level", levels=lamda.levels[:7], mass=lamda.mass,
                        transitions=[line for line in lamda.transitions if line.level_upper < 7],
                        reduced_mass=lamda.reduced_mass, parent="H2O", spin_isomer="ortho")
    molecule.collision_datasets = seven_level_collisions(molecule.transitions)
    return molecule


def coma_of(molecule, emissivity=1.0, Q=3.0e26, ncell=16):
    return make_coma(ncell=ncell, r_nucleus=2.0e3, r_outer=1.0e8, heliocentric_distance=1.3,
                     nlevel=molecule.nlevel, molecule=molecule, production_rate=Q,
                     nucleus=Nucleus(radius=2.0e3, brightness_temperature=180.0, emissivity=emissivity),
                     initializer=LTEInitializer())


def nonlte(rt_solver, *more, **options):
    mechanisms = [SpontaneousEmission(), RadiativeAbsorption(), StimulatedEmission(),
                  MolecularCollision(), *more]
    return NonLTESolver(rt_solver=rt_solver, mechanisms=mechanisms, tolerance=1.0e-6,
                        max_iter=60, **options)


def assert_same(a, b, rtol=1.0e-11):
    assert np.max(np.abs(a - b)) <= rtol * np.max(np.abs(b)) and np.any(b)


@pytest.mark.parametrize("emissivity", [1.0, 0.5])
@pytest.mark.parametrize("Q", [1.0e25, 1.0e27])
def test_all_cells_at_once_agree_with_the_rays_of_each_cell(water, emissivity, Q):
    coma = coma_of(water, emissivity, Q)
    term, reference = (solver(t).nucleus_correction(coma, water) for t in (ShellRayTracer, CellByCell))
    assert np.allclose(term, reference, rtol=1.0e-10, atol=1.0e-14 * np.max(np.abs(reference)))


@pytest.mark.parametrize("emissivity", [1.0, 0.5])
def test_small_blocks_and_no_memory_give_the_same_term(water, emissivity, monkeypatch):
    coma = coma_of(water, emissivity)
    whole = solver().nucleus_correction(coma, water)
    monkeypatch.setattr(NucleusPaths, "BLOCK_ELEMENTS", 2**14)
    rt = solver()
    rt.path_memory_limit = 0
    workspace = rt.workspace()
    for _ in range(2):
        assert_same(rt.nucleus_correction(coma, water, workspace=workspace), whole, 1.0e-13)
    assert not workspace._cells and not workspace._surface


def test_paths_are_made_once_and_again_when_an_input_changes(water):
    coma = coma_of(water, emissivity=0.5)
    rt, reference = solver(), solver(CellByCell)
    workspace = rt.workspace()

    def check(builds):
        assert_same(rt.nucleus_correction(coma, water, workspace=workspace),
                    reference.nucleus_correction(coma, water))
        assert workspace.builds == builds

    check(1)
    coma.population[:, :2] = coma.population[:, 1::-1].copy()
    coma.nucleus.brightness_temperature = 150.0
    check(1)                                         # neither is an input of the paths
    coma.radial_velocity[:] = 1.1 * coma.radial_velocity
    check(2)
    coma.gas_temperature[:] = 1.2 * coma.gas_temperature
    check(3)
    coma.nucleus.emissivity = 1.0
    check(4)
    rt.tracer, reference.tracer = ShellRayTracer(n_sub=2), CellByCell(n_sub=2)
    check(5)


@pytest.mark.parametrize("emissivity", [1.0, 0.5])
def test_nonlte_solve_makes_the_paths_once(water, emissivity, monkeypatch):
    made = []
    original = NucleusPaths.NucleusPaths
    solver_module = sys.modules[LocalEscapeProbabilitySolver.__module__]
    monkeypatch.setattr(solver_module, "NucleusPaths",
                        lambda limit: made.append(original(limit)) or made[-1])
    results = [nonlte(solver(t)).solve(coma_of(water, emissivity), water)
               for t in (ShellRayTracer, CellByCell)]
    assert len(made) == 1 and made[0].builds == 1
    assert all(result.converged for result in results)     # an iteration that does not converge amplifies round-off
    assert results[0].n_iter == results[1].n_iter > 2
    assert_same(results[0].population, results[1].population)


def test_a_mechanism_that_edits_the_coma_is_followed(water):
    class Warming(SpontaneousEmission):
        """Warms and speeds up the gas during the first iterations."""

        calls = 0

        def evaluate(self, *, coma, **kwargs):
            self.calls += 1
            if self.calls < 4:
                coma.gas_temperature[:] = 1.1 * coma.gas_temperature
                coma.radial_velocity[:] = 1.05 * coma.radial_velocity
            return super().evaluate(coma=coma, **kwargs)

    def solved(tracer):
        mechanisms = [Warming(), RadiativeAbsorption(), StimulatedEmission(), MolecularCollision()]
        return NonLTESolver(rt_solver=solver(tracer), mechanisms=mechanisms, tolerance=1.0e-6,
                            max_iter=60).solve(coma_of(water), water)

    a, b = solved(ShellRayTracer), solved(CellByCell)
    assert a.converged and a.n_iter == b.n_iter > 4
    assert_same(a.population, b.population)


# --- user code that replaces a part is called as it is --------------------------------


class OwnSolve(LocalEscapeProbabilitySolver):
    def solve(self, coma, molecule):
        return super().solve(coma, molecule)


class OwnCorrection(LocalEscapeProbabilitySolver):
    def nucleus_correction(self, coma, molecule):
        return 0.5 * super().nucleus_correction(coma, molecule)


class Forwarding:
    """Not a subclass: passes everything it does not know on to a solver."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def solve(self, coma, molecule):
        return self.inner.solve(coma, molecule)


def test_a_replaced_part_gets_no_workspace(water):
    assert solver().workspace() is not None
    for rt in (solver(cls=OwnSolve), solver(cls=OwnCorrection), solver(CellByCell)):
        assert rt.workspace() is None
    rt = solver()
    rt.solve = lambda coma, molecule: None
    assert rt.workspace() is None
    rt = solver()
    rt.tracer.profile_path = rt.tracer.profile_path
    assert rt.workspace() is None


@pytest.mark.parametrize("make", [lambda: solver(cls=OwnSolve), lambda: Forwarding(solver())])
def test_a_wrapped_solver_gives_the_same_populations(water, make):
    plain, wrapped = (nonlte(rt).solve(coma_of(water), water) for rt in (solver(), make()))
    assert plain.converged
    assert_same(wrapped.population, plain.population)


def test_replaced_correction_and_rays_are_used(water):
    coma = coma_of(water)
    term = solver().solve(coma, water).metadata["nucleus_term"]
    assert_same(solver(cls=OwnCorrection).solve(coma, water).metadata["nucleus_term"], 0.5 * term)

    class Longer(ShellRayTracer):
        def profile_path(self, *args):
            D, shell = super().profile_path(*args)
            return 2.0 * D, shell

    changed = solver(Longer).solve(coma, water).metadata["nucleus_term"]
    assert np.max(np.abs(changed - term)) > 1.0e-3 * np.max(np.abs(term))


def test_a_replaced_step_is_called_without_the_workspace(water):
    class Counting(NonLTESolver):
        steps = 0

        def step(self, coma, molecule, *, floor=None):
            self.steps += 1
            return super().step(coma, molecule, floor=floor)

    plain = nonlte(solver())
    counting = Counting(rt_solver=solver(), mechanisms=plain.mechanisms, tolerance=1.0e-6, max_iter=60)
    a, b = (s.solve(coma_of(water), water) for s in (plain, counting))
    assert a.converged and counting.steps == b.n_iter
    assert_same(b.population, a.population)


def scaled(index, factor):
    """Replacement for a method that returns a tuple: entry `index` is multiplied by `factor`."""

    def wrap(original):
        def method(*args, **kwargs):
            out = list(original(*args, **kwargs))
            out[index] = factor * out[index]
            return tuple(out)
        return method
    return wrap


def then(change):
    """Replacement that calls the original and returns ``change(result)``."""

    def wrap(original):
        def method(self, *args, **kwargs):
            return change(original(self, *args, **kwargs))
        return method
    return wrap


def with_attribute(name, factor):
    """Replacement for a method that makes or returns an object: its `name` is multiplied by `factor`."""

    def wrap(original):
        def method(self, *args, **kwargs):
            made = original(self, *args, **kwargs)
            target = self if made is None else made
            setattr(target, name, factor * getattr(target, name))
            return made
        return method
    return wrap


#: Every method that is called for the nucleus term cell by cell, but not for all cells at once.
CLASS_METHODS = [
    (ShellRayTracer, "rays", then(lambda rays: {**rays, "weight": 1.5 * rays["weight"]})),
    (ShellRayTracer, "receiving_nodes", then(lambda y: y + 300.0)),
    (ShellRayTracer, "profile_path", scaled(0, 2.0)),
    (ShellRayTracer, "surface_incidence", with_attribute("from_gas", 2.0)),
    (NucleusBoundary, "__init__", with_attribute("thermal", 0.5)),
    (NucleusBoundary, "from_coma", with_attribute("albedo", 0.5)),
    (NucleusBoundary, "intensity", scaled(0, 0.5)),
    (SurfaceField, "__init__", with_attribute("from_gas", 2.0)),
    (SurfaceField, "at", scaled(0, 2.0)),
    (SortedGrid, "velocity", then(lambda v: 1.5 * v)),
]


@pytest.mark.parametrize("cls, name, replacement", CLASS_METHODS,
                         ids=[f"{cls.__name__}.{name}" for cls, name, _ in CLASS_METHODS])
def test_a_method_replaced_on_its_class_is_used(water, cls, name, replacement, monkeypatch):
    coma = coma_of(water, emissivity=0.5, Q=1.0e27)
    rt = solver()
    workspace = rt.workspace()
    plain = rt.nucleus_correction(coma, water, workspace=workspace)

    original = vars(cls)[name]
    if isinstance(original, classmethod):
        monkeypatch.setattr(cls, name, classmethod(replacement(original.__func__)))
    else:
        monkeypatch.setattr(cls, name, replacement(original))
    reference = solver(CellByCell).nucleus_correction(coma, water)
    assert np.max(np.abs(reference - plain)) > 1.0e-4 * np.max(np.abs(plain))
    assert_same(solver().nucleus_correction(coma, water), reference)
    # also in the middle of a solve, and a solve that starts now keeps no paths
    assert_same(rt.nucleus_correction(coma, water, workspace=workspace), reference)
    assert rt.workspace() is None

    monkeypatch.undo()
    assert rt.workspace() is not None
    assert_same(rt.nucleus_correction(coma, water, workspace=workspace), plain, 1.0e-15)


def test_a_nonlte_solve_uses_a_method_replaced_on_its_class(water, monkeypatch):
    def solved(tracer):
        solution = nonlte(solver(tracer)).solve(coma_of(water, emissivity=0.5), water)
        assert solution.converged
        return solution.n_iter, solution.population / solution.population.sum(axis=1, keepdims=True)

    _, plain = solved(ShellRayTracer)
    monkeypatch.setattr(ShellRayTracer, "profile_path", scaled(0, 2.0)(ShellRayTracer.profile_path))
    (n_iter, changed), (n_reference, reference) = solved(ShellRayTracer), solved(CellByCell)
    assert n_iter == n_reference
    assert_same(changed, reference)
    assert np.max(np.abs(changed - plain)) > 1.0e-7


#: Where each input of the paths is found, given the tracer, the grid and the Doppler widths.
PATH_INPUTS = {
    "r": lambda tracer, grid, sigma: grid.r,
    "v": lambda tracer, grid, sigma: grid.v,
    "rb": lambda tracer, grid, sigma: grid.rb,
    "sigma": lambda tracer, grid, sigma: sigma,
    "nodes": lambda tracer, grid, sigma: tracer._legendre_nucleus[0],
    "weights": lambda tracer, grid, sigma: tracer._legendre_nucleus[1],
    "x_freq": lambda tracer, grid, sigma: tracer.x_freq,
    "w_freq": lambda tracer, grid, sigma: tracer.w_freq,
    "n_sub": lambda tracer, grid, sigma: tracer.n_sub,
    "surface_nodes": lambda tracer, grid, sigma: tracer._legendre[0],
    "surface_weights": lambda tracer, grid, sigma: tracer._legendre[1],
}


@pytest.mark.parametrize("name", PATH_INPUTS)
def test_an_input_changed_in_place_makes_the_paths_again(water, name):
    """Each input alone. The same arrays are passed again, so a kept reference would change too."""

    coma = coma_of(water, emissivity=0.5)
    rt = solver()
    rt.tracer.n_sub = np.array(rt.tracer.n_sub)          # an array as well, to change it in place
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    states = rt.line_states(coma, water)
    sigma = states.sigma_v[grid.order, 0]

    def term(paths):
        return paths.correction(rt.tracer, grid, sigma, states, coma.nucleus, water)

    paths = rt.workspace()
    before = term(paths)
    assert paths._inputs.keys() == PATH_INPUTS.keys()    # a new input needs an entry above
    term(paths)
    assert paths.builds == 1

    value = PATH_INPUTS[name](rt.tracer, grid, sigma)
    value[...] = 2 if name == "n_sub" else 0.95 * value
    after = term(paths)
    assert paths.builds == 2
    assert_same(after, term(rt.workspace()), 1.0e-15)
    assert np.max(np.abs(after - before)) > 1.0e-6 * np.max(np.abs(before))


def old_solve(original):
    return lambda self, coma, molecule: original(self, coma, molecule)


def old_step(original):
    return lambda self, coma, molecule, *, floor=None: original(self, coma, molecule, floor=floor)


@pytest.mark.parametrize("cls, name, old", [
    (LocalEscapeProbabilitySolver, "solve", old_solve),
    (LocalEscapeProbabilitySolver, "nucleus_correction", old_solve),
    (NonLTESolver, "step", old_step),
], ids=["solve", "nucleus_correction", "step"])
@pytest.mark.parametrize("rt_class", [LocalEscapeProbabilitySolver, OwnCorrection])
def test_a_solver_method_replaced_on_its_class_needs_no_new_keyword(
        water, cls, name, old, rt_class, monkeypatch):
    """The replacement has the signature of v1.0, and is called in every iteration."""

    plain = nonlte(solver(cls=rt_class)).solve(coma_of(water, emissivity=0.5), water)
    calls = []
    replacement = old(vars(cls)[name])
    monkeypatch.setattr(cls, name,
                        lambda *args, **kwargs: calls.append(1) or replacement(*args, **kwargs))
    replaced = nonlte(solver(cls=rt_class)).solve(coma_of(water, emissivity=0.5), water)
    assert plain.converged and len(calls) == replaced.n_iter == plain.n_iter
    assert_same(replaced.population, plain.population)


class OwnWorkspace(LocalEscapeProbabilitySolver):
    workspace = {"kept by": "the user"}


def with_own_workspace(value):
    rt = solver()
    rt.workspace = value
    return rt


@pytest.mark.parametrize("make", [
    lambda: with_own_workspace({"kept by": "the user"}), lambda: with_own_workspace(np.ones(3)),
    lambda: with_own_workspace(None), lambda: with_own_workspace(lambda: "the user's"),
    lambda: solver(cls=OwnWorkspace),
], ids=["dict", "array", "None", "function", "on the class"])
def test_an_attribute_called_workspace_is_left_to_the_user(water, make):
    rt = make()
    value = rt.workspace
    plain, own = (nonlte(each).solve(coma_of(water), water) for each in (solver(), rt))
    assert plain.converged and own.n_iter == plain.n_iter
    assert_same(own.population, plain.population)
    assert rt.workspace is value
