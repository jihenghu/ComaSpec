"""The spherical Λ with kernels: against the ray tracer cell by cell, and what one solve keeps."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from ComaSpec.Core import Nucleus
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, SphericalLambdaSolver
from ComaSpec.RTSolvers.CellPaths import CellPaths
from ComaSpec.RTSolvers.ShellRays import ShellRayTracer, SortedGrid, crossed_shells
from ComaSpec.Tests.Unit.test_nucleus_paths import (CLASS_METHODS, PATH_INPUTS, CellByCell,
                                                    assert_same, coma_of, nonlte, old_solve, old_step,
                                                    water)
from ComaSpec.Tests.Unit.test_rt_solvers import hubble_coma, three_level_molecule

paths_module = sys.modules[CellPaths.__module__]
solver_module = sys.modules[SphericalLambdaSolver.__module__]

__all__ = ["water"]          # the fixture


def solver(tracer=ShellRayTracer, cls=SphericalLambdaSolver, **options):
    made = cls()
    made.tracer = tracer(**{"n_mu": 8, "n_mu_nucleus": 4, "n_freq": 8, "n_sub": 3, **options})
    return made


def parts(field):
    return {"jBar": field.jBar, "boundary": field.metadata["boundary"],
            "escape": field.escape_probability, "lambda_star": field.lambda_star,
            "lambda_operator": field.lambda_operator}


def assert_same_field(a, b, rtol=1.0e-11):
    a, b = parts(a), parts(b)
    for name in b:
        # line by line: the lines differ by many orders of magnitude
        scale = np.max(np.abs(b[name]), axis=tuple(range(b[name].ndim - 1)))
        assert a[name].shape == b[name].shape and np.any(scale > 0.0), name
        assert np.all(np.abs(a[name] - b[name]) <= rtol * scale), name


def nucleus_case(molecule, case, **options):
    coma = coma_of(molecule, emissivity=0.5 if case == "reflecting" else 1.0, **options)
    if case == "dark":
        coma.nucleus = Nucleus(radius=2.0e3)
    elif case == "none":
        coma.nucleus = None
    return coma


@pytest.mark.parametrize("case", ["none", "dark", "black", "reflecting"])
@pytest.mark.parametrize("Q", [1.0e25, 1.0e28])
@pytest.mark.parametrize("n_sub", [1, 3])
def test_agrees_with_the_ray_tracer(water, case, Q, n_sub):
    coma = nucleus_case(water, case, Q=Q)
    fields = [solver(t, n_sub=n_sub).solve(coma, water) for t in (ShellRayTracer, CellByCell)]
    assert_same_field(*fields)
    assert fields[0].metadata.keys() == fields[1].metadata.keys()


@pytest.mark.parametrize("reverse", [False, True])
def test_cells_stored_from_the_outside_in(reverse):
    molecule = three_level_molecule()
    coma = hubble_coma(molecule, n_tot=1.0e10, ncell=12, reverse=reverse)
    assert_same_field(*(solver(t).solve(coma, molecule) for t in (ShellRayTracer, CellByCell)))


def test_lambda_times_source_plus_boundary_is_jbar(water):
    coma = nucleus_case(water, "reflecting", Q=1.0e27)
    rt = solver()
    field, states = rt.solve(coma, water), rt.line_states(coma, water)
    assert np.all(states.K > 0.0)
    gas = np.einsum("ijt,jt->it", field.lambda_operator, states.E / states.K)
    assert np.allclose(gas + field.metadata["boundary"], field.jBar, rtol=1.0e-12, atol=0.0)


@pytest.mark.parametrize("case", ["black", "reflecting"])
def test_few_lines_at_once_and_less_memory_give_the_same_field(water, case, monkeypatch):
    coma = nucleus_case(water, case)
    whole = solver().solve(coma, water)
    full = solver().workspace()
    solver().solve(coma, water, workspace=full)
    monkeypatch.setattr(paths_module, "LINE_ELEMENTS", 1)
    for limit, kept in ((0, 0), (full._held // 2, None), (full._held, coma.ncell)):
        rt = solver()
        rt.path_memory_limit = limit
        workspace = rt.workspace()
        for _ in range(2):
            assert_same_field(rt.solve(coma, water, workspace=workspace), whole, 1.0e-13)
            assert workspace._held <= limit
        number = len(workspace._cells)
        assert number == kept if kept is not None else 0 < number < coma.ncell


def test_paths_are_made_once_and_again_when_an_input_changes(water):
    coma = nucleus_case(water, "reflecting")
    rt, reference = solver(), solver(CellByCell)
    workspace = rt.workspace()

    def check(builds):
        assert_same_field(rt.solve(coma, water, workspace=workspace), reference.solve(coma, water))
        assert workspace.builds == builds
        kept = [*workspace._cells.values(), *workspace._surface.values()]
        assert workspace._held == sum(a.nbytes for made in kept for a in made if a is not None)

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
    rt.tracer, reference.tracer = ShellRayTracer(n_mu=6), CellByCell(n_mu=6)
    check(5)


@pytest.mark.parametrize("name", [*PATH_INPUTS, "mu_nodes", "mu_weights"])
def test_an_input_changed_in_place_makes_the_paths_again(water, name):
    coma = nucleus_case(water, "black")
    rt = solver()
    if name.startswith("surface"):
        coma.nucleus.emissivity = 0.5
    rt.tracer.n_sub = np.array(rt.tracer.n_sub)      # an array as well, to change it in place
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    states = rt.line_states(coma, water)
    sigma = states.sigma_v[grid.order, 0]

    def jbar(paths):
        return paths.field(rt.tracer, grid, sigma, states, coma.nucleus, water)[0]

    paths = rt.workspace()
    before = jbar(paths)
    assert set(paths._inputs) <= {*PATH_INPUTS, "mu_nodes", "mu_weights"}    # a new one needs a test
    where = {**PATH_INPUTS, "mu_nodes": PATH_INPUTS["surface_nodes"],
             "mu_weights": PATH_INPUTS["surface_weights"]}[name]
    value = where(rt.tracer, grid, sigma)
    value[...] = 2 if name == "n_sub" else 0.95 * value
    after = jbar(paths)
    assert paths.builds == 2
    assert_same(after, jbar(rt.workspace()), 1.0e-15)
    assert np.any(after != before)


@pytest.mark.parametrize("acceleration", ["ali", "none"])
def test_nonlte_solve_makes_the_paths_once(water, acceleration, monkeypatch):
    made = []
    monkeypatch.setattr(solver_module, "CellPaths",
                        lambda limit: made.append(CellPaths(limit)) or made[-1])
    options = dict(Q=1.0e26, ncell=10)
    results = [nonlte(solver(t), acceleration=acceleration)
               .solve(nucleus_case(water, "reflecting", **options), water)
               for t in (ShellRayTracer, CellByCell)]
    assert len(made) == 1 and made[0].builds == 1
    assert all(result.converged for result in results)
    assert results[0].n_iter == results[1].n_iter > 2
    assert_same(results[0].population, results[1].population)


# --- user code that replaces a part is called as it is --------------------------------


class OwnSolve(SphericalLambdaSolver):
    def solve(self, coma, molecule):
        return super().solve(coma, molecule)


def test_a_replaced_part_gets_no_workspace(monkeypatch):
    assert isinstance(solver().workspace(), CellPaths)
    assert solver(cls=OwnSolve).workspace() is None and solver(CellByCell).workspace() is None
    rt = solver()
    rt.solve = lambda coma, molecule: None
    assert rt.workspace() is None
    rt = solver()
    rt.tracer.profile_path = rt.tracer.profile_path
    assert rt.workspace() is None
    monkeypatch.setattr(SphericalLambdaSolver, "solve", old_solve(SphericalLambdaSolver.solve))
    assert solver().workspace() is None


def test_a_wrapped_solver_gives_the_same_populations(water):
    plain, wrapped = (nonlte(solver(cls=cls)).solve(nucleus_case(water, "black", Q=1e26, ncell=8), water)
                      for cls in (SphericalLambdaSolver, OwnSolve))
    assert plain.converged and wrapped.n_iter == plain.n_iter
    assert_same(wrapped.population, plain.population)


@pytest.mark.parametrize("cls, name, replacement", CLASS_METHODS,
                         ids=[f"{cls.__name__}.{name}" for cls, name, _ in CLASS_METHODS])
def test_a_method_replaced_on_its_class_is_used(water, cls, name, replacement, monkeypatch):
    coma = nucleus_case(water, "reflecting", Q=1.0e27)
    rt = solver()
    workspace = rt.workspace()
    plain = rt.solve(coma, water, workspace=workspace)
    original = vars(cls)[name]
    if isinstance(original, classmethod):
        monkeypatch.setattr(cls, name, classmethod(replacement(original.__func__)))
    else:
        monkeypatch.setattr(cls, name, replacement(original))
    reference = solver(CellByCell).solve(coma, water)
    assert np.max(np.abs(reference.jBar / plain.jBar - 1.0)) > 1.0e-5
    # also in the middle of a solve
    assert np.array_equal(rt.solve(coma, water, workspace=workspace).jBar, reference.jBar)


def test_replaced_nucleus_rays_are_used(water, monkeypatch):
    coma = nucleus_case(water, "black", Q=1.0e25)
    plain = solver().solve(coma, water).jBar
    monkeypatch.setattr(ShellRayTracer, "nucleus_rays", property(lambda self: slice(0, 0)))
    changed, reference = (solver(t).solve(coma, water).jBar for t in (ShellRayTracer, CellByCell))
    assert np.array_equal(changed, reference)
    assert np.max(np.abs(changed / plain - 1.0)) > 0.1


def replace_during(nonlte_solver, change):
    """Call `change(nonlte_solver)` after the second iteration."""

    calls, original = [], nonlte_solver.accept

    def accept(coma, population):
        original(coma, population)
        calls.append(1)
        if len(calls) == 2:
            change(nonlte_solver)

    nonlte_solver.accept = accept
    return nonlte_solver


def old_rt_solve(s):
    original = s.rt_solver.solve
    s.rt_solver.solve = lambda coma, molecule: original(coma, molecule)


def old_nonlte_step(s):
    original = s.step
    s.step = lambda coma, molecule, *, floor=None: original(coma, molecule, floor=floor)


def old_rt_solver(s):
    s.rt_solver = solver(CellByCell)


def old_correction(s):
    original = s.rt_solver.nucleus_correction
    s.rt_solver.nucleus_correction = lambda coma, molecule: original(coma, molecule)


@pytest.mark.parametrize("cls, change", [
    (SphericalLambdaSolver, old_rt_solve), (SphericalLambdaSolver, old_nonlte_step),
    (SphericalLambdaSolver, old_rt_solver), (LocalEscapeProbabilitySolver, old_rt_solve),
    (LocalEscapeProbabilitySolver, old_nonlte_step), (LocalEscapeProbabilitySolver, old_correction)])
def test_a_method_of_v1_0_installed_during_the_iteration_is_called(water, cls, change):
    def solved(change):
        rt = solver(cls=cls)
        return replace_during(nonlte(rt), change).solve(
            nucleus_case(water, "black", Q=1.0e26, ncell=8), water)

    plain, changed = solved(lambda s: None), solved(change)
    assert plain.converged and changed.n_iter == plain.n_iter > 2
    assert_same(changed.population, plain.population)


@pytest.mark.parametrize("patch", ["solve", "step"])
def test_a_class_method_of_v1_0_installed_during_the_iteration_is_called(water, patch, monkeypatch):
    from ComaSpec.Populations.NonLTESolver import NonLTESolver

    def change(s):
        if patch == "solve":
            monkeypatch.setattr(SphericalLambdaSolver, "solve", old_solve(SphericalLambdaSolver.solve))
        else:
            monkeypatch.setattr(NonLTESolver, "step", old_step(NonLTESolver.step))

    results = [replace_during(nonlte(solver()), c).solve(
        nucleus_case(water, "black", Q=1.0e26, ncell=8), water) for c in (lambda s: None, change)]
    assert results[0].n_iter == results[1].n_iter > 2
    assert_same(results[1].population, results[0].population)


class ForwardingAll:
    """Passes everything on to a solver, `solve` included."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)


class SolveAssigned:
    def __init__(self, inner):
        self.solve = lambda coma, molecule: inner.solve(coma, molecule)


class Slots:
    """No `__dict__` either."""

    __slots__ = ("solve",)

    def __init__(self, inner):
        self.solve = inner.solve


@pytest.mark.parametrize("cls", [SphericalLambdaSolver, LocalEscapeProbabilitySolver])
@pytest.mark.parametrize("wrap", [ForwardingAll, SolveAssigned, Slots, lambda rt: Mock(wraps=rt),
                                  lambda rt: SimpleNamespace(solve=rt.solve)],
                         ids=["forwarding", "assigned", "slots", "mock", "namespace"])
def test_a_solver_object_without_solve_on_its_class(water, cls, wrap):
    plain, wrapped = (nonlte(rt).solve(nucleus_case(water, "black", Q=1.0e26, ncell=6), water)
                      for rt in (solver(cls=cls), wrap(solver(cls=cls))))
    assert plain.converged and wrapped.n_iter == plain.n_iter
    assert_same(wrapped.population, plain.population)


# --- the crossings ---------------------------------------------------------------------


def test_crossed_shells_of_rays_in_all_directions(water):
    """From every cell: each ray is covered once, without gaps, in the right shells."""

    coma = coma_of(water)
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    tracer = ShellRayTracer(n_mu=8, n_mu_nucleus=4)
    for k in range(grid.ncell):
        rays = tracer.rays(grid, k)
        ray, shell, s_a, s_b, table = crossed_shells(grid.rb, rays)
        middle = 0.5 * (s_a + s_b)
        R = np.sqrt(rays["b2"][ray] + (middle - rays["s_c"][ray]) ** 2)
        assert np.all(s_b > s_a)
        assert np.all((R > grid.rb[shell]) & (R < grid.rb[shell + 1]))
        for j in range(rays["eta"].size):
            mine = table[j][table[j] < ray.size]
            assert np.all(ray[mine] == j)
            ends = np.append(s_a[mine], s_b[mine][-1])
            tolerance = 1.0e-9 * rays["s_end"][j]
            assert abs(ends[0]) <= tolerance and abs(ends[-1] - rays["s_end"][j]) <= tolerance
            assert np.all(np.abs(s_a[mine][1:] - s_b[mine][:-1]) <= tolerance)
        assert np.all(np.sort(table[table < ray.size]) == np.arange(ray.size))
