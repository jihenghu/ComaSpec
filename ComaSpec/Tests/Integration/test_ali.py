"""Integration tests for accelerated Λ-iteration (ALI, issue #10).

ALI (Rybicki & Hummer 1991) changes how the non-LTE controller walks to the
fixed point of ``n -> SE(n, jBar(n))``, never the fixed point itself. Pinned here:

(a) without `lambda_star` nothing changes: a field that carries no `Λ*` gives
    results bitwise identical to plain Λ-iteration, `acceleration="none"` is
    plain Λ-iteration even when `Λ*` is available, and `SphericalDisortSolver`
    (which returns no `Λ*`) runs under plain iteration;
(b) ALI and plain iteration reach the same populations, for two-level and
    seven-level water, under the local escape-probability and the spherical Λ
    solver, and both reach the analytic LTE and optically thin limits;
(c) at Q = 1e28 s^-1, ALI needs far fewer iterations under both solvers;
(d) the controller's contract around ALI (errors, the raw field in the
    solution, what `metadata` records) and the building blocks — `S` of the
    current populations, the effective field with its masks and clips,
    `A_ul (1 - Λ*)` — on hand-built inputs;
(e) the `jBar_eff` clip binds only at round-off under Local EP (Lee et al.
    2011 seven-level water at 3.5, 2.5 and 1.3 AU), because `Λ*` is formed
    from the same numbers as the trapped part of `jBar`.

No expected value comes from the ALI code. References are

* `plain_iteration` below, which re-implements the plain loop of `main`
  (RT solve -> SE solve -> accept -> residual) in this file, on a field stripped
  of `lambda_star`, and is run to a step of 1e-11;
* for the two-level local case, the fixed point found by bisection on the
  upper-level fraction in each cell, which uses no iteration scheme at all;
* the Boltzmann distribution (LTE) and one SE solve against the CMB (thin).

Numbers quoted in the comments were measured on `main` 43a4bd6 (Python 3.11,
numpy 2.4); the plain iteration on these grids has a spectral radius of
0.78-0.85 at Q = 1e28, so a run that stops at step `tol` is ~5.7 `tol` from its
fixed point (rho/(1-rho) tol), which is what the measured errors show.

Tests that need ``NonLTESolver(acceleration=...)`` skip until it exists.
"""

from __future__ import annotations

import functools
import importlib
import inspect

import numpy as np
import pytest

from ComaSpec.Core.BackgroundGas import BackgroundGas
from ComaSpec.Core.Coma import Coma
from ComaSpec.Core.ComaFactory import make_coma
from ComaSpec.Core.Nucleus import Nucleus
from ComaSpec.Populations.NonLTESolver import NonLTESolver
from ComaSpec.Populations.PopulationInitializer import (
    GroundStateInitializer,
    LTEInitializer,
)
from ComaSpec.Populations.StatisticalEquilibriumSolver import StatisticalEquilibriumSolver
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.ElectronProfile import ElectronProfile
from ComaSpec.Rates.ElectronCollision import ElectronCollision
from ComaSpec.Rates.MolecularCollision import MolecularCollision
from ComaSpec.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaSpec.Rates.SolarPumping import SolarPumping
from ComaSpec.Rates.SpontaneousEmission import SpontaneousEmission
from ComaSpec.Rates.StimulatedEmission import StimulatedEmission
from ComaSpec.Results.MeanRadiationField import MeanRadiationField
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, SphericalLambdaSolver
from ComaSpec.RTSolvers.RTSolver import planck
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Utils.Constants import c, h
from ComaSpec.Utils.Indices import IDEN, ITEL, ITEMP, IVEL
from ComaSpec.Utils.Validation import ValidationError

pytestmark = pytest.mark.integration

HAS_ACCELERATION = "acceleration" in inspect.signature(NonLTESolver.__init__).parameters
needs_ali = pytest.mark.skipif(
    not HAS_ACCELERATION,
    reason="NonLTESolver has no `acceleration` keyword yet (ALI core, branch feat/10-ali)",
)

T_CMB = 2.725
Q_THICK = 1.0e28
FLOOR_FRACTION = 1.0e-6          # the controller's default residual floor

# Reference: plain iteration stopped at a step of 1e-11. With rho <= 0.85 its
# distance to the fixed point is <= 5.7e-11; measured against a 1e-11 run, runs
# stopped at 1e-8 are 4.7e-8 to 5.0e-8 away, consistent with that factor.
REFERENCE_TOL, REFERENCE_MAX_ITER = 1.0e-11, 400
# ALI is run to a step of 1e-9; even a contraction factor as poor as 0.9 leaves
# it 9e-9 from its fixed point, so 1e-7 tests the fixed point (the plain
# iteration stopped at 1e-6 is 3e-6 to 5.5e-6 away, and a wrong fixed point
# is O(1) away) while leaving 10x headroom on the ALI convergence rate.
ALI_TOL, SAME_FIXED_POINT = 1.0e-9, 1.0e-7
# Iteration counts are compared at the controller's working tolerance.
COUNT_TOL = 1.0e-6


# --- models and comae ----------------------------------------------------------


def mechanisms(solar=False):
    """Radiative + collisional mechanisms; solar pumping only for seven levels,
    as in `examples/papers/Lee2011_67P/01_seven_level.ipynb`."""

    model = [SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
             MolecularCollision(), ElectronCollision()]
    return model + [SolarPumping()] if solar else model


def lee2011():
    return pytest.importorskip("examples.papers.Lee2011_67P.lee2011",
                               reason="examples/ is not importable from here")


@functools.lru_cache(maxsize=None)
def seven_level_water():
    return lee2011().seven_level_water()


def two_level_coma(molecule, *, production_rate, ncell):
    return make_coma(ncell=ncell, r_nucleus=1.6e3, r_outer=1.0e9,
                     production_rate=production_rate, heliocentric_distance=2.5,
                     nlevel=molecule.nlevel, molecule=molecule,
                     initializer=LTEInitializer())


def seven_level_coma(molecule, *, production_rate=None, ncell, r_h=1.3):
    """Lee et al. (2011) profiles at `r_h` [AU], nucleus and OPR = 3, with `ncell`
    cells in place of the paper's 200; `production_rate` replaces the paper's Q
    when given (the 1.3 AU tests use 1e28 instead of 1.5e28)."""

    L = lee2011()
    case = L.CASES[r_h]
    if production_rate is None:
        production_rate = case["Q"]
    return make_coma(
        ncell=ncell, r_nucleus=L.R_NUCLEUS, r_outer=L.R_OUTER,
        heliocentric_distance=r_h, nlevel=molecule.nlevel, molecule=molecule,
        velocity_profile=L.LeeVelocity(case["v0"], case["v_inf"]),
        temperature_profile=L.LeeTemperature(case["T0"], case["T_inf"], case["q"]),
        density_profile=DensityProfile(beta=L.BETA_1AU),
        electron_profile=ElectronProfile(t_emax=1.0e4),
        nucleus=Nucleus(radius=L.R_NUCLEUS, brightness_temperature=case["T_surf"]),
        initializer=LTEInitializer(),
        background=BackgroundGas(production_rate=production_rate,
                                 ortho_para_ratio=L.OPR),
    )


def dense_coma(molecule, *, n_tot=1.0e20, ncell=4, T=60.0):
    """Uniform, collision-dominated gas (the LTE test bed of `test_nonlte.py`),
    started from the ground state so the iteration has work to do."""

    xbound = np.geomspace(1.0e4, 1.0e5, ncell + 1)
    props = np.zeros((5, ncell))
    props[ITEMP] = T
    props[IDEN] = n_tot
    props[IVEL] = 800.0
    props[ITEL] = T
    coma = Coma(xcell=np.sqrt(xbound[:-1] * xbound[1:]), xbound=xbound, props=props,
                nlevel=molecule.nlevel, heliocentric_distance=2.5)
    GroundStateInitializer().apply(coma, molecule)
    return coma


def rt_solver(kind):
    # Spherical Λ at the resolution of `test_nonlte.py`: 8 cells cost 4-12 ms per solve.
    return {"local": LocalEscapeProbabilitySolver,
            "spherical": lambda: SphericalLambdaSolver(n_mu=4, n_freq=5)}[kind]()


#: (levels, solver) -> how to build the Q = 1e28 case.
THICK = {
    ("two", "local"): dict(ncell=20),
    ("two", "spherical"): dict(ncell=8),
    ("seven", "local"): dict(ncell=20),
    ("seven", "spherical"): dict(ncell=8),
}
CASE_IDS = [f"{levels}-level-{kind}" for levels, kind in THICK]


def thick_case(levels, kind, production_rate=Q_THICK):
    ncell = THICK[levels, kind]["ncell"]
    if levels == "two":
        molecule = Water()
        coma = two_level_coma(molecule, production_rate=production_rate, ncell=ncell)
        return molecule, coma, mechanisms()
    molecule = seven_level_water()
    coma = seven_level_coma(molecule, production_rate=production_rate, ncell=ncell)
    return molecule, coma, mechanisms(solar=True)


def controller(rt, model, *, acceleration=None, **kwargs):
    """A `NonLTESolver` that continues from the coma's populations; `acceleration`
    is passed only when given, so the same call works on `main`."""

    if acceleration is not None:
        kwargs["acceleration"] = acceleration
    return NonLTESolver(rt_solver=rt, mechanisms=model, initializer=None, **kwargs)


# --- the reference: plain Λ-iteration of `main`, re-implemented here ------------


def without_lambda_star(field):
    """The same field with `lambda_star` and `lambda_operator` removed."""

    return MeanRadiationField(
        field.jBar, jBar_external=field.jBar_external,
        escape_probability=field.escape_probability, inverted=field.inverted,
        metadata=field.metadata,
    )


class NoLambdaStar:
    """Wrap an RT solver so that its fields carry no `Λ*`."""

    def __init__(self, rt):
        self.rt = rt
        self.name = getattr(rt, "name", type(rt).__name__)

    def solve(self, coma, molecule):
        return without_lambda_star(self.rt.solve(coma, molecule))


def plain_iteration(rt, model, coma, molecule, *, tolerance, max_iter):
    """`main`'s loop: RT -> SE -> accept -> residual, step by step, in place.

    Returns ``(population, residual_history)``. The field handed to the SE
    solver carries no `Λ*`, so no mechanism can apply ALI to it.
    """

    se = StatisticalEquilibriumSolver(model)
    n_tot = coma.total_density
    active = coma.population_solve_mask
    floor = (FLOOR_FRACTION * n_tot)[:, None]
    history = []
    for _ in range(max_iter):
        previous = coma.population.copy()
        field = without_lambda_star(rt.solve(coma, molecule))
        population = se.solve(coma, molecule, field)
        frac = np.zeros_like(population)
        # Same bits as `safe_divide(..., fill=0, where=active)` in `NonLTESolver.accept()`:
        # the bitwise tests below rely on it, so they fail if `accept()` changes its arithmetic.
        np.divide(population, n_tot[:, None], out=frac, where=active[:, None])
        coma.frac[:] = frac
        coma.fraction_to_population()
        scale = np.maximum(coma.population, floor)
        solved = scale > 0.0
        history.append(float(np.max(
            np.abs(coma.population[solved] - previous[solved]) / scale[solved])))
        if history[-1] <= tolerance:
            break
    return coma.population.copy(), tuple(history)


@functools.lru_cache(maxsize=None)
def reference(levels, kind):
    """Plain iteration from LTE to a step of 1e-11 on the Q = 1e28 case."""

    molecule, coma, model = thick_case(levels, kind)
    population, history = plain_iteration(rt_solver(kind), model, coma, molecule,
                                          tolerance=REFERENCE_TOL,
                                          max_iter=REFERENCE_MAX_ITER)
    assert history[-1] <= REFERENCE_TOL, "the plain reference did not converge"
    return population, history, coma.total_density.copy()


def relative_error(population, expected, n_tot):
    """The controller's measure, ``max |n - n_ref| / max(n_ref, n_floor)``."""

    scale = np.maximum(expected, FLOOR_FRACTION * n_tot[:, None])
    return float(np.max(np.abs(population - expected) / scale))


def plain_count(history, tolerance=COUNT_TOL):
    """Iterations a plain run stopping at `tolerance` would take (same sequence)."""

    return 1 + int(np.argmax(np.asarray(history) <= tolerance))


# --- (a) no Λ*: bitwise plain iteration -----------------------------------------


@pytest.mark.parametrize("kind", ["local", "spherical"])
def test_field_without_lambda_star_is_bitwise_plain_iteration(kind):
    """With no `Λ*` there is nothing to accelerate: the default controller (and
    "auto", once it exists) must take exactly `main`'s steps, bit for bit."""

    molecule = Water()
    ncell = THICK["two", kind]["ncell"]
    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=ncell)
    expected, history = plain_iteration(rt_solver(kind), mechanisms(), coma, molecule,
                                        tolerance=COUNT_TOL, max_iter=200)

    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=ncell)
    solution = controller(NoLambdaStar(rt_solver(kind)), mechanisms(),
                          acceleration="auto" if HAS_ACCELERATION else None,
                          tolerance=COUNT_TOL, max_iter=200).solve(coma, molecule)

    assert solution.converged
    assert solution.residual_history == history
    assert np.array_equal(solution.population, expected)


def test_spontaneous_emission_without_lambda_star_is_the_einstein_a():
    molecule = seven_level_water()
    coma = seven_level_coma(molecule, production_rate=Q_THICK, ncell=6)
    field = without_lambda_star(LocalEscapeProbabilitySolver().solve(coma, molecule))
    rates = SpontaneousEmission().evaluate(coma=coma, molecule=molecule,
                                           radiation_field=field)
    for line in molecule.transitions:
        assert np.all(rates[:, line.level_upper, line.level_lower] == line.A_ul)
        assert np.all(rates[:, line.level_lower, line.level_upper] == 0.0)


@needs_ali
@pytest.mark.parametrize("kind", ["local", "spherical"])
def test_acceleration_none_is_bitwise_plain_iteration(kind):
    """`"none"` ignores a `Λ*` that is there, and the raw field is returned."""

    molecule = Water()
    ncell = THICK["two", kind]["ncell"]
    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=ncell)
    expected, history = plain_iteration(rt_solver(kind), mechanisms(), coma, molecule,
                                        tolerance=COUNT_TOL, max_iter=200)

    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=ncell)
    solution = controller(rt_solver(kind), mechanisms(), acceleration="none",
                          tolerance=COUNT_TOL, max_iter=200).solve(coma, molecule)

    assert solution.residual_history == history
    assert np.array_equal(solution.population, expected)
    assert solution.metadata["acceleration"] == "none"
    assert solution.radiation_field.lambda_star is not None
    # No effective field is formed, so nothing can be clipped (zero or absent).
    assert solution.metadata.get("ali_clipped", 0) == 0
    assert solution.metadata.get("ali_clip_depth", 0.0) == 0.0


def test_disort_solver_runs_under_plain_iteration():
    """`SphericalDisortSolver` returns no `Λ*`, so even at Q = 1e28 (where ALI
    would change every step) the controller's default — and "auto" — is plain
    iteration, bit for bit. DISORT is deterministic here: two runs on `main`
    agree bitwise. Six cells and 2 x 3 rays cost 0.8 s per run (108 iterations
    to 1e-8; 1e-6 stops earlier)."""

    pytest.importorskip("pydisort")
    from ComaSpec.RTSolvers.SphericalDisortSolver import SphericalDisortSolver

    molecule = Water()

    def disort():
        return SphericalDisortSolver(n_mu=2, n_freq=3)

    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=6)
    expected, history = plain_iteration(disort(), mechanisms(), coma, molecule,
                                        tolerance=COUNT_TOL, max_iter=300)

    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=6)
    solution = controller(disort(), mechanisms(),
                          acceleration="auto" if HAS_ACCELERATION else None,
                          tolerance=COUNT_TOL, max_iter=300).solve(coma, molecule)

    assert solution.converged
    assert solution.radiation_field.lambda_star is None
    assert solution.residual_history == history
    assert np.array_equal(solution.population, expected)
    assert solution.metadata["acceleration"] == "none"


# --- (b) the same fixed point ----------------------------------------------------


def bisection_fixed_point(molecule, coma, model, *, steps=60):
    """Upper-level fraction at the two-level fixed point, by bisection per cell.

    The local solver couples a cell only to itself (no nucleus here), so
    ``g(x) = x_SE(x) - x`` is a scalar function per cell with ``g(0) > 0`` and
    ``g(1) < 0``. Sixty halvings reach 1e-18 in `x`: no iteration scheme, ALI or
    plain, is involved. 0.03 s on 20 cells.
    """

    rt = LocalEscapeProbabilitySolver()
    se = StatisticalEquilibriumSolver(model)
    n_tot = coma.total_density
    lo, hi = np.zeros(coma.ncell), np.ones(coma.ncell)
    for _ in range(steps):
        x = 0.5 * (lo + hi)
        coma.frac[:, 0], coma.frac[:, 1] = 1.0 - x, x
        coma.fraction_to_population()
        g = se.solve(coma, molecule, rt.solve(coma, molecule))[:, 1] / n_tot - x
        lo, hi = np.where(g > 0.0, x, lo), np.where(g > 0.0, hi, x)
    x = 0.5 * (lo + hi)
    return np.stack([1.0 - x, x], axis=1) * n_tot[:, None]


@pytest.mark.parametrize("method", ["plain", pytest.param("ali", marks=needs_ali)])
def test_two_level_local_fixed_point_matches_bisection(method):
    """Measured on `main`: the plain reference is 5.5e-11 from the bisection root
    (bound 5.7e-11), the plain run stopped at 1e-6 is 5.5e-6 away. ALI must land
    within `SAME_FIXED_POINT` of the root; the reference within 1e-9 (18x)."""

    molecule = Water()
    coma = two_level_coma(molecule, production_rate=Q_THICK,
                          ncell=THICK["two", "local"]["ncell"])
    root = bisection_fixed_point(molecule, coma, mechanisms())

    if method == "plain":
        population, _, n_tot = reference("two", "local")
        assert relative_error(population, root, n_tot) <= 1.0e-9
        return

    coma = two_level_coma(molecule, production_rate=Q_THICK,
                          ncell=THICK["two", "local"]["ncell"])
    solution = controller(LocalEscapeProbabilitySolver(), mechanisms(),
                          acceleration="ali", tolerance=ALI_TOL,
                          max_iter=200).solve(coma, molecule)
    assert solution.converged
    assert solution.metadata["acceleration"] == "ali"
    assert relative_error(solution.population, root, coma.total_density) <= SAME_FIXED_POINT


@needs_ali
@pytest.mark.parametrize("acceleration", ["ali", "auto"])
@pytest.mark.parametrize("levels, kind", list(THICK), ids=CASE_IDS)
def test_ali_reaches_the_plain_fixed_point(levels, kind, acceleration):
    """Both solvers return `Λ*`, so "auto" is ALI here. The seven-level local
    case has inverted cells in 3_1_2-2_2_1 (cells 11-19 of 20) — the maser mask —
    and thick cells with Λ* up to 0.9996, where ``jBar - Λ* S`` cancels."""

    expected, _, n_tot = reference(levels, kind)
    molecule, coma, model = thick_case(levels, kind)
    solution = controller(rt_solver(kind), model, acceleration=acceleration,
                          tolerance=ALI_TOL, max_iter=200).solve(coma, molecule)

    assert solution.converged, solution.residual_history[-5:]
    assert solution.metadata["acceleration"] == "ali"
    assert np.all(np.isfinite(solution.population))
    assert relative_error(solution.population, expected, n_tot) <= SAME_FIXED_POINT


LIMIT_CASES = [(levels, kind, method) for levels in ("two", "seven")
               for kind in ("local", "spherical")
               for method in ("plain", "ali")]


def limit_params():
    return [pytest.param(*case, marks=needs_ali) if case[2] == "ali" else case
            for case in LIMIT_CASES]


def limit_molecule(levels):
    return Water() if levels == "two" else seven_level_water()


def run_limit(coma, molecule, kind, method):
    if method == "plain":
        population, history = plain_iteration(rt_solver(kind), mechanisms(), coma,
                                              molecule, tolerance=1.0e-10, max_iter=100)
        assert history[-1] <= 1.0e-10
        return population
    solution = controller(rt_solver(kind), mechanisms(), acceleration="ali",
                          tolerance=1.0e-10, max_iter=100).solve(coma, molecule)
    assert solution.converged
    return solution.population


@pytest.mark.parametrize("levels, kind, method", limit_params())
def test_collision_dominated_gas_reaches_lte(levels, kind, method):
    """n_tot = 1e20 m^-3, T = 60 K, no solar pumping: Λ* -> 1 and S -> B_nu(T).
    Measured on `main`, plain iteration is 1.1e-12 (seven levels) and 1.4e-15
    (two levels) from Boltzmann in 3 iterations; 1e-9 leaves 900x headroom while
    still failing any scheme that stops on a small step (start: ground state)."""

    molecule = limit_molecule(levels)
    coma = dense_coma(molecule)
    population = run_limit(coma, molecule, kind, method)

    weights = molecule.degeneracies * np.exp(-molecule.energies / (1.380649e-23 * 60.0))
    expected = (weights / weights.sum())[None, :] * coma.total_density[:, None]
    assert relative_error(population, expected, coma.total_density) <= 1.0e-9


@pytest.mark.parametrize("levels, kind, method", limit_params())
def test_thin_coma_reaches_the_single_se_solve(levels, kind, method):
    """Q = 1e16: <beta> >= 0.99998, so jBar = B_nu(T_CMB) and one SE solve against
    it is the answer. Measured on `main`, plain iteration is 1.0e-5 (two
    levels) / 1.6e-5 (seven levels) from it under the local solver and 4.6e-7 /
    7.3e-7 under spherical Λ — the residual trapping, not an iteration error;
    1e-4 is the bound `test_nonlte.py` uses for the same comparison."""

    molecule = limit_molecule(levels)
    ncell = {"local": 12, "spherical": 8}[kind]
    coma = two_level_coma(molecule, production_rate=1.0e16, ncell=ncell)
    nu = np.array([line.nu_ul for line in molecule.transitions])
    cmb = MeanRadiationField(np.broadcast_to(planck(nu, T_CMB), (ncell, nu.size)).copy())
    expected = StatisticalEquilibriumSolver(mechanisms()).solve(coma, molecule, cmb)

    population = run_limit(coma, molecule, kind, method)
    assert relative_error(population, expected, coma.total_density) <= 1.0e-4


# --- (c) far fewer iterations at Q = 1e28 ---------------------------------------


@pytest.mark.parametrize("levels, kind", list(THICK), ids=CASE_IDS)
def test_plain_iteration_is_slow_at_q1e28(levels, kind):
    """The premise of (c), on `main`: to a step of 1e-6 plain iteration takes
    71 / 66 (two-level local / spherical) and 71 / 53 (seven-level) iterations;
    40 marks the case as genuinely thick (rho >= 0.78)."""

    _, history, _ = reference(levels, kind)
    assert plain_count(history) >= 40


@needs_ali
@pytest.mark.parametrize("levels, kind", list(THICK), ids=CASE_IDS)
def test_ali_needs_far_fewer_iterations_at_q1e28(levels, kind):
    """ALI to the same step of 1e-6 must take at most a third of the plain count
    (<= 17-23 here). A stand-alone R&H91 prototype written for this test (not
    the lane-1 code, and not in the repository) took 9 / 9 / 10 / 10."""

    _, history, _ = reference(levels, kind)
    molecule, coma, model = thick_case(levels, kind)
    solution = controller(rt_solver(kind), model, acceleration="ali",
                          tolerance=COUNT_TOL, max_iter=200).solve(coma, molecule)

    assert solution.converged
    assert solution.n_iter <= plain_count(history) // 3


# --- (d) the contract around ALI, on hand-built inputs ---------------------------
#
# Every expected value below is written down by hand or is a physical identity
# (S = B_nu(T) in LTE). The building blocks are tested only if lane 1 provides
# them under these names; otherwise the test skips with the reason.

rt_module = importlib.import_module("ComaSpec.RTSolvers.RTSolver")
HAS_SOURCE_FUNCTION = hasattr(rt_module, "source_function")
HAS_ACCELERATED = hasattr(MeanRadiationField, "accelerated")
HAS_ALI_FIELD = "ali_lambda_star" in inspect.signature(MeanRadiationField.__init__).parameters


class Recording:
    """Pass an RT solver through, keeping the last field it returned."""

    def __init__(self, rt):
        self.rt, self.name, self.last = rt, getattr(rt, "name", type(rt).__name__), None

    def solve(self, coma, molecule):
        self.last = self.rt.solve(coma, molecule)
        return self.last


@needs_ali
def test_ali_without_lambda_star_is_an_error():
    """`"ali"` cannot be honoured by a field with no `Λ*`: the package's
    `ValidationError` (agreed in the thread; it subclasses `ValueError`)."""

    molecule = Water()
    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=6)
    with pytest.raises(ValidationError, match="lambda_star"):
        controller(NoLambdaStar(LocalEscapeProbabilitySolver()), mechanisms(),
                   acceleration="ali", max_iter=3).solve(coma, molecule)


@needs_ali
@pytest.mark.parametrize("value", ["ALI", "fast", "", None])
def test_unknown_acceleration_is_an_error(value):
    molecule = Water()
    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=6)
    with pytest.raises(ValueError, match="acceleration"):
        NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(), mechanisms=mechanisms(),
                     acceleration=value, max_iter=3).solve(coma, molecule)


@needs_ali
@pytest.mark.parametrize("kind", ["local", "spherical"])
def test_solution_keeps_the_raw_field(kind):
    """The solution stores what the RT solver returned in the last step, not the
    effective field `jBar - Λ* S` that only the SE solve sees."""

    molecule = Water()
    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=THICK["two", kind]["ncell"])
    rt = Recording(rt_solver(kind))
    solution = controller(rt, mechanisms(), acceleration="ali", tolerance=COUNT_TOL,
                          max_iter=50).solve(coma, molecule)

    assert solution.metadata["acceleration"] == "ali"
    assert np.array_equal(solution.jBar, rt.last.jBar)
    assert np.array_equal(solution.radiation_field.lambda_star, rt.last.lambda_star)


def lte_coma_with_edge_cells(molecule, T=60.0):
    """Five cells in LTE at `T`; cell 1 has every molecule in the second level
    (inverting the lines whose upper level it is), cell 3 has no gas."""

    coma = dense_coma(molecule, ncell=5, T=T)
    LTEInitializer().apply(coma, molecule)
    coma.frac[1] = 0.0
    coma.frac[1, 1] = 1.0
    coma.props[IDEN, 3] = 0.0
    coma.frac[3] = 0.0
    coma.fraction_to_population()
    return coma


@pytest.mark.skipif(not HAS_SOURCE_FUNCTION, reason="RTSolver.source_function not provided")
@pytest.mark.parametrize("levels", ["two", "seven"])
def test_source_function_is_planck_in_lte_and_zero_where_undefined(levels):
    """Where the opacity is positive, S is the two-level identity
    ``S = (2 h nu^3/c^2) / (n_l g_u / (n_u g_l) - 1)`` of the populations (measured
    to 4.4e-16, so 1e-12). In the LTE cells that is B_nu(60 K): to 4.4e-16 for
    the two-level molecule, to 4.7e-7 for seven levels because LAMDA's level
    energies and line frequencies differ by up to 1.4e-7 relative (bound 2e-6).
    Elsewhere `defined` follows the sign of ``n_l g_u/g_l - n_u``, S = 0 where it
    is false, and nothing overflows or divides by zero on the way."""

    molecule = limit_molecule(levels)
    coma = lte_coma_with_edge_cells(molecule)
    with np.errstate(all="raise"):
        S, defined = rt_module.source_function(coma, molecule)

    n = coma.population
    nu = np.array([line.nu_ul for line in molecule.transitions])
    for t, line in enumerate(molecule.transitions):
        n_l, n_u = n[:, line.level_lower], n[:, line.level_upper]
        positive = n_l * line.g_upper / line.g_lower - n_u > 0.0
        assert np.array_equal(defined[:, t], positive)
        assert np.all(S[~positive, t] == 0.0)
        assert np.all(np.isfinite(S[:, t]))
        emitting = positive & (n_u > 0.0)
        ratio = n_l[emitting] * line.g_upper / (n_u[emitting] * line.g_lower)
        expected = 2.0 * h * line.nu_ul**3 / c**2 / (ratio - 1.0)
        assert np.allclose(S[emitting, t], expected, rtol=1.0e-12, atol=0.0)
    lte = [0, 2, 4]
    rtol = 1.0e-12 if levels == "two" else 2.0e-6
    assert np.allclose(S[lte], planck(nu, 60.0)[None, :], rtol=rtol, atol=0.0)
    assert not defined[3].any()
    assert not defined[1, 0]                     # the line whose upper level is filled


@pytest.mark.skipif(not (HAS_ACCELERATED and HAS_ALI_FIELD),
                    reason="MeanRadiationField.accelerated / ali_lambda_star not provided")
def test_effective_field_masks_lambda_star_where_s_is_undefined():
    """Hand-built 3 x 2 field with Λ* in [0, 1) and jBar > Λ* S everywhere, so
    neither clip is involved: where S is defined, jBar_eff = jBar - Λ* S and the
    Λ* used is the input; where it is not, the step is plain (Λ* = 0, jBar)."""

    jBar = np.array([[4.0, 3.0], [2.0, 5.0], [6.0, 1.0]])
    lam = np.array([[0.5, 0.25], [0.75, 0.0], [0.9, 0.5]])
    S = np.array([[2.0, 4.0], [0.0, 3.0], [5.0, 0.0]])
    defined = np.array([[True, True], [False, True], [True, False]])
    field = MeanRadiationField(jBar, lambda_star=lam)

    effective = field.accelerated(S, defined)
    expected_lam = np.where(defined, lam, 0.0)
    assert np.array_equal(effective.ali_lambda_star, expected_lam)
    assert np.allclose(effective.jBar, [[3.0, 2.0], [2.0, 5.0], [1.5, 1.0]],
                       rtol=1.0e-15, atol=0.0)
    assert np.array_equal(field.jBar, jBar)               # the raw field is untouched


@pytest.mark.skipif(not HAS_ALI_FIELD, reason="MeanRadiationField(ali_lambda_star=...) not provided")
def test_spontaneous_emission_reads_the_effective_lambda_star():
    """A_ul (1 - Λ*) per cell and line: Λ* = 0.25 gives 0.75 A_ul, Λ* = 0 gives A_ul."""

    molecule = Water()
    coma = dense_coma(molecule, ncell=3)
    lam = np.array([[0.25], [0.0], [0.9]])
    field = MeanRadiationField(np.zeros((3, 1)), ali_lambda_star=lam)
    rates = SpontaneousEmission().evaluate(coma=coma, molecule=molecule, radiation_field=field)

    line = molecule.transitions[0]
    assert np.allclose(rates[:, line.level_upper, line.level_lower],
                       line.A_ul * np.array([0.75, 1.0, 0.1]), rtol=1.0e-15, atol=0.0)
    assert np.all(rates[:, line.level_lower, line.level_upper] == 0.0)


@needs_ali
@pytest.mark.parametrize("requested, rt_kind, applied", [
    ("auto", "local", "ali"), ("ali", "local", "ali"), ("none", "local", "none"),
    ("auto", "stripped", "none"), ("none", "stripped", "none"),
])
def test_metadata_records_requested_and_applied_mode(requested, rt_kind, applied):
    """`acceleration_requested` is what the caller asked for; `acceleration` is
    what was done with the fields (ALI needs `Λ*`)."""

    molecule = Water()
    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=6)
    rt = LocalEscapeProbabilitySolver()
    if rt_kind == "stripped":
        rt = NoLambdaStar(rt)
    solution = controller(rt, mechanisms(), acceleration=requested,
                          tolerance=COUNT_TOL, max_iter=5).solve(coma, molecule)
    assert solution.metadata["acceleration_requested"] == requested
    assert solution.metadata["acceleration"] == applied


@needs_ali
def test_ali_with_disort_fails_before_touching_the_coma():
    """DISORT returns no `Λ*`, so `"ali"` must fail before the initializer
    rewrites the populations (here: an LTE coma and a ground-state initializer)."""

    pytest.importorskip("pydisort")
    from ComaSpec.RTSolvers.SphericalDisortSolver import SphericalDisortSolver

    molecule = Water()
    coma = two_level_coma(molecule, production_rate=Q_THICK, ncell=6)
    frac, population = coma.frac.copy(), coma.population.copy()
    solver = NonLTESolver(rt_solver=SphericalDisortSolver(n_mu=2, n_freq=3),
                          mechanisms=mechanisms(), initializer=GroundStateInitializer(),
                          acceleration="ali", max_iter=3)
    with pytest.raises(ValidationError, match="lambda_star"):
        solver.solve(coma, molecule)
    assert np.array_equal(coma.frac, frac)
    assert np.array_equal(coma.population, population)


@pytest.mark.skipif(not HAS_ACCELERATED, reason="MeanRadiationField.accelerated not provided")
def test_effective_field_rejects_bad_input_with_validation_error():
    jBar = np.ones((2, 1))
    S, defined = np.ones((2, 1)), np.ones((2, 1), dtype=bool)
    with pytest.raises(ValidationError, match="lambda_star"):
        MeanRadiationField(jBar).accelerated(S, defined)
    with pytest.raises(ValidationError, match="shape"):
        MeanRadiationField(jBar, lambda_star=np.zeros((2, 1))).accelerated(
            np.ones((3, 1)), np.ones((3, 1), dtype=bool))


@pytest.mark.skipif(not (HAS_ACCELERATED and HAS_ALI_FIELD),
                    reason="MeanRadiationField.accelerated / ali_lambda_star not provided")
def test_effective_field_clips_and_reports_the_clip():
    """Hand-built: Λ* = -0.2 and 1.3 are clipped to [0, 1]; an entry with
    jBar = 1 < Λ* S = 0.5 x 4 = 2 gives jBar_eff = 0, one clipped entry, and a
    depth of (2 - 1) / max(1, 2) = 0.5 (the definition recorded in
    `accelerated`); jBar_eff >= 0 everywhere."""

    jBar = np.array([[1.0, 5.0], [3.0, 2.0]])
    lam = np.array([[0.5, -0.2], [1.3, 0.25]])
    S = np.array([[4.0, 1.0], [1.0, 4.0]])
    effective = MeanRadiationField(jBar, lambda_star=lam).accelerated(
        S, np.ones((2, 2), dtype=bool))

    assert np.array_equal(effective.ali_lambda_star, [[0.5, 0.0], [1.0, 0.25]])
    assert np.allclose(effective.jBar, [[0.0, 5.0], [2.0, 1.0]], rtol=1.0e-15, atol=0.0)
    assert np.all(effective.jBar >= 0.0)
    assert effective.metadata["ali_clipped"] == 1
    assert effective.metadata["ali_clip_depth"] == pytest.approx(0.5, rel=1.0e-15)


# --- (e) the clip binds only at round-off under Local EP ------------------------

#: Round-off bound on the clip depth (relative to max(jBar, Λ* S)). Measured at
#: 71f8636a on 20 cells, ALI to 1e-12: 0 / 0 / 4.4e-16 (3.5 / 2.5 / 1.3 AU; the
#: clip binds in 0 / 0 / 92 entries over the run). With the earlier
#: ``Λ* = 1 - <beta>`` the depth was 0 / 1.5e-10 / 9.4e-10, so 1e-12 separates
#: round-off from a Λ* that does not match the trapped term by >100x each way.
CLIP_DEPTH_ROUNDOFF = 1.0e-12


@needs_ali
def test_local_lambda_star_matches_the_trapped_term():
    """Λ* S must be exactly the trapped part of jBar: under Local EP
    ``jBar = Λ* S + <beta> J_ext + nucleus term`` wherever S is defined. Measured
    3.8e-16 of jBar (round-off; bound 1e-13). Λ* equals ``1 - <beta>`` only to
    round-off: 3.2e-14 measured over Q = 1e16..1e30, bound 1e-12."""

    molecule = seven_level_water()
    coma = seven_level_coma(molecule, production_rate=Q_THICK, ncell=20)
    field = LocalEscapeProbabilitySolver().solve(coma, molecule)
    S, defined = rt_module.source_function(coma, molecule)

    nucleus = field.metadata.get("nucleus_term")
    rest = (field.jBar - field.lambda_star * S
            - field.escape_probability * field.jBar_external
            - (0.0 if nucleus is None else nucleus))
    assert np.max(np.where(defined, np.abs(rest) / field.jBar, 0.0)) <= 1.0e-13
    assert np.max(np.abs(field.lambda_star - (1.0 - field.escape_probability))) <= 1.0e-12


@functools.lru_cache(maxsize=None)
def lee_plain_reference(r_h):
    molecule = seven_level_water()
    coma = seven_level_coma(molecule, ncell=20, r_h=r_h)
    population, history = plain_iteration(LocalEscapeProbabilitySolver(),
                                          mechanisms(solar=True), coma, molecule,
                                          tolerance=1.0e-12, max_iter=400)
    assert history[-1] <= 1.0e-12
    return population, coma.total_density.copy()


@needs_ali
@pytest.mark.parametrize("r_h", [3.5, 2.5, 1.3])
def test_clip_binds_only_at_roundoff_under_local_ep(r_h):
    """Lee et al. (2011) seven-level water at its own Q, 20 cells, Local EP.
    Plain (to 1e-12, 30 / 94 / 177 iterations) and ALI (to 1e-12, 12 / 12 / 19)
    measured 2.6e-13 / 3.0e-12 / 9.5e-12 apart; bound 1e-10."""

    expected, n_tot = lee_plain_reference(r_h)
    molecule = seven_level_water()
    coma = seven_level_coma(molecule, ncell=20, r_h=r_h)
    solution = controller(LocalEscapeProbabilitySolver(), mechanisms(solar=True),
                          acceleration="ali", tolerance=1.0e-12,
                          max_iter=100).solve(coma, molecule)

    assert solution.converged
    assert solution.metadata["ali_clip_depth"] <= CLIP_DEPTH_ROUNDOFF
    assert relative_error(solution.population, expected, n_tot) <= 1.0e-10
