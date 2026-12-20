"""Integration tests for the non-LTE iteration (tasks 10.1-10.3).

Pinned here: the loop converges and reports what it did, the converged state is
a genuine fixed point of ``n -> SE(n, jBar(n))``, the iteration cap is reported
rather than raised, every accepted update preserves the coma's invariants (and
leaves the gas profiles alone), the local escape-probability solver and the
spherical Λ solver are interchangeable without touching the controller, and the
answer does not depend on the initialization or on under-relaxation.
"""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core.Coma import Coma
from ComaSpec.Core.ComaFactory import make_coma
from ComaSpec.Populations.NonLTESolver import NonLTESolver
from ComaSpec.Populations.PopulationInitializer import (
    GroundStateInitializer,
    LTEInitializer,
)
from ComaSpec.Populations.StatisticalEquilibriumSolver import StatisticalEquilibriumSolver
from ComaSpec.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaSpec.Rates.SpontaneousEmission import SpontaneousEmission
from ComaSpec.Rates.StimulatedEmission import StimulatedEmission
from ComaSpec.Rates.ElectronCollision import ElectronCollision
from ComaSpec.Rates.MolecularCollision import MolecularCollision
from ComaSpec.Results.MeanRadiationField import MeanRadiationField
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, SphericalLambdaSolver
from ComaSpec.RTSolvers.RTSolver import planck
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL
from ComaSpec.Utils.Validation import ValidationError

T_CMB = 2.725


def model():
    """The radiative + collisional mechanism list; no solar pumping, so the only
    radiation the populations see is the one the RT solver computes."""

    return [
        SpontaneousEmission(),
        StimulatedEmission(),
        RadiativeAbsorption(),
        MolecularCollision(),
        ElectronCollision(),
    ]


def outflow_coma(molecule, *, production_rate, ncell=16, initializer=None):
    return make_coma(
        ncell=ncell, r_nucleus=1.6e3, r_outer=1.0e9,
        production_rate=production_rate, heliocentric_distance=2.5,
        nlevel=molecule.nlevel, molecule=molecule,
        initializer=LTEInitializer() if initializer is None else initializer,
    )


def dense_coma(molecule, *, n_tot=1.0e18, ncell=4, T=60.0):
    """Uniform, collision-dominated gas: the LTE test bed."""

    xbound = np.geomspace(1.0e4, 1.0e5, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])
    props = np.zeros((5, ncell))
    props[ITEMP] = T
    props[IDEN] = n_tot
    props[IVEL] = 800.0
    props[IELE] = 0.0
    props[ITEL] = T
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=molecule.nlevel,
                heliocentric_distance=2.5)
    LTEInitializer().apply(coma, molecule)
    return coma


def external_field(coma, molecule, temperature=T_CMB):
    """A prescribed `jBar = B_nu(T_bg)`: the exact field in the thin limit."""

    nu = np.array([line.nu_ul for line in molecule.transitions])
    jbar = planck(nu, temperature)
    return MeanRadiationField(np.broadcast_to(jbar, (coma.ncell, nu.size)).copy())


def boltzmann_fraction(molecule, temperature):
    g = molecule.degeneracies
    weights = g * np.exp(-molecule.energies / (1.380649e-23 * temperature))
    return weights / weights.sum()


# --- convergence ---------------------------------------------------------------


def test_thin_coma_converges_to_the_single_se_solve():
    """Where the line is thin, `jBar` does not depend on the populations, so one
    statistical-equilibrium solve against the external field is already the
    answer and the loop must find exactly that."""

    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e16)
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                          mechanisms=model(), tolerance=1.0e-8, max_iter=20)
    solution = solver.solve(coma, molecule)

    reference = StatisticalEquilibriumSolver(model()).solve(
        coma, molecule, external_field(coma, molecule)
    )
    assert solution.converged
    assert solution.n_iter <= 5                      # thin: the first field is already right
    assert np.allclose(solution.coma.frac, reference / coma.total_density[:, None],
                       rtol=1.0e-4, atol=1.0e-8)
    assert np.all(solution.radiation_field.escape_probability > 0.999)


def test_converged_state_is_a_fixed_point():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e28, ncell=20)
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                          mechanisms=model(), tolerance=1.0e-6, max_iter=200)
    solution = solver.solve(coma, molecule)
    assert solution.converged, solution.residual_history[-5:]

    before = coma.population.copy()
    _, residual = solver.step(coma, molecule)
    assert residual <= solver.tolerance
    assert np.allclose(coma.population, before, rtol=1.0e-5, atol=0.0)


def test_residual_history_decreases_towards_the_fixed_point():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e28, ncell=20,
                        initializer=GroundStateInitializer())
    solution = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                            mechanisms=model(), tolerance=1.0e-6,
                            max_iter=200).solve(coma, molecule)
    history = np.array(solution.residual_history)
    assert history.size == solution.n_iter
    assert np.all(np.isfinite(history))
    assert history[-1] == pytest.approx(solution.residual)
    assert history[-1] < history[0]


def test_iteration_cap_is_reported_not_raised():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e28,
                        initializer=GroundStateInitializer())
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                          mechanisms=model(), tolerance=1.0e-14, max_iter=3)
    solution = solver.solve(coma, molecule)

    assert not solution.converged
    assert solution.n_iter == 3 and len(solution.residual_history) == 3
    assert np.isfinite(solution.residual) and solution.residual > solver.tolerance
    assert np.all(np.isfinite(coma.population))          # last state is returned, not garbage
    with pytest.raises(ValidationError, match="did not converge"):
        solution.raise_if_not_converged()


# --- invariants ----------------------------------------------------------------


def test_every_update_preserves_the_coma_invariants():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e28,
                        initializer=GroundStateInitializer())
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                          mechanisms=model(), tolerance=1.0e-6, max_iter=5)
    n_tot = coma.total_density.copy()
    props = coma.props.copy()

    for _ in range(5):
        solver.step(coma, molecule)
        assert np.all(np.isfinite(coma.population))
        assert np.all(coma.population >= 0.0)
        assert np.allclose(coma.population.sum(axis=1), n_tot, rtol=1.0e-12, atol=0.0)
        assert np.allclose(coma.frac.sum(axis=1), 1.0, rtol=1.0e-12, atol=1.0e-12)
        coma.validate()

    # Excitation only: the gas profiles the controller was handed never move.
    assert np.array_equal(coma.props, props)


def test_empty_cells_stay_empty():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e26)
    coma.props[IDEN, -1] = 0.0
    coma.props[IELE, -1] = 0.0
    coma.frac[-1] = 0.0
    coma.fraction_to_population()

    solution = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                            mechanisms=model(), initializer=None,
                            tolerance=1.0e-6, max_iter=50).solve(coma, molecule)
    assert solution.converged
    assert np.all(coma.population[-1] == 0.0)
    assert np.all(coma.frac[-1] == 0.0)


def test_accept_refuses_an_update_that_breaks_the_total_density():
    molecule = Water()
    coma = dense_coma(molecule)
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(), mechanisms=model())
    with pytest.raises(ValidationError, match="total density"):
        solver.accept(coma, 0.5 * coma.population)
    with pytest.raises(ValidationError, match="negative"):
        solver.accept(coma, -coma.population)


# --- the controller is independent of the transfer model and the start ---------


def test_local_and_spherical_solvers_are_interchangeable_in_the_thin_limit():
    molecule = Water()
    shared = dict(mechanisms=model(), tolerance=1.0e-8, max_iter=30)
    fracs = []
    for rt_solver in (LocalEscapeProbabilitySolver(),
                      SphericalLambdaSolver(n_mu=4, n_freq=5)):
        coma = outflow_coma(molecule, production_rate=1.0e16, ncell=12)
        solution = NonLTESolver(rt_solver=rt_solver, **shared).solve(coma, molecule)
        assert solution.converged
        fracs.append(solution.coma.frac.copy())

    assert np.allclose(fracs[0], fracs[1], rtol=1.0e-3, atol=1.0e-8)


def test_fixed_point_is_independent_of_the_initialization():
    molecule = Water()
    fracs = []
    for initializer in (LTEInitializer(), GroundStateInitializer()):
        coma = outflow_coma(molecule, production_rate=1.0e28, ncell=20)
        solution = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                                mechanisms=model(), initializer=initializer,
                                tolerance=1.0e-7, max_iter=300).solve(coma, molecule)
        assert solution.converged
        fracs.append(solution.coma.frac.copy())

    assert np.allclose(fracs[0], fracs[1], rtol=1.0e-4, atol=1.0e-10)


def test_under_relaxation_reaches_the_same_fixed_point():
    molecule = Water()
    results = {}
    for relaxation in (1.0, 0.4):
        coma = outflow_coma(molecule, production_rate=1.0e28, ncell=20,
                            initializer=GroundStateInitializer())
        results[relaxation] = NonLTESolver(
            rt_solver=LocalEscapeProbabilitySolver(), mechanisms=model(),
            tolerance=1.0e-7, max_iter=400, relaxation=relaxation,
        ).solve(coma, molecule)
        assert results[relaxation].converged

    assert np.allclose(results[1.0].coma.frac, results[0.4].coma.frac,
                       rtol=1.0e-4, atol=1.0e-10)
    assert results[0.4].n_iter > results[1.0].n_iter      # the price of stability


def test_continuing_from_a_converged_state_stops_immediately():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e27, ncell=12)
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                          mechanisms=model(), tolerance=1.0e-8, max_iter=200)
    solver.solve(coma, molecule)

    # initializer=None continues from whatever the coma already holds.
    again = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                         mechanisms=model(), initializer=None,
                         tolerance=1.0e-8, max_iter=200).solve(coma, molecule)
    assert again.converged and again.n_iter == 1


# --- physics checks on the loop ------------------------------------------------


def test_collision_dominated_coma_relaxes_to_lte():
    molecule = Water()
    coma = dense_coma(molecule, n_tot=1.0e20, T=60.0)
    solution = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                            mechanisms=model(), initializer=GroundStateInitializer(),
                            tolerance=1.0e-8, max_iter=100).solve(coma, molecule)
    assert solution.converged
    expected = boltzmann_fraction(molecule, 60.0)
    assert np.allclose(solution.coma.frac, expected[None, :], rtol=1.0e-3, atol=1.0e-6)


def test_solution_reports_the_model_it_ran():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e26, ncell=8)
    solution = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                            mechanisms=model(), tolerance=1.0e-6,
                            max_iter=50).solve(coma, molecule)
    assert solution.metadata["rt_solver"] == "LocalEscapeProbabilitySolver"
    assert solution.metadata["acceleration"] == "ali"     # "auto" with a lambda_star field
    assert solution.metadata["mechanisms"][0] == "SpontaneousEmission"
    assert solution.jBar.shape == (coma.ncell, molecule.ntransition)
    assert solution.population.shape == (coma.ncell, molecule.nlevel)
    assert "converged" in repr(solution)


# --- configuration -------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(tolerance=0.0), "tolerance"),
        (dict(max_iter=0), "max_iter"),
        (dict(relaxation=0.0), "relaxation"),
        (dict(relaxation=1.5), "relaxation"),
        (dict(floor_fraction=-1.0), "floor_fraction"),
        (dict(floor_fraction=0.0), "residual floor"),
        (dict(density_floor=-1.0), "density_floor"),
    ],
)
def test_rejects_impossible_settings(kwargs, match):
    with pytest.raises(ValidationError, match=match):
        NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(),
                     mechanisms=model(), **kwargs)


def test_rejects_a_non_solver_and_a_level_mismatch():
    with pytest.raises(ValidationError, match="rt_solver"):
        NonLTESolver(rt_solver=object(), mechanisms=model())

    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e26, ncell=6)
    three_level = Coma(xcell=coma.xcell, xbound=coma.xbound, props=coma.props, nlevel=3)
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(), mechanisms=model())
    with pytest.raises(ValidationError, match="nlevel"):
        solver.solve(three_level, molecule)
