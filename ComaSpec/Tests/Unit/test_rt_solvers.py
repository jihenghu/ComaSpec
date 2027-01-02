"""Unit tests for the population-coupling RT solvers (task group 9).

Pinned here: the shared `jBar` contract, the optically thin limit, the thick
thermalized limit, the exact Sobolev result in a homologous flow (where local
escape probability is the correct answer and the spherical Λ solver must reproduce
it), the photon-conservation sum rule of `Λ`, storage-order independence, and
the handling of empty and inverted cells.
"""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core.Coma import Coma
from ComaSpec.Core.ComaFactory import make_coma
from ComaSpec.Core.Molecule import Molecule
from ComaSpec.Core.Nucleus import Nucleus
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Populations.StatisticalEquilibriumSolver import StatisticalEquilibriumSolver
from ComaSpec.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaSpec.Rates.SpontaneousEmission import SpontaneousEmission
from ComaSpec.Rates.StimulatedEmission import StimulatedEmission
from ComaSpec.Rates.MolecularCollision import MolecularCollision
from ComaSpec.Results.MeanRadiationField import MeanRadiationField
from ComaSpec.RTSolvers import (
    LocalEscapeProbabilitySolver,
    RTSolver,
    SphericalDisortSolver,
    SphericalLambdaSolver,
    planck,
    radiation_temperature,
)
from ComaSpec.RTSolvers.RTSolver import escape_beta, trapped_per_tau
from ComaSpec.Spectroscopy.LineOptics import LineOptics
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Spectroscopy.MolecularLine import MolecularLine
from ComaSpec.Utils.Constants import h
from ComaSpec.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL
from ComaSpec.Utils.Validation import ValidationError

SOLVERS = (LocalEscapeProbabilitySolver, SphericalLambdaSolver)


def outflow_coma(molecule, *, production_rate=3.7e26, ncell=24):
    return make_coma(
        ncell=ncell, r_nucleus=1.6e3, r_outer=1.0e9, production_rate=production_rate,
        heliocentric_distance=2.5, nlevel=molecule.nlevel, molecule=molecule,
        initializer=LTEInitializer(),
    )


def hubble_coma(molecule, *, n_tot, ncell=30, T=10.0, rate=1.0e-2, reverse=False):
    """Uniform, isothermal, homologous flow ``v = rate · r``: the Sobolev test bed.

    ``dv_los/ds = rate`` in every direction, so the Sobolev optical depth is
    isotropic and uniform, and with ``v >> sigma_v`` the local escape
    probability is the exact answer away from the edges.
    """

    xbound = np.geomspace(1.0e5, 1.0e6, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])
    if reverse:
        xbound, xcell = xbound[::-1].copy(), xcell[::-1].copy()
    props = np.zeros((5, ncell))
    props[ITEMP] = T
    props[IDEN] = n_tot
    props[IVEL] = rate * xcell
    props[ITEL] = T
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=molecule.nlevel)
    LTEInitializer().apply(coma, molecule)
    return coma


def three_level_molecule():
    nu_01, nu_12 = 500.0e9, 800.0e9
    lines = [
        MolecularLine(species="X", label="1-0", nu_ul=nu_01, A_ul=1.0e-3,
                      level_lower=0, level_upper=1, g_lower=1.0, g_upper=3.0,
                      E_lower=0.0, E_upper=h * nu_01, sigma_ul=1.0e-18,
                      pump_lu_1au=0.0, pump_ul_1au=0.0),
        MolecularLine(species="X", label="2-1", nu_ul=nu_12, A_ul=5.0e-3,
                      level_lower=1, level_upper=2, g_lower=3.0, g_upper=5.0,
                      E_lower=h * nu_01, E_upper=h * (nu_01 + nu_12), sigma_ul=4.0e-19,
                      pump_lu_1au=0.0, pump_ul_1au=0.0),
    ]
    return Molecule(name="X", transitions=lines,
                    energies=[0.0, h * nu_01, h * (nu_01 + nu_12)],
                    degeneracies=[1.0, 3.0, 5.0], mass=3.0e-26, reduced_mass=1.5e-26)


def source_function(coma, molecule, line):
    return LineOptics(coma=coma, molecule=molecule, line=line).source_function().value


# --- numerics -----------------------------------------------------------------


def test_escape_functions_are_accurate_across_the_series_switch():
    tau = np.array([0.0, 1e-8, 1e-5, 9.9e-5, 1.01e-4, 5e-3, 9.9e-3, 1.01e-2, 1.0, 50.0, 1e12])
    exact_beta = np.where(tau > 0, -np.expm1(-tau) / np.where(tau > 0, tau, 1), 1.0)
    assert np.allclose(escape_beta(tau), exact_beta, rtol=1e-10)
    assert escape_beta(0.0) == 1.0
    assert trapped_per_tau(0.0) == 0.5
    large = tau >= 1.0
    assert np.allclose(trapped_per_tau(tau)[large], (1 - exact_beta[large]) / tau[large], rtol=1e-12)
    # Smooth through the series switch at 1e-2.
    assert trapped_per_tau(9.99e-3) == pytest.approx(trapped_per_tau(1.001e-2), rel=1e-4)


def test_planck_and_radiation_temperature_are_inverse():
    nu = 556.936e9
    T = np.array([2.725, 10.0, 300.0])
    assert np.allclose(radiation_temperature(nu, planck(nu, T)), T, rtol=1e-12)
    assert planck(nu, 0.0) == 0.0
    assert radiation_temperature(nu, 0.0) == 0.0


# --- the shared contract ------------------------------------------------------


def test_rt_solver_is_abstract():
    with pytest.raises(TypeError):
        RTSolver()


@pytest.mark.parametrize("solver_cls", SOLVERS)
@pytest.mark.parametrize("molecule_factory", [Water, three_level_molecule])
def test_both_solvers_return_the_same_jbar_contract(solver_cls, molecule_factory):
    molecule = molecule_factory()
    coma = outflow_coma(molecule, ncell=12)
    field = solver_cls().solve(coma, molecule)

    assert isinstance(field, MeanRadiationField)
    assert field.jBar.shape == (coma.ncell, molecule.ntransition)
    assert field.jBar.dtype == np.float64 and field.jBar.flags.c_contiguous
    assert np.all(np.isfinite(field.jBar)) and np.all(field.jBar >= 0.0)
    for diagnostic in (field.jBar_external, field.escape_probability, field.lambda_star):
        assert diagnostic.shape == field.jBar.shape
    assert field.inverted.shape == field.jBar.shape


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_either_solver_feeds_statistical_equilibrium_unchanged(solver_cls):
    molecule = Water()
    coma = outflow_coma(molecule, ncell=12)
    se = StatisticalEquilibriumSolver([SpontaneousEmission(), StimulatedEmission(),
                                       RadiativeAbsorption(), MolecularCollision()])
    populations = se.solve(coma, molecule, solver_cls().solve(coma, molecule))
    assert np.allclose(populations.sum(axis=1), coma.total_density)


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_level_mismatch_is_rejected(solver_cls):
    coma = outflow_coma(Water(), ncell=6)
    with pytest.raises(ValidationError, match="nlevel"):
        solver_cls().solve(coma, three_level_molecule())


# --- physical limits ----------------------------------------------------------


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_optically_thin_jbar_tends_to_the_external_field(solver_cls):
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e10, ncell=12)
    field = solver_cls().solve(coma, molecule)
    J_ext = planck(molecule.transitions[0].nu_ul, 2.725)
    assert np.allclose(field.jBar, J_ext, rtol=1e-6, atol=0.0)
    assert np.allclose(field.escape_probability, 1.0, atol=1e-6)


def test_local_and_spherical_agree_in_the_thin_limit():
    molecule = Water()
    # thin enough for the emission of the gas, where they differ, to be far below the background
    coma = outflow_coma(molecule, production_rate=1.0e12, ncell=16)
    local = LocalEscapeProbabilitySolver().solve(coma, molecule)
    spherical = SphericalLambdaSolver().solve(coma, molecule)
    assert np.allclose(spherical.jBar, local.jBar, rtol=1e-4, atol=0.0)


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_thick_lte_gas_thermalizes_jbar_to_the_source_function(solver_cls):
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1.0e17)
    field = solver_cls().solve(coma, molecule)
    S = source_function(coma, molecule, molecule.transitions[0])
    assert np.allclose(field.jBar[:, 0], S, rtol=1e-3, atol=0.0)
    assert np.all(field.lambda_star > 0.99)


@pytest.mark.parametrize("n_tot", [1.0e10, 1.0e12, 1.0e13])
def test_local_solver_is_the_exact_sobolev_result_in_a_homologous_flow(n_tot):
    molecule = Water()
    line = molecule.transitions[0]
    coma = hubble_coma(molecule, n_tot=n_tot)
    field = LocalEscapeProbabilitySolver().solve(coma, molecule)

    # dv_los/ds = rate for every direction: one tau, one beta, no angular average.
    kappa = LineOptics(coma=coma, molecule=molecule, line=line).opacity_coefficient()
    tau = (h * 2.99792458e8 / (4 * np.pi)) * kappa / 1.0e-2
    beta = -np.expm1(-tau) / tau
    S = source_function(coma, molecule, line)
    expected = (1 - beta) * S + beta * planck(line.nu_ul, 2.725)
    assert np.allclose(field.escape_probability[:, 0], beta, rtol=1e-12)
    assert np.allclose(field.jBar[:, 0], expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("n_tot", [1.0e10, 1.0e12, 1.0e13])
def test_spherical_solver_reproduces_sobolev_away_from_the_edges(n_tot):
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=n_tot)
    local = LocalEscapeProbabilitySolver().solve(coma, molecule)
    spherical = SphericalLambdaSolver().solve(coma, molecule)
    interior = slice(8, 22)
    assert np.allclose(spherical.jBar[interior], local.jBar[interior], rtol=1e-4, atol=0.0)
    assert np.allclose(spherical.escape_probability[interior],
                       local.escape_probability[interior], rtol=1e-3)


def test_local_angular_quadrature_resolves_a_coasting_flow():
    # Constant velocity: tau_S(mu) ~ 1/(1 - mu^2), the case a mu-uniform rule misses.
    molecule = Water()
    coma = outflow_coma(molecule, ncell=24)
    reference = LocalEscapeProbabilitySolver(n_mu=2000).solve(coma, molecule).jBar
    assert np.allclose(LocalEscapeProbabilitySolver().solve(coma, molecule).jBar,
                       reference, rtol=1e-4, atol=0.0)


def test_spherical_quadrature_is_converged_at_the_defaults():
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e28, ncell=24)
    default = SphericalLambdaSolver().solve(coma, molecule).jBar
    refined = SphericalLambdaSolver(
        n_mu=48, n_mu_nucleus=16, n_freq=24, n_sub=6).solve(coma, molecule).jBar
    assert np.allclose(default, refined, rtol=2.5e-2, atol=0.0)         # the faintest cells
    assert np.max(np.abs(default - refined)) < 1.0e-3 * refined.max()


# --- the Λ operator ---------------------------------------------------------


def test_lambda_operator_reconstructs_jbar():
    molecule = three_level_molecule()
    coma = outflow_coma(molecule, production_rate=1.0e28, ncell=12)
    field = SphericalLambdaSolver().solve(coma, molecule)
    for t, line in enumerate(molecule.transitions):
        S = source_function(coma, molecule, line)
        rebuilt = field.lambda_operator[:, :, t] @ S + field.metadata["boundary"][:, t]
        assert np.allclose(rebuilt, field.jBar[:, t], rtol=1e-12, atol=0.0)
    assert np.allclose(np.einsum("iit->it", field.lambda_operator), field.lambda_star)


def test_lambda_rows_and_escape_conserve_photons():
    # Along each ray the weights e^-tau_before (1 - e^-dtau) and e^-tau_total
    # telescope to one: every direction ends somewhere.
    molecule = Water()
    coma = outflow_coma(molecule, production_rate=1.0e28, ncell=16)
    field = SphericalLambdaSolver().solve(coma, molecule)
    assert np.all(field.lambda_operator >= 0.0)
    total = field.lambda_operator.sum(axis=1) + field.escape_probability
    assert np.allclose(total, 1.0, rtol=1e-12)


# --- grid handling, empty and inverted cells ------------------------------------


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_reversed_storage_order_gives_the_same_physics(solver_cls):
    molecule = Water()
    forward = solver_cls().solve(hubble_coma(molecule, n_tot=1e12, ncell=12), molecule)
    reverse = solver_cls().solve(hubble_coma(molecule, n_tot=1e12, ncell=12, reverse=True), molecule)
    assert np.allclose(reverse.jBar[::-1], forward.jBar, rtol=1e-12, atol=0.0)
    if forward.lambda_operator is not None:
        assert np.allclose(reverse.lambda_operator[::-1, ::-1], forward.lambda_operator,
                           rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_empty_cells_are_transparent(solver_cls):
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1e12, ncell=12)
    coma.props[IDEN, 5] = 0.0
    coma.population[5] = 0.0
    coma.frac[5] = 0.0
    field = solver_cls().solve(coma, molecule)
    assert np.all(np.isfinite(field.jBar)) and np.all(field.jBar > 0.0)


@pytest.mark.parametrize("solver_cls", SOLVERS)
def test_inverted_cells_are_flagged_and_do_not_amplify(solver_cls):
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1e12, ncell=12)
    coma.population[4] = [0.1 * coma.total_density[4], 0.9 * coma.total_density[4]]
    field = solver_cls().solve(coma, molecule)
    assert field.inverted[4, 0] and field.inverted.sum() == 1
    assert np.all(np.isfinite(field.jBar)) and np.all(field.jBar >= 0.0)


def test_zero_background_leaves_only_the_gas_emission():
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1e12, ncell=10)
    local = LocalEscapeProbabilitySolver(background_temperature=0.0).solve(coma, molecule)
    spherical = SphericalLambdaSolver(background_temperature=0.0).solve(coma, molecule)
    S = source_function(coma, molecule, molecule.transitions[0])
    assert np.allclose(local.jBar[:, 0], local.lambda_star[:, 0] * S, rtol=1e-12, atol=0.0)
    assert np.all(spherical.metadata["boundary"] == 0.0)     # nothing enters from outside
    assert np.all(spherical.jBar > 0.0)


@pytest.mark.parametrize("kwargs", [dict(n_mu=0), dict(background_temperature=-1.0)])
def test_invalid_settings_are_rejected(kwargs):
    for solver_cls in SOLVERS:
        with pytest.raises(ValidationError):
            solver_cls(**kwargs)


# --- the nucleus as the inner radiative boundary ------------------------------


R_NUCLEUS = 1.6e3


def nucleus_coma(molecule, nucleus, *, production_rate=1.0e10, ncell=16):
    return make_coma(
        ncell=ncell, r_nucleus=R_NUCLEUS, r_outer=1.0e9, production_rate=production_rate,
        heliocentric_distance=2.5, nlevel=molecule.nlevel, molecule=molecule,
        initializer=LTEInitializer(), nucleus=nucleus,
    )


def nucleus_solid_angle_fraction(r):
    """``W = (1/2)(1 - sqrt(1 - (R_N/r)^2))``: the sky fraction the nucleus covers."""

    return 0.5 * (1.0 - np.sqrt(1.0 - (R_NUCLEUS / r) ** 2))


def test_nucleus_validates_its_surface_properties():
    with pytest.raises(ValidationError):
        Nucleus(radius=1.0, brightness_temperature=-1.0)
    with pytest.raises(ValidationError):
        Nucleus(radius=1.0, brightness_temperature=100.0, emissivity=1.5)
    blackbody = Nucleus(radius=1.0, brightness_temperature=150.0)
    assert blackbody.radiative and blackbody.reflectance == 0.0
    assert blackbody.intensity(557e9) == pytest.approx(planck(557e9, 150.0), rel=1e-12)
    grey = Nucleus(radius=1.0, brightness_temperature=150.0, emissivity=0.9)
    assert grey.intensity(557e9, incident=1.0) == pytest.approx(
        0.9 * planck(557e9, 150.0) + 0.1, rel=1e-12)
    assert not Nucleus(radius=1.0).radiative


def test_coma_requires_the_nucleus_to_be_its_inner_boundary():
    molecule = Water()
    coma = nucleus_coma(molecule, Nucleus(radius=R_NUCLEUS, brightness_temperature=150.0))
    assert coma.nucleus.radius == R_NUCLEUS
    with pytest.raises(ValidationError, match="inner grid boundary"):
        nucleus_coma(molecule, Nucleus(radius=2.0 * R_NUCLEUS, brightness_temperature=150.0))


def test_thin_coma_sees_the_nucleus_through_its_solid_angle():
    molecule = Water()
    nu = molecule.transitions[0].nu_ul
    coma = nucleus_coma(molecule, Nucleus(radius=R_NUCLEUS, brightness_temperature=150.0))
    field = SphericalLambdaSolver().solve(coma, molecule)
    W = nucleus_solid_angle_fraction(coma.xcell)
    expected = (1.0 - W) * planck(nu, 2.725) + W * planck(nu, 150.0)
    assert np.allclose(field.jBar[:, 0], expected, rtol=1e-6, atol=0.0)


@pytest.mark.parametrize("emissivity", [0.0, 0.4])
def test_thin_coma_sees_the_reflected_background(emissivity):
    # In a transparent coma the surface receives the isotropic background, so
    # F_in/pi = J_ext and the surface sends epsilon B(T_B) + (1 - epsilon) J_ext.
    molecule = Water()
    nu = molecule.transitions[0].nu_ul
    nucleus = Nucleus(radius=R_NUCLEUS, brightness_temperature=150.0, emissivity=emissivity)
    coma = nucleus_coma(molecule, nucleus)
    field = SphericalLambdaSolver().solve(coma, molecule)
    J_ext = planck(nu, 2.725)
    surface = emissivity * planck(nu, 150.0) + (1.0 - emissivity) * J_ext
    W = nucleus_solid_angle_fraction(coma.xcell)
    assert np.allclose(field.jBar[:, 0], (1.0 - W) * J_ext + W * surface, rtol=1e-6, atol=0.0)


def test_reflected_gas_emission_is_part_of_the_lambda_operator():
    molecule = three_level_molecule()
    nucleus = Nucleus(radius=R_NUCLEUS, brightness_temperature=120.0, emissivity=0.5)
    coma = nucleus_coma(molecule, nucleus, production_rate=1.0e27, ncell=14)
    field = SphericalLambdaSolver().solve(coma, molecule)
    for t, line in enumerate(molecule.transitions):
        S = source_function(coma, molecule, line)
        rebuilt = field.lambda_operator[:, :, t] @ S + field.metadata["boundary"][:, t]
        assert np.allclose(rebuilt, field.jBar[:, t], rtol=1e-10, atol=0.0)


def test_black_nucleus_keeps_the_photon_sum_rule():
    molecule = Water()
    coma = nucleus_coma(molecule, Nucleus(radius=R_NUCLEUS, brightness_temperature=150.0),
                        production_rate=1.0e28)
    field = SphericalLambdaSolver().solve(coma, molecule)
    total = field.lambda_operator.sum(axis=1) + field.escape_probability
    assert np.allclose(total, 1.0, rtol=1e-12)


def test_non_radiative_nucleus_changes_nothing():
    molecule = Water()
    bare = SphericalLambdaSolver().solve(
        nucleus_coma(molecule, None, production_rate=1e27, ncell=12), molecule)
    geometric = SphericalLambdaSolver().solve(
        nucleus_coma(molecule, Nucleus(radius=R_NUCLEUS), production_rate=1e27, ncell=12), molecule)
    assert np.array_equal(bare.jBar, geometric.jBar)


def test_thick_inner_coma_hides_the_nucleus_from_the_outer_coma():
    molecule = Water()
    hot = Nucleus(radius=R_NUCLEUS, brightness_temperature=300.0)
    field = SphericalLambdaSolver().solve(
        nucleus_coma(molecule, hot, production_rate=3.7e26, ncell=24), molecule)
    reference = SphericalLambdaSolver().solve(
        nucleus_coma(molecule, None, production_rate=3.7e26, ncell=24), molecule)
    coma = nucleus_coma(molecule, None, production_rate=3.7e26, ncell=24)
    outer = coma.xcell > 50.0e3
    unshielded = nucleus_solid_angle_fraction(coma.xcell) * planck(molecule.transitions[0].nu_ul, 300.0)
    change = np.abs(field.jBar[:, 0] - reference.jBar[:, 0])
    assert np.all(change[outer] < 1e-3 * unshielded[outer])


@pytest.mark.parametrize("production_rate", [1.0e24, 1.0e26, 3.7e26, 1.0e28])
@pytest.mark.parametrize("emissivity", [1.0, 0.7])
def test_local_nucleus_term_equals_the_spherical_nucleus_effect(production_rate, emissivity):
    # Both add (I_N - J_ext) times the exact transmission to the nucleus; the
    # rest of each model does not depend on the nucleus.
    molecule = Water()
    nucleus = Nucleus(radius=R_NUCLEUS, brightness_temperature=150.0, emissivity=emissivity)
    lit = nucleus_coma(molecule, nucleus, production_rate=production_rate, ncell=14)
    bare = nucleus_coma(molecule, None, production_rate=production_rate, ncell=14)
    local_effect = (LocalEscapeProbabilitySolver().solve(lit, molecule).jBar
                    - LocalEscapeProbabilitySolver().solve(bare, molecule).jBar)
    spherical_effect = (SphericalLambdaSolver().solve(lit, molecule).jBar
                      - SphericalLambdaSolver().solve(bare, molecule).jBar)
    scale = np.abs(spherical_effect).max()
    assert np.allclose(local_effect, spherical_effect, rtol=1e-9, atol=1e-9 * scale)


def test_local_nucleus_term_tends_to_the_solid_angle_in_a_thin_coma():
    molecule = Water()
    nu = molecule.transitions[0].nu_ul
    coma = nucleus_coma(molecule, Nucleus(radius=R_NUCLEUS, brightness_temperature=150.0))
    field = LocalEscapeProbabilitySolver().solve(coma, molecule)
    W = nucleus_solid_angle_fraction(coma.xcell)
    expected = W * (planck(nu, 150.0) - planck(nu, 2.725))
    assert np.allclose(field.metadata["nucleus_term"][:, 0], expected, rtol=1e-6, atol=0.0)


def test_local_nucleus_term_is_screened_by_a_thick_inner_coma():
    molecule = Water()
    nu = molecule.transitions[0].nu_ul
    coma = nucleus_coma(molecule, Nucleus(radius=R_NUCLEUS, brightness_temperature=300.0),
                        production_rate=3.7e26, ncell=24)
    term = LocalEscapeProbabilitySolver().solve(coma, molecule).metadata["nucleus_term"][:, 0]
    unshielded = nucleus_solid_angle_fraction(coma.xcell) * (planck(nu, 300.0) - planck(nu, 2.725))
    outer = coma.xcell > 50.0e3
    assert np.all(term[outer] < 1e-3 * unshielded[outer])


def test_local_solver_without_a_radiative_nucleus_is_pure_sobolev():
    molecule = Water()
    geometric = nucleus_coma(molecule, Nucleus(radius=R_NUCLEUS))
    field = LocalEscapeProbabilitySolver().solve(geometric, molecule)
    assert field.metadata["nucleus_term"] is None
    assert np.array_equal(field.jBar,
                          LocalEscapeProbabilitySolver().solve(nucleus_coma(molecule, None), molecule).jBar)


# --- DISORT cross-validation (non-scattering only) ----------------------------


def test_disort_solver_names_its_missing_dependency(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "pydisort", None)       # import now fails
    with pytest.raises(ImportError, match="pydisort"):
        SphericalDisortSolver()


@pytest.mark.parametrize("production_rate", [1.0e25, 1.0e28])
@pytest.mark.parametrize("with_nucleus", [False, True])
def test_disort_reproduces_the_spherical_lambda_solver(production_rate, with_nucleus):
    pytest.importorskip("pydisort")
    molecule = Water()
    nucleus = Nucleus(radius=R_NUCLEUS, brightness_temperature=150.0, emissivity=0.7) if with_nucleus else None
    coma = nucleus_coma(molecule, nucleus, production_rate=production_rate, ncell=12)
    analytic = SphericalLambdaSolver().solve(coma, molecule)
    disort = SphericalDisortSolver().solve(coma, molecule)
    # DISORT's Planck constants differ from CODATA by a few 1e-5; nothing else differs.
    assert np.allclose(disort.jBar, analytic.jBar, rtol=2e-4, atol=0.0)
    assert np.allclose(disort.escape_probability, analytic.escape_probability, rtol=1e-12)
    assert disort.lambda_star is None and disort.metadata["scattering"] is False


def test_disort_cross_check_covers_several_transitions():
    pytest.importorskip("pydisort")
    molecule = three_level_molecule()
    coma = nucleus_coma(molecule, None, production_rate=1.0e27, ncell=10)
    analytic = SphericalLambdaSolver().solve(coma, molecule)
    disort = SphericalDisortSolver().solve(coma, molecule)
    assert disort.jBar.shape == analytic.jBar.shape == (coma.ncell, 2)
    assert np.allclose(disort.jBar, analytic.jBar, rtol=2e-4, atol=0.0)


def test_disort_refuses_inverted_populations():
    pytest.importorskip("pydisort")
    molecule = Water()
    coma = hubble_coma(molecule, n_tot=1e12, ncell=8)
    coma.population[3] = [0.1 * coma.total_density[3], 0.9 * coma.total_density[3]]
    with pytest.raises(ValidationError, match="inverted"):
        SphericalDisortSolver().solve(coma, molecule)
