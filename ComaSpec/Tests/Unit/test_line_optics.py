"""Tests for line optics: profile, emissivity, absorption, source function, T_ex.

`LineOptics` is constructed from sibling objects (`coma`, `molecule`, `line`),
so every test builds a small `Coma` and reads the optics back out of it. The
coma itself carries no molecular data.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ComaSpec.Core.Coma import Coma
from ComaSpec.Core.Molecule import Molecule
from ComaSpec.Spectroscopy.BuiltinLines import CO_115, H2O_ORTHO_557
from ComaSpec.Spectroscopy.GaussianLineProfile import GaussianLineProfile
from ComaSpec.Spectroscopy.LineOptics import (
    DEFAULT_OPACITY_RTOL,
    LineOptics,
    LineOpticsResult,
    SourceFunction,
)
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Utils.Constants import c, h, k_B, u
from ComaSpec.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL, NPROPS
from ComaSpec.Utils.Validation import ValidationError


def carbon_monoxide():
    """Two-level CO molecule (unequal degeneracies) around the 1-0 line."""

    return Molecule(
        name="CO",
        transitions=[CO_115],
        mass=28.0 * u,
        reduced_mass=14.0 * u,
        energies=[CO_115.E_lower, CO_115.E_upper],
        degeneracies=[CO_115.g_lower, CO_115.g_upper],
    )


def make_coma(*, n_lower, n_upper, molecule, T=100.0, v=0.0, reverse=False):
    """Build a minimal validated `Coma` with prescribed level densities."""

    line = molecule.transitions[0]
    lower = np.atleast_1d(np.asarray(n_lower, dtype=np.float64))
    upper = np.atleast_1d(np.asarray(n_upper, dtype=np.float64))
    lower, upper = np.broadcast_arrays(lower, upper)
    ncell = lower.size

    xbound = np.geomspace(1.0e3, 1.0e6, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])

    props = np.zeros((NPROPS, ncell), dtype=np.float64)
    props[ITEMP] = T
    props[IVEL] = v
    props[IDEN] = lower + upper
    props[IELE] = 1.0
    props[ITEL] = 100.0

    population = np.zeros((ncell, molecule.nlevel), dtype=np.float64)
    population[:, line.level_lower] = lower
    population[:, line.level_upper] = upper

    total = population.sum(axis=1)
    frac = np.zeros_like(population)
    np.divide(population, total[:, None], out=frac, where=total[:, None] > 0.0)

    if reverse:
        xcell = xcell[::-1]
        xbound = xbound[::-1]
        props = props[:, ::-1]
        frac = frac[::-1]
        population = population[::-1]

    return Coma(
        xcell=xcell,
        xbound=xbound,
        props=props,
        nlevel=molecule.nlevel,
        frac=frac,
        population=population,
    ).validate()


def make_optics(*, n_lower, n_upper, molecule=None, T=100.0, v=0.0, sigma_v_turb=0.0, reverse=False):
    molecule = Water() if molecule is None else molecule
    coma = make_coma(n_lower=n_lower, n_upper=n_upper, molecule=molecule, T=T, v=v, reverse=reverse)
    return LineOptics(
        coma=coma,
        molecule=molecule,
        line=molecule.transitions[0],
        line_profile=GaussianLineProfile(sigma_v_turb=sigma_v_turb),
    )


def _prefactor(line):
    return h * line.nu_ul / (4.0 * np.pi)


def _planck(line, temperature):
    """B_nu(T) at the line's rest frequency [W m^-2 sr^-1 Hz^-1]."""

    x = h * line.nu_ul / (k_B * temperature)
    return 2.0 * h * line.nu_ul**3 / c**2 / np.expm1(x)


def _boltzmann_upper(line, temperature, n_lower):
    """Upper-level density in LTE at ``temperature``."""

    ratio = (line.g_upper / line.g_lower) * np.exp(-h * line.nu_ul / (k_B * temperature))
    return np.asarray(n_lower, dtype=np.float64) * ratio


# --- construction from objects ----------------------------------------------


def test_optics_is_built_from_sibling_objects():
    molecule = Water()
    coma = make_coma(n_lower=[1.0e8, 2.0e8], n_upper=[1.0e7, 2.0e7], molecule=molecule)

    optics = LineOptics(coma=coma, molecule=molecule, line=molecule.transitions[0])

    assert optics.coma is coma
    assert optics.molecule is molecule
    assert repr(optics) == "LineOptics(ortho-H2O:1_10-1_01, ncell=2)"


def test_coma_carries_no_molecular_data():
    """The macroscopic state stays reusable across molecules (design spec 13.5)."""

    water = Water()
    coma = make_coma(n_lower=[1.0e8], n_upper=[1.0e7], molecule=water)

    assert not hasattr(coma, "molecule")

    # The same coma serves a second molecule without being rebuilt.
    co = carbon_monoxide()
    water_optics = LineOptics(coma=coma, molecule=water, line=water.transitions[0])
    co_optics = LineOptics(coma=coma, molecule=co, line=co.transitions[0])

    assert co_optics.coma is water_optics.coma
    # Different molecular mass => different Doppler width => different profile.
    assert not np.isclose(co_optics.profile()[0], water_optics.profile()[0])


def test_line_holds_no_back_reference_to_its_molecule():
    molecule = Water()
    line = molecule.transitions[0]

    assert not hasattr(line, "molecule")
    assert line in molecule.transitions


def test_level_densities_are_read_from_the_coma_population():
    molecule = Water()
    line = molecule.transitions[0]
    optics = make_optics(n_lower=[1.0e8, 2.0e8], n_upper=[1.0e7, 4.0e7], molecule=molecule)

    assert np.allclose(optics.n_lower, optics.coma.population[:, line.level_lower])
    assert np.allclose(optics.n_upper, optics.coma.population[:, line.level_upper])
    # Updating the coma in place is reflected without rebuilding the optics.
    optics.coma.population[:, line.level_upper] = 5.0e7
    assert np.allclose(optics.n_upper, 5.0e7)


def test_missing_objects_are_rejected():
    molecule = Water()
    line = molecule.transitions[0]
    coma = make_coma(n_lower=[1.0e8], n_upper=[1.0e7], molecule=molecule)

    with pytest.raises(ValidationError, match="coma is required"):
        LineOptics(molecule=molecule, line=line)
    with pytest.raises(ValidationError, match="molecule is required"):
        LineOptics(coma=coma, line=line)
    with pytest.raises(ValidationError, match="line is required"):
        LineOptics(coma=coma, molecule=molecule)


def test_molecule_without_a_mass_is_rejected():
    molecule = Water()
    line = molecule.transitions[0]
    coma = make_coma(n_lower=[1.0e8], n_upper=[1.0e7], molecule=molecule)
    molecule.mass = None

    with pytest.raises(ValidationError, match="molecule.mass is required"):
        LineOptics(coma=coma, molecule=molecule, line=line)


def test_line_profile_defaults_to_the_line_then_to_a_gaussian():
    molecule = Water()
    line = molecule.transitions[0]
    coma = make_coma(n_lower=[1.0e8], n_upper=[1.0e7], molecule=molecule)

    # No profile anywhere -> Gaussian fallback.
    assert isinstance(
        LineOptics(coma=coma, molecule=molecule, line=line).line_profile,
        GaussianLineProfile,
    )

    # A profile carried by the line is adopted.
    turbulent = GaussianLineProfile(sigma_v_turb=150.0)
    line.line_profile = turbulent
    try:
        optics = LineOptics(coma=coma, molecule=molecule, line=line)
        assert optics.line_profile is turbulent
        # An explicit argument still wins over the line's own profile.
        override = GaussianLineProfile()
        assert (
            LineOptics(
                coma=coma, molecule=molecule, line=line, line_profile=override
            ).line_profile
            is override
        )
    finally:
        line.line_profile = None


def test_line_levels_outside_the_coma_are_rejected():
    molecule = Water()
    coma = make_coma(n_lower=[1.0e8], n_upper=[1.0e7], molecule=molecule)
    coma.nlevel = 1

    with pytest.raises(ValidationError, match="level_upper=1 is out of range"):
        LineOptics(coma=coma, molecule=molecule, line=molecule.transitions[0])


# --- profile from props[IVEL] and props[ITEMP] ------------------------------


def test_profile_is_gaussian_peak_for_a_static_layer():
    optics = make_optics(n_lower=[1.0e8], n_upper=[1.0e7], T=100.0, v=0.0)
    molecule = optics.molecule
    line = optics.line

    phi = optics.profile()

    sigma_nu = GaussianLineProfile.sigma_nu(
        nu_ul=line.nu_ul, T=100.0, mass=molecule.mass
    )
    assert phi.shape == (1,)
    assert np.allclose(phi, 1.0 / (np.sqrt(2.0 * np.pi) * sigma_nu), atol=0.0)


def test_profile_width_scales_as_sqrt_temperature():
    cold = make_optics(n_lower=[1.0e8], n_upper=[1.0e7], T=25.0).profile()
    hot = make_optics(n_lower=[1.0e8], n_upper=[1.0e7], T=100.0).profile()

    # phi_peak ~ 1/sigma_nu ~ 1/sqrt(T): a 4x temperature halves the peak.
    assert np.allclose(hot / cold, 0.5, rtol=1.0e-12)


def test_profile_center_shifts_with_the_layer_velocity():
    """A moving layer is off-resonance at nu_ul, and back on peak at its own center."""

    line = Water().transitions[0]
    velocity = 300.0
    optics = make_optics(n_lower=[1.0e8], n_upper=[1.0e7], T=50.0, v=velocity)

    at_rest_frequency = optics.profile()
    at_shifted_center = optics.profile(nu=line.nu_ul * (1.0 - velocity / c))
    static = make_optics(n_lower=[1.0e8], n_upper=[1.0e7], T=50.0, v=0.0).profile()

    assert at_rest_frequency[0] < static[0]
    assert np.allclose(at_shifted_center, static, atol=0.0)


def test_profile_varies_layer_by_layer_with_the_velocity_field():
    optics = make_optics(
        n_lower=[1.0e8, 1.0e8, 1.0e8],
        n_upper=[1.0e7, 1.0e7, 1.0e7],
        T=50.0,
        v=[0.0, 200.0, 600.0],
    )

    phi = optics.profile()

    assert phi.shape == (3,)
    # Faster layers are further out of resonance at the rest frequency.
    assert phi[0] > phi[1] > phi[2]


# --- emissivity and absorption ----------------------------------------------


def test_emissivity_matches_definition():
    optics = make_optics(n_lower=[1.0e8, 2.0e8], n_upper=[1.0e6, 2.5e5], v=[0.0, 150.0])

    j_nu = optics.emissivity()

    expected = _prefactor(optics.line) * optics.line.A_ul * optics.n_upper * optics.profile()
    assert j_nu.shape == (2,)
    assert j_nu.dtype == np.float64
    assert j_nu.flags["C_CONTIGUOUS"]
    assert np.allclose(j_nu, expected, atol=0.0)


def test_absorption_matches_definition():
    optics = make_optics(
        n_lower=[1.0e8, 2.0e8],
        n_upper=[1.0e7, 5.0e6],
        molecule=carbon_monoxide(),
        v=[0.0, 150.0],
    )
    line = optics.line

    alpha = optics.absorption()

    kappa = optics.n_lower * line.B_lu - optics.n_upper * line.B_ul
    assert np.allclose(alpha, _prefactor(line) * kappa * optics.profile(), atol=0.0)
    assert alpha.dtype == np.float64
    assert alpha.flags["C_CONTIGUOUS"]


def test_all_layers_are_evaluated_in_one_vectorized_pass():
    ncell = 64
    rng = np.random.default_rng(7)
    n_lower = rng.uniform(1.0e6, 1.0e9, ncell)
    optics = make_optics(
        n_lower=n_lower,
        n_upper=0.1 * n_lower,
        T=rng.uniform(20.0, 200.0, ncell),
        v=rng.uniform(0.0, 500.0, ncell),
    )

    result = optics.evaluate()

    for field in (result.phi, result.emissivity, result.absorption):
        assert field.shape == (ncell,)
    assert result.source_function.shape == (ncell,)
    assert result.excitation_temperature.shape == (ncell,)
    assert np.all(np.isfinite(result.phi))


def test_frequency_array_adds_a_trailing_bin_axis():
    optics = make_optics(n_lower=[1.0e8] * 3, n_upper=[1.0e7] * 3, v=[0.0, 200.0, 400.0])
    nu = optics.line.nu_ul * (1.0 + np.linspace(-2.0e-6, 2.0e-6, 5))

    phi = optics.profile(nu=nu)
    j_nu = optics.emissivity(nu=nu)
    alpha = optics.absorption(nu=nu)

    assert phi.shape == (3, 5)
    assert j_nu.shape == (3, 5)
    assert alpha.shape == (3, 5)
    # Profile-free quantities keep one value per layer.
    assert optics.source_function().value.shape == (3,)
    assert optics.excitation_temperature().shape == (3,)


# --- inversion is represented, not clipped ----------------------------------


def test_population_inversion_gives_negative_opacity_unclipped():
    optics = make_optics(n_lower=[1.0e5], n_upper=[1.0e9], molecule=carbon_monoxide())
    line = optics.line

    kappa = optics.opacity_coefficient()
    alpha = optics.absorption()
    source = optics.source_function()

    assert kappa[0] < 0.0
    assert alpha[0] < 0.0
    assert source.value[0] < 0.0
    assert not source.any_degenerate
    # Exactly the raw definition — no clamping at zero.
    assert np.isclose(
        kappa[0], optics.n_lower[0] * line.B_lu - optics.n_upper[0] * line.B_ul, rtol=1e-14
    )
    assert np.isclose(alpha[0], _prefactor(line) * kappa[0] * optics.profile()[0], rtol=1e-14, atol=0.0)


def test_mixed_inversion_across_layers_keeps_both_signs():
    optics = make_optics(
        n_lower=[1.0e9, 1.0e5, 1.0e8],
        n_upper=[1.0e5, 1.0e9, 1.0e6],
        molecule=carbon_monoxide(),
    )

    alpha = optics.absorption()

    assert alpha[0] > 0.0
    assert alpha[1] < 0.0
    assert alpha[2] > 0.0


# --- cumulative optical depth -----------------------------------------------


def test_tau_is_zero_at_the_outermost_layer():
    optics = make_optics(n_lower=[1.0e8] * 5, n_upper=[1.0e7] * 5)

    tau = optics.tau()

    outermost = int(optics.coma.outer_to_inner_indices()[0])
    assert tau.shape == (5,)
    assert tau[outermost] == 0.0
    assert np.all(tau >= 0.0)


def test_tau_accumulates_inward_over_shell_widths():
    """A uniform slab gives tau = alpha times the path outside each layer."""

    optics = make_optics(n_lower=[1.0e8] * 4, n_upper=[1.0e7] * 4)
    coma = optics.coma
    alpha = np.full(coma.ncell, 3.0e-7)

    tau = optics.tau(alpha=alpha)

    width = np.abs(np.diff(coma.xbound))
    outer_to_inner = coma.outer_to_inner_indices()
    path_outside = np.cumsum(width[outer_to_inner]) - width[outer_to_inner]
    expected = np.empty(coma.ncell)
    expected[outer_to_inner] = alpha[0] * path_outside

    assert np.allclose(tau, expected)
    # Strictly increasing from the outer boundary toward the nucleus.
    assert np.all(np.diff(tau[outer_to_inner]) > 0.0)


def test_tau_is_independent_of_stored_grid_order():
    kwargs = dict(n_lower=[1.0e8, 2.0e8, 3.0e8, 4.0e8], n_upper=[1.0e7, 2.0e7, 3.0e7, 4.0e7])
    forward = make_optics(**kwargs)
    reversed_grid = make_optics(reverse=True, **kwargs)

    tau_forward = forward.tau()
    tau_reversed = reversed_grid.tau()

    # Same physics, each returned in its own storage order.
    assert np.allclose(tau_forward, tau_reversed[::-1])
    outermost = int(reversed_grid.coma.outer_to_inner_indices()[0])
    assert tau_reversed[outermost] == 0.0


def test_tau_supports_a_trailing_bin_axis():
    optics = make_optics(n_lower=[1.0e8] * 3, n_upper=[1.0e7] * 3, v=[0.0, 200.0, 400.0])
    nu = optics.line.nu_ul * (1.0 + np.linspace(-2.0e-6, 2.0e-6, 5))

    tau = optics.tau(nu=nu)

    assert tau.shape == (3, 5)
    # Each frequency column is the same integral run independently.
    alpha = optics.absorption(nu=nu)
    for column in range(nu.size):
        assert np.allclose(tau[:, column], optics.tau(alpha=alpha[:, column]), atol=0.0)


def test_tau_defaults_to_the_absorption_at_nu_ul():
    optics = make_optics(n_lower=[1.0e8] * 3, n_upper=[1.0e7] * 3)

    assert np.allclose(optics.tau(), optics.tau(alpha=optics.absorption()))


def test_tau_rejects_an_alpha_without_the_layer_axis():
    optics = make_optics(n_lower=[1.0e8] * 3, n_upper=[1.0e7] * 3)

    with pytest.raises(ValidationError, match="ncell=3 as its first dimension"):
        optics.tau(alpha=np.ones(4))
    with pytest.raises(ValidationError, match="first dimension"):
        optics.tau(alpha=2.0)


def test_tau_is_negative_under_inversion():
    """Inverted layers subtract optical depth rather than being clipped."""

    optics = make_optics(
        n_lower=[1.0e5] * 3, n_upper=[1.0e9] * 3, molecule=carbon_monoxide()
    )

    tau = optics.tau()

    inner = int(optics.coma.outer_to_inner_indices()[-1])
    assert tau[inner] < 0.0


# --- source function --------------------------------------------------------


def test_source_function_equals_emissivity_over_absorption():
    optics = make_optics(
        n_lower=[1.0e8, 3.0e8], n_upper=[2.0e7, 1.0e7], molecule=carbon_monoxide()
    )

    source = optics.source_function()

    assert isinstance(source, SourceFunction)
    assert np.allclose(source.value, optics.emissivity() / optics.absorption(), atol=0.0)


def test_source_function_is_profile_independent():
    optics = make_optics(
        n_lower=[1.0e8, 3.0e8],
        n_upper=[2.0e7, 1.0e7],
        molecule=carbon_monoxide(),
        v=[0.0, 400.0],
    )
    line = optics.line

    source = optics.source_function().value
    at_rest = optics.emissivity() / optics.absorption()
    off_center = optics.emissivity(nu=line.nu_ul * (1.0 - 1.0e-6)) / optics.absorption(
        nu=line.nu_ul * (1.0 - 1.0e-6)
    )

    assert np.allclose(at_rest, off_center, atol=0.0)
    assert np.allclose(source, off_center, atol=0.0)


@pytest.mark.parametrize("temperature", [15.0, 75.0, 300.0])
def test_source_function_lte_limit_is_planck(temperature):
    """With Boltzmann populations, S_nu must equal B_nu(T) exactly."""

    for molecule in (Water(), carbon_monoxide()):
        line = molecule.transitions[0]
        n_lower = np.array([4.2e8])
        optics = make_optics(
            n_lower=n_lower,
            n_upper=_boltzmann_upper(line, temperature, n_lower),
            molecule=molecule,
            T=temperature,
        )

        source = optics.source_function()

        assert not source.any_degenerate
        assert np.allclose(source.value, _planck(line, temperature), rtol=1.0e-12, atol=0.0)


def test_source_function_increases_with_excitation():
    line = Water().transitions[0]
    n_lower = np.array([1.0e8])
    cold = make_optics(n_lower=n_lower, n_upper=_boltzmann_upper(line, 20.0, n_lower)).source_function()
    hot = make_optics(n_lower=n_lower, n_upper=_boltzmann_upper(line, 200.0, n_lower)).source_function()

    assert np.all(cold.value < hot.value)
    assert np.all(cold.value > 0.0)


# --- near-zero-opacity robustness -------------------------------------------


def test_source_function_at_exactly_zero_opacity_is_filled_and_flagged():
    line = CO_115
    n_lower = np.array([1.0e8])
    # n_lower B_lu == n_upper B_ul  =>  kappa == 0.
    optics = make_optics(
        n_lower=n_lower, n_upper=n_lower * (line.B_lu / line.B_ul), molecule=carbon_monoxide()
    )

    source = optics.source_function(fill=0.0)

    assert abs(source.kappa[0]) <= DEFAULT_OPACITY_RTOL * optics.opacity_scale()[0]
    assert source.degenerate[0]
    assert source.any_degenerate
    assert np.all(np.isfinite(source.value))
    assert source.value[0] == 0.0


def test_source_function_near_zero_opacity_is_finite_and_warning_free():
    """A kappa lost to cancellation must not leak inf/NaN or a numpy warning."""

    line = CO_115
    n_lower = np.array([1.0e8, 1.0e8, 1.0e8])
    balanced = n_lower[0] * (line.B_lu / line.B_ul)
    # Exact balance; 1e-15 relative imbalance (below the floor); 1e-3 (resolvable).
    n_upper = np.array([balanced, balanced * (1.0 - 1.0e-15), balanced * (1.0 - 1.0e-3)])
    optics = make_optics(n_lower=n_lower, n_upper=n_upper, molecule=carbon_monoxide())

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        source = optics.source_function()

    assert np.all(np.isfinite(source.value))
    assert source.degenerate[0]
    assert source.degenerate[1]
    assert not source.degenerate[2]
    assert source.value[2] > 0.0
    assert np.isclose(source.value[2], line.A_ul * optics.n_upper[2] / source.kappa[2], atol=0.0)


def test_source_function_empty_layer_is_degenerate_not_nan():
    optics = make_optics(n_lower=[0.0, 1.0e8], n_upper=[0.0, 1.0e7])

    source = optics.source_function()

    assert source.degenerate[0]
    assert not source.degenerate[1]
    assert np.all(np.isfinite(source.value))


def test_source_function_rtol_controls_the_degeneracy_floor():
    line = CO_115
    n_lower = np.array([1.0e8])
    optics = make_optics(
        n_lower=n_lower,
        n_upper=n_lower * (line.B_lu / line.B_ul) * (1.0 - 1.0e-6),
        molecule=carbon_monoxide(),
    )

    loose = optics.source_function(rtol=1.0e-4)
    tight = optics.source_function(rtol=1.0e-12)

    assert loose.degenerate[0]
    assert not tight.degenerate[0]
    assert np.all(np.isfinite(loose.value))


def test_source_function_rejects_nonfinite_policy_arguments():
    optics = make_optics(n_lower=[1.0e8], n_upper=[1.0e7])

    with pytest.raises(ValidationError, match="rtol"):
        optics.source_function(rtol=-1.0)
    with pytest.raises(ValidationError, match="fill"):
        optics.source_function(fill=np.inf)


# --- excitation temperature (diagnostic) ------------------------------------


def test_excitation_temperature_recovers_the_kinetic_temperature_at_lte():
    molecule = carbon_monoxide()
    line = molecule.transitions[0]
    temperature = 75.0
    n_lower = np.array([4.2e8])
    optics = make_optics(
        n_lower=n_lower,
        n_upper=_boltzmann_upper(line, temperature, n_lower),
        molecule=molecule,
        T=temperature,
    )

    t_ex = optics.excitation_temperature()

    assert np.allclose(t_ex, temperature, rtol=1.0e-12)


def test_excitation_temperature_is_negative_under_inversion():
    optics = make_optics(n_lower=[1.0e6], n_upper=[1.0e9], molecule=carbon_monoxide())

    assert optics.excitation_temperature()[0] < 0.0


def test_excitation_temperature_limits_are_reported_without_warnings():
    line = CO_115
    # Empty upper level; equal excitation per g; empty layer.
    optics = make_optics(
        n_lower=[1.0e8, 1.0e8, 0.0],
        n_upper=[0.0, 1.0e8 * line.g_upper / line.g_lower, 0.0],
        molecule=carbon_monoxide(),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t_ex = optics.excitation_temperature()

    assert t_ex[0] == 0.0
    assert np.isposinf(t_ex[1])
    assert np.isnan(t_ex[2])


def test_excitation_temperature_and_source_function_agree_via_planck():
    """S = B_nu(T_ex) for any populations — the two diagnostics are consistent."""

    optics = make_optics(n_lower=[1.0e8, 5.0e7], n_upper=[3.0e7, 4.0e7])

    t_ex = optics.excitation_temperature()
    source = optics.source_function()

    assert np.allclose(source.value, _planck(optics.line, t_ex), rtol=1.0e-12, atol=0.0)


# --- bundle -----------------------------------------------------------------


def test_evaluate_bundle_matches_the_individual_methods():
    optics = make_optics(
        n_lower=[1.0e8, 2.0e8],
        n_upper=[1.0e7, 5.0e6],
        molecule=carbon_monoxide(),
        v=[0.0, 250.0],
    )

    result = optics.evaluate()

    assert isinstance(result, LineOpticsResult)
    assert np.allclose(result.phi, optics.profile(), atol=0.0)
    assert np.allclose(result.emissivity, optics.emissivity(), atol=0.0)
    assert np.allclose(result.absorption, optics.absorption(), atol=0.0)
    assert np.allclose(result.tau, optics.tau(), atol=0.0)
    assert np.allclose(result.source_function, optics.source_function().value, atol=0.0)
    assert np.allclose(result.excitation_temperature, optics.excitation_temperature())
    assert not np.any(result.degenerate)
