"""Unit tests for the excitation mechanisms and the rate-matrix assembly.

What is pinned here: the mechanism contract (zero-argument construction, one
uniform keyword-only `evaluate`, additive s^-1 pair rates), the physics of each
process, and the matrix `M n = rhs` built from an ordered mechanism list.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import k0e

from ComaSpec.Core.Coma import Coma
from ComaSpec.Core.Molecule import Molecule
from ComaSpec.Rates.PhotochemicalRates import PhotochemicalRates
from ComaSpec.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaSpec.Rates.RateMatrixBuilder import RateMatrixBuilder
from ComaSpec.Rates.SolarPumping import SolarPumping
from ComaSpec.Rates.SpontaneousEmission import SpontaneousEmission
from ComaSpec.Rates.StimulatedEmission import StimulatedEmission
from ComaSpec.Rates.TransitionMechanism import TransitionMechanism
from ComaSpec.Rates.ElectronCollision import ElectronCollision
from ComaSpec.Rates.MolecularCollision import MolecularCollision
from ComaSpec.Results.MeanRadiationField import MeanRadiationField
from ComaSpec.Spectroscopy.CollisionData import CollisionData
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Spectroscopy.MolecularLine import MolecularLine
from ComaSpec.Utils.Constants import c, e, epsilon0, h, k_B, m_e
from ComaSpec.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL
from ComaSpec.Utils.Validation import ValidationError

#: The full six-process model, as written in the examples.
ALL_MECHANISMS = (
    SpontaneousEmission,
    StimulatedEmission,
    RadiativeAbsorption,
    MolecularCollision,
    ElectronCollision,
    SolarPumping,
)


def make_coma(ncell=4, n_tot=1.0e10, t_gas=50.0, t_electron=None, n_electron=None,
              nlevel=2, r_h=2.5):
    props = np.zeros((5, ncell), dtype=np.float64)
    props[ITEMP] = t_gas
    props[IDEN] = n_tot
    props[IVEL] = 700.0
    props[IELE] = 1.0e-5 * n_tot if n_electron is None else n_electron
    props[ITEL] = max(t_gas, 100.0) if t_electron is None else t_electron
    xbound = np.geomspace(1.0e3, 1.0e6, ncell + 1)
    xcell = np.sqrt(xbound[:-1] * xbound[1:])
    return Coma(xcell=xcell, xbound=xbound, props=props, nlevel=nlevel,
                heliocentric_distance=r_h)


def make_field(coma, molecule, jbar=1.0e-18):
    return MeanRadiationField(
        np.full((coma.ncell, molecule.ntransition), jbar, dtype=np.float64)
    )


def solve_cells(system):
    """Solve each cell's ``(nlevel, nlevel)`` system; `rhs` is batched as vectors."""
    return np.linalg.solve(system.matrix, system.rhs[..., None])[..., 0]


def three_level_molecule():
    """A ladder 0 <-> 1 <-> 2 with two transitions and no collision tables.

    Exercises everything a two-level molecule cannot: the transition axis of
    `jBar`, a level that is both upper and lower, and matrix rows that mix
    several transitions.
    """

    nu_01, nu_12 = 500.0e9, 800.0e9
    lower = MolecularLine(
        species="X", label="1-0", nu_ul=nu_01, A_ul=1.0e-3,
        level_lower=0, level_upper=1, g_lower=1.0, g_upper=3.0,
        E_lower=0.0, E_upper=h * nu_01,
        sigma_ul=1.0e-18, pump_lu_1au=2.0e-5, pump_ul_1au=1.0e-5,
    )
    upper = MolecularLine(
        species="X", label="2-1", nu_ul=nu_12, A_ul=5.0e-3,
        level_lower=1, level_upper=2, g_lower=3.0, g_upper=5.0,
        E_lower=h * nu_01, E_upper=h * (nu_01 + nu_12),
        sigma_ul=4.0e-19, pump_lu_1au=3.0e-5, pump_ul_1au=7.0e-6,
    )
    return Molecule(
        name="X", transitions=[lower, upper],
        energies=[0.0, h * nu_01, h * (nu_01 + nu_12)],
        degeneracies=[1.0, 3.0, 5.0],
        mass=3.0e-26, reduced_mass=1.5e-26,
    )


# --- the mechanism contract -------------------------------------------------


def test_every_mechanism_is_a_zero_argument_transition_mechanism():
    for cls in ALL_MECHANISMS + (PhotochemicalRates,):
        assert issubclass(cls, TransitionMechanism)
        assert isinstance(cls(), TransitionMechanism)   # zero-argument construction


def test_transition_mechanism_is_abstract():
    with pytest.raises(TypeError):
        TransitionMechanism()


def test_evaluate_is_keyword_only_and_takes_all_three_objects():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    for cls in ALL_MECHANISMS:
        mechanism = cls()
        with pytest.raises(TypeError):
            mechanism.evaluate(coma, molecule, field)          # positional
        with pytest.raises(TypeError):
            mechanism.evaluate(coma=coma, molecule=molecule)   # radiation_field required
        mechanism.evaluate(coma=coma, molecule=molecule, radiation_field=field)


def test_rates_are_wellformed_per_cell_matrices():
    coma, molecule = make_coma(), three_level_molecule()
    field = make_field(coma, molecule)
    diagonal = np.arange(molecule.nlevel)
    for cls in ALL_MECHANISMS:
        rates = cls().evaluate(coma=coma, molecule=molecule, radiation_field=field)
        assert rates.shape == (coma.ncell, molecule.nlevel, molecule.nlevel)
        assert rates.dtype == np.float64
        assert np.all(np.isfinite(rates)) and np.all(rates >= 0.0)
        assert np.allclose(rates[:, diagonal, diagonal], 0.0)   # no self-transitions
        assert np.allclose(rates[:, 0, 2], 0.0)                 # no 0 <-> 2 line
        assert np.allclose(rates[:, 2, 0], 0.0)


def test_source_sink_is_none_for_pure_exchange_processes():
    coma, molecule = make_coma(), Water()
    for cls in ALL_MECHANISMS:
        assert cls().source_sink(coma=coma, molecule=molecule) is None


# --- radiative mechanisms ---------------------------------------------------


def test_spontaneous_emission_is_a_ul_downward_and_ignores_the_radiation_field():
    coma, molecule = make_coma(), Water()
    line = molecule.transitions[0]
    dark = SpontaneousEmission().evaluate(
        coma=coma, molecule=molecule, radiation_field=make_field(coma, molecule, 0.0))
    bright = SpontaneousEmission().evaluate(
        coma=coma, molecule=molecule, radiation_field=make_field(coma, molecule, 1.0e-15))
    assert np.allclose(dark[:, line.level_upper, line.level_lower], line.A_ul)
    assert np.allclose(dark[:, line.level_lower, line.level_upper], 0.0)
    assert np.array_equal(dark, bright)


def test_stimulated_terms_scale_with_jbar_per_transition():
    coma, molecule = make_coma(), three_level_molecule()
    jBar = np.array([[1.0e-18, 4.0e-18]] * coma.ncell)
    field = MeanRadiationField(jBar)

    emission = StimulatedEmission().evaluate(
        coma=coma, molecule=molecule, radiation_field=field)
    absorption = RadiativeAbsorption().evaluate(
        coma=coma, molecule=molecule, radiation_field=field)

    for t, line in enumerate(molecule.transitions):
        lower, upper = line.level_lower, line.level_upper
        assert np.allclose(emission[:, upper, lower], line.B_ul * jBar[:, t], atol=0.0)
        assert np.allclose(absorption[:, lower, upper], line.B_lu * jBar[:, t], atol=0.0)
        # the two are tied by g_lower B_lu = g_upper B_ul at the same jBar
        assert np.allclose(
            absorption[:, lower, upper] * line.g_lower,
            emission[:, upper, lower] * line.g_upper, atol=0.0)


def test_stimulated_terms_vanish_with_the_radiation_field():
    coma, molecule = make_coma(), Water()
    dark = make_field(coma, molecule, 0.0)
    for cls in (StimulatedEmission, RadiativeAbsorption):
        rates = cls().evaluate(coma=coma, molecule=molecule, radiation_field=dark)
        assert np.allclose(rates, 0.0)


def test_radiative_mechanisms_reject_a_missing_or_mismatched_radiation_field():
    coma, molecule = make_coma(), Water()
    wrong = MeanRadiationField(np.zeros((coma.ncell, molecule.ntransition + 1)))
    for cls in (StimulatedEmission, RadiativeAbsorption):
        with pytest.raises(ValidationError):
            cls().evaluate(coma=coma, molecule=molecule, radiation_field=None)
        with pytest.raises(ValidationError):
            cls().evaluate(coma=coma, molecule=molecule, radiation_field=wrong)


# --- collisional mechanisms -------------------------------------------------


def test_water_water_uses_the_tabulated_coefficient_at_the_gas_temperature():
    coma, molecule = make_coma(t_gas=60.0), Water()
    line = molecule.transitions[0]
    data = molecule.collision_datasets[0]

    rates = MolecularCollision().evaluate(
        coma=coma, molecule=molecule, radiation_field=None)

    k_ul = np.interp(coma.gas_temperature, data.temperatures, data.k_ul)
    assert np.allclose(rates[:, line.level_upper, line.level_lower],
                       coma.total_density * k_ul, rtol=1e-12, atol=0.0)


def test_water_water_falls_back_to_the_kinetic_cross_section_without_a_table():
    coma, molecule = make_coma(t_gas=60.0), three_level_molecule()
    assert molecule.collision_datasets == []
    rates = MolecularCollision().evaluate(
        coma=coma, molecule=molecule, radiation_field=None)

    T = coma.gas_temperature
    speed = np.sqrt(8.0 * k_B * T / (np.pi * molecule.reduced_mass))
    for line in molecule.transitions:
        expected = coma.total_density * speed * line.sigma_ul
        assert np.allclose(rates[:, line.level_upper, line.level_lower], expected,
                           rtol=1e-12, atol=0.0)


def test_water_water_scales_linearly_with_the_collider_density():
    molecule = Water()
    line = molecule.transitions[0]
    thin = MolecularCollision().evaluate(
        coma=make_coma(n_tot=1.0e8), molecule=molecule, radiation_field=None)
    thick = MolecularCollision().evaluate(
        coma=make_coma(n_tot=1.0e10), molecule=molecule, radiation_field=None)
    assert np.allclose(100.0 * thin[:, line.level_upper, line.level_lower],
                       thick[:, line.level_upper, line.level_lower], rtol=1e-12, atol=0.0)


def test_collisional_reverse_rates_obey_detailed_balance():
    coma, molecule = make_coma(t_gas=60.0, t_electron=250.0), three_level_molecule()
    cases = (
        (MolecularCollision(), coma.gas_temperature),
        (ElectronCollision(), coma.electron_temperature),
    )
    for mechanism, temperature in cases:
        rates = mechanism.evaluate(coma=coma, molecule=molecule, radiation_field=None)
        for line in molecule.transitions:
            c_ul = rates[:, line.level_upper, line.level_lower]
            c_lu = rates[:, line.level_lower, line.level_upper]
            expected = (line.g_upper / line.g_lower) * np.exp(
                -(line.E_upper - line.E_lower) / (k_B * temperature))
            assert np.allclose(c_lu / c_ul, expected, rtol=1e-12)


def test_water_water_rejects_a_table_stored_for_the_reversed_level_pair():
    molecule = Water()
    line = molecule.transitions[0]
    molecule.collision_datasets = [
        CollisionData(partner="H2O",
                      level_upper=line.level_lower, level_lower=line.level_upper,
                      temperatures=[10.0, 100.0], k_ul=[1.0e-16, 2.0e-16])
    ]
    with pytest.raises(ValidationError, match="reversed"):
        MolecularCollision().evaluate(
            coma=make_coma(), molecule=molecule, radiation_field=None)


def test_electron_collisions_read_the_electron_fields_not_the_neutral_ones():
    molecule = Water()
    line = molecule.transitions[0]
    baseline = ElectronCollision().evaluate(
        coma=make_coma(t_gas=50.0, t_electron=200.0, n_electron=1.0e5),
        molecule=molecule, radiation_field=None)
    hotter_gas = ElectronCollision().evaluate(
        coma=make_coma(t_gas=150.0, t_electron=200.0, n_electron=1.0e5),
        molecule=molecule, radiation_field=None)
    hotter_electrons = ElectronCollision().evaluate(
        coma=make_coma(t_gas=50.0, t_electron=400.0, n_electron=1.0e5),
        molecule=molecule, radiation_field=None)

    assert np.array_equal(baseline, hotter_gas)         # T_gas is irrelevant here
    down = (slice(None), line.level_upper, line.level_lower)
    assert not np.allclose(baseline[down], hotter_electrons[down])


def test_electron_collisions_follow_the_born_dipole_model():
    coma, molecule = make_coma(t_electron=200.0), Water()
    line = molecule.transitions[0]
    rates = ElectronCollision().evaluate(
        coma=coma, molecule=molecule, radiation_field=None)

    T_e = coma.electron_temperature
    speed = np.sqrt(8.0 * k_B * T_e / (np.pi * m_e))
    sigma_e = (m_e * e**2 * c**3 * line.A_ul) / (
        16.0 * np.pi**2 * epsilon0 * h**2 * line.nu_ul**4)
    a = h * line.nu_ul / (2.0 * k_B * T_e)
    expected = coma.electron_density * 2.0 * speed * sigma_e * a * k0e(a)
    assert np.allclose(rates[:, line.level_upper, line.level_lower], expected, rtol=1e-12, atol=0.0)


def test_electron_collisions_prefer_a_tabulated_dataset():
    coma, molecule = make_coma(t_electron=200.0), Water()
    line = molecule.transitions[0]
    molecule.collision_datasets = list(molecule.collision_datasets) + [
        CollisionData(partner="e-",
                      level_upper=line.level_upper, level_lower=line.level_lower,
                      temperatures=[100.0, 300.0], k_ul=[1.0e-12, 3.0e-12])
    ]
    rates = ElectronCollision().evaluate(
        coma=coma, molecule=molecule, radiation_field=None)
    k_ul = np.interp(coma.electron_temperature, [100.0, 300.0], [1.0e-12, 3.0e-12])
    assert np.allclose(rates[:, line.level_upper, line.level_lower],
                       coma.electron_density * k_ul, rtol=1e-12, atol=0.0)


# --- solar pumping ----------------------------------------------------------


def test_solar_pumping_uses_transition_coefficients_diluted_as_r_h_squared():
    molecule = three_level_molecule()
    near = SolarPumping().evaluate(
        coma=make_coma(r_h=1.0), molecule=molecule, radiation_field=None)
    far = SolarPumping().evaluate(
        coma=make_coma(r_h=2.0), molecule=molecule, radiation_field=None)

    for line in molecule.transitions:
        up = (slice(None), line.level_lower, line.level_upper)
        down = (slice(None), line.level_upper, line.level_lower)
        assert np.allclose(near[up], line.pump_lu_1au, atol=0.0)
        assert np.allclose(near[down], line.pump_ul_1au, atol=0.0)
        assert np.allclose(far[up], near[up] / 4.0, atol=0.0)
        assert np.allclose(far[down], near[down] / 4.0, atol=0.0)


def test_solar_pumping_requires_a_heliocentric_distance():
    coma, molecule = make_coma(), Water()
    coma.heliocentric_distance = None
    with pytest.raises(ValidationError):
        SolarPumping().evaluate(coma=coma, molecule=molecule, radiation_field=None)
    coma.heliocentric_distance = -1.0
    with pytest.raises(ValidationError):
        SolarPumping().evaluate(coma=coma, molecule=molecule, radiation_field=None)


# --- the list is the model --------------------------------------------------


def test_omitting_a_mechanism_removes_only_its_own_rates():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    full = [cls() for cls in ALL_MECHANISMS]
    without_pumping = [m for m in full if not isinstance(m, SolarPumping)]

    complete = RateMatrixBuilder(full).pair_rates(
        coma=coma, molecule=molecule, radiation_field=field)
    reduced = RateMatrixBuilder(without_pumping).pair_rates(
        coma=coma, molecule=molecule, radiation_field=field)
    pumping = SolarPumping().evaluate(
        coma=coma, molecule=molecule, radiation_field=field)

    assert np.allclose(complete - reduced, pumping, atol=0.0)


def test_a_collision_free_list_contains_only_radiative_terms():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    line = molecule.transitions[0]
    radiative = RateMatrixBuilder(
        [SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption()]
    ).pair_rates(coma=coma, molecule=molecule, radiation_field=field)

    jbar = field.jBar[:, 0]
    assert np.allclose(radiative[:, line.level_upper, line.level_lower],
                       line.A_ul + line.B_ul * jbar)
    assert np.allclose(radiative[:, line.level_lower, line.level_upper],
                       line.B_lu * jbar, atol=0.0)


def test_builder_rejects_mechanism_classes_and_foreign_objects():
    with pytest.raises(ValidationError):
        RateMatrixBuilder([SolarPumping])      # class, not an instance
    with pytest.raises(ValidationError):
        RateMatrixBuilder([object()])


# --- rate-matrix assembly ---------------------------------------------------


def test_matrix_encodes_in_rates_out_rates_and_normalization():
    coma, molecule = make_coma(), three_level_molecule()
    field = make_field(coma, molecule)
    builder = RateMatrixBuilder([cls() for cls in ALL_MECHANISMS])
    system = builder.build(coma=coma, molecule=molecule, radiation_field=field)

    P = system.pair_rates
    row = system.normalization_level
    assert row == molecule.nlevel - 1
    assert system.matrix.shape == (coma.ncell, molecule.nlevel, molecule.nlevel)
    assert system.rhs.shape == (coma.ncell, molecule.nlevel)

    for i in range(molecule.nlevel):
        if i == row:
            continue
        assert np.allclose(system.matrix[:, i, i], -P[:, i, :].sum(axis=1), atol=0.0)
        for j in range(molecule.nlevel):
            if i != j:
                assert np.allclose(system.matrix[:, i, j], P[:, j, i], atol=0.0)
    assert np.allclose(system.matrix[:, row, :], 1.0)
    assert np.allclose(system.rhs[:, row], coma.total_density)
    assert np.allclose(np.delete(system.rhs, row, axis=1), 0.0)


def test_any_normalization_row_gives_the_same_populations():
    coma, molecule = make_coma(), three_level_molecule()
    field = make_field(coma, molecule)
    builder = RateMatrixBuilder([cls() for cls in ALL_MECHANISMS])
    solutions = []
    for row in range(molecule.nlevel):
        system = builder.build(coma=coma, molecule=molecule, radiation_field=field,
                               normalization_level=row)
        solutions.append(solve_cells(system))
    for populations in solutions[1:]:
        assert np.allclose(populations, solutions[0], rtol=1e-8)
    assert np.allclose(solutions[0].sum(axis=1), coma.total_density)
    assert np.all(solutions[0] >= 0.0)


def test_out_of_range_normalization_level_is_rejected():
    coma, molecule = make_coma(), Water()
    builder = RateMatrixBuilder([SpontaneousEmission()])
    with pytest.raises(ValidationError):
        builder.build(coma=coma, molecule=molecule,
                      radiation_field=make_field(coma, molecule),
                      normalization_level=molecule.nlevel)


def test_empty_cells_stay_solvable_and_solve_to_zero():
    coma, molecule = make_coma(), Water()
    coma.props[IDEN, 1] = 0.0
    field = make_field(coma, molecule)
    builder = RateMatrixBuilder([MolecularCollision(), ElectronCollision()])
    system = builder.build(coma=coma, molecule=molecule, radiation_field=field)

    assert not system.active[1] and system.active[0]
    populations = solve_cells(system)   # would be singular
    assert np.allclose(populations[1], 0.0)
    assert np.allclose(populations.sum(axis=1), coma.total_density)


def test_two_level_closed_form_matches_the_matrix_solution():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    line = molecule.transitions[0]
    builder = RateMatrixBuilder([cls() for cls in ALL_MECHANISMS])
    system = builder.build(coma=coma, molecule=molecule, radiation_field=field)

    lower, upper = line.level_lower, line.level_upper
    P_lu = system.pair_rates[:, lower, upper]
    P_ul = system.pair_rates[:, upper, lower]
    n_tot = coma.total_density

    populations = solve_cells(system)
    assert np.allclose(populations[:, upper], n_tot * P_lu / (P_lu + P_ul), rtol=1e-10)
    assert np.allclose(populations[:, lower], n_tot * P_ul / (P_lu + P_ul), rtol=1e-10)


def test_collision_dominated_populations_approach_the_boltzmann_ratio():
    coma, molecule = make_coma(n_tot=1.0e18, t_gas=80.0), Water()
    line = molecule.transitions[0]
    builder = RateMatrixBuilder(
        [SpontaneousEmission(), MolecularCollision()])
    system = builder.build(coma=coma, molecule=molecule,
                           radiation_field=make_field(coma, molecule, 0.0))
    populations = solve_cells(system)

    ratio = populations[:, line.level_upper] / populations[:, line.level_lower]
    boltzmann = (line.g_upper / line.g_lower) * np.exp(
        -(line.E_upper - line.E_lower) / (k_B * coma.gas_temperature))
    assert np.allclose(ratio, boltzmann, rtol=1e-3)


# --- optional photochemistry ------------------------------------------------


def test_photochemistry_contributes_nothing_unless_the_molecule_declares_it():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    mechanism = PhotochemicalRates()
    assert np.allclose(
        mechanism.evaluate(coma=coma, molecule=molecule, radiation_field=field), 0.0)
    assert mechanism.source_sink(coma=coma, molecule=molecule) is None

    base = RateMatrixBuilder([cls() for cls in ALL_MECHANISMS])
    with_chemistry = RateMatrixBuilder([cls() for cls in ALL_MECHANISMS]
                                       + [PhotochemicalRates()])
    plain = base.build(coma=coma, molecule=molecule, radiation_field=field)
    listed = with_chemistry.build(coma=coma, molecule=molecule, radiation_field=field)
    assert np.array_equal(plain.matrix, listed.matrix)
    assert np.array_equal(plain.rhs, listed.rhs)


def test_declared_photochemistry_enters_the_diagonal_and_the_right_hand_side():
    coma, molecule = make_coma(), Water()
    field = make_field(coma, molecule)
    molecule.photochemical_production = [1.0e3, 2.0e3]     # m^-3 s^-1 per level
    molecule.photochemical_destruction = [1.0e-6, 4.0e-6]  # s^-1 per level

    mechanisms = [cls() for cls in ALL_MECHANISMS]
    plain = RateMatrixBuilder(mechanisms).build(
        coma=coma, molecule=molecule, radiation_field=field)
    chemical = RateMatrixBuilder(mechanisms + [PhotochemicalRates()]).build(
        coma=coma, molecule=molecule, radiation_field=field)

    row = chemical.normalization_level
    for i in range(molecule.nlevel):
        if i == row:
            continue                              # the normalization row is replaced
        assert np.allclose(chemical.matrix[:, i, i],
                           plain.matrix[:, i, i] - molecule.photochemical_destruction[i], atol=0.0)
        assert np.allclose(chemical.rhs[:, i], -molecule.photochemical_production[i])
    assert np.allclose(chemical.rhs[:, row], coma.total_density)


def test_declared_photochemistry_is_validated():
    coma, molecule = make_coma(), Water()
    mechanism = PhotochemicalRates()
    molecule.photochemical_destruction = [1.0, 2.0, 3.0]    # not nlevel
    with pytest.raises(ValidationError):
        mechanism.source_sink(coma=coma, molecule=molecule)
    molecule.photochemical_destruction = [-1.0, 2.0]
    with pytest.raises(ValidationError):
        mechanism.source_sink(coma=coma, molecule=molecule)


# --- units ------------------------------------------------------------------


def test_all_rates_are_per_second_at_expected_magnitudes():
    """A crude but real unit check: every process lands in a plausible s^-1 band."""

    coma, molecule = make_coma(n_tot=1.0e12, t_gas=50.0), Water()
    line = molecule.transitions[0]
    field = make_field(coma, molecule, 1.0e-18)
    down = (slice(None), line.level_upper, line.level_lower)

    assert np.allclose(
        SpontaneousEmission().evaluate(
            coma=coma, molecule=molecule, radiation_field=field)[down], 3.497e-3)
    for cls in (StimulatedEmission, RadiativeAbsorption, MolecularCollision,
                ElectronCollision, SolarPumping):
        rates = cls().evaluate(coma=coma, molecule=molecule, radiation_field=field)
        active = rates[np.nonzero(rates)]
        assert np.all(active > 1.0e-12) and np.all(active < 1.0e3)
