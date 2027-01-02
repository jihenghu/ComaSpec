"""Unit tests for spectroscopy and molecular-data objects."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core.Molecule import Molecule
from ComaSpec.Spectroscopy.BuiltinLines import (
    CO_115,
    CO_230,
    H2O_ORTHO_557,
    H2O_PARA_1113,
    NH3_572,
    OH_1667,
    BuiltinLines,
)
from ComaSpec.Spectroscopy.CDMS import CDMS
from ComaSpec.Spectroscopy.CollisionData import CollisionData
from ComaSpec.Spectroscopy.EnergyLevel import EnergyLevel
from ComaSpec.Spectroscopy.Hitran import Hitran
from ComaSpec.Spectroscopy.Lamda import Lamda
from ComaSpec.Spectroscopy.MolecularLine import MolecularLine
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Spectroscopy.WaterCollisionRates import (
    BUFFA2000_SIGMA_UL,
    BUFFA2000_TEMPERATURES,
    BUFFA2000_FIT_BETA,
    BUFFA2000_FIT_SIGMA_0,
    BUFFA2000_SEVEN_LEVEL_SIGMA,
    LEE2011_BETA,
    LEE2011_FITS,
    POWER_LAW_TEMPERATURES,
    buffa2000_fit_cross_section,
    lee2011_cross_section,
    seven_level_collisions,
    thermal_speed,
)
from ComaSpec.Utils.Constants import c, h, k_B, m_h2o
from ComaSpec.Utils.Validation import ValidationError


def assert_equivalent_line(left, right):
    fields = (
        "species",
        "label",
        "nu_ul",
        "A_ul",
        "B_ul",
        "B_lu",
        "level_lower",
        "level_upper",
        "g_lower",
        "g_upper",
        "E_lower",
        "E_upper",
        "sigma_ul",
        "pump_lu_1au",
        "pump_ul_1au",
    )
    for field in fields:
        l_value = getattr(left, field)
        r_value = getattr(right, field)
        if isinstance(l_value, str):
            assert l_value == r_value
        else:
            assert np.isclose(l_value, r_value, rtol=1.0e-12, atol=0.0)


def test_energy_level_validates_required_metadata():
    level = EnergyLevel(index=0, label="1_01", energy=0.0, degeneracy=9.0)

    assert level.index == 0
    assert level.label == "1_01"
    assert level.energy == 0.0
    assert level.degeneracy == 9.0

    with pytest.raises(ValidationError, match="degeneracy"):
        EnergyLevel(index=1, label="bad", energy=0.0, degeneracy=0.0)


def test_molecular_line_uses_literature_symbol_fields():
    line = MolecularLine(
        species="ortho-H2O",
        label="1_10-1_01",
        nu_ul=556.9359877e9,
        A_ul=3.497e-3,
        level_lower=0,
        level_upper=1,
        g_lower=9.0,
        g_upper=9.0,
        E_lower=0.0,
        E_upper=h * 556.9359877e9,
        sigma_ul=2.924e-18,
        pump_lu_1au=1.654e-5,
        pump_ul_1au=1.423e-5,
    )

    assert line.nu_ul == 556.9359877e9
    assert line.A_ul == 3.497e-3
    assert line.level_lower == 0
    assert line.level_upper == 1
    assert line.g_lower == 9.0
    assert line.g_upper == 9.0
    assert line.E_lower == 0.0
    assert line.E_upper == h * line.nu_ul
    assert line.sigma_ul == 2.924e-18
    assert line.pump_lu_1au == 1.654e-5
    assert line.pump_ul_1au == 1.423e-5
    assert not hasattr(line, "mass")
    assert not hasattr(line, "frequency_hz")
    assert not hasattr(line, "A21")
    assert not hasattr(line, "lower")
    assert not hasattr(line, "gLower")


def test_molecular_line_rejects_missing_and_non_notational_fields():
    with pytest.raises(ValidationError, match="missing required.*E_upper"):
        MolecularLine(
            species="CO",
            label="1-0",
            nu_ul=115.2712018e9,
            A_ul=7.203e-8,
            level_lower=0,
            level_upper=1,
            g_lower=1.0,
            g_upper=3.0,
            E_lower=0.0,
        )

    with pytest.raises(ValidationError, match="non-notational.*frequency_hz"):
        MolecularLine(
            species="CO",
            label="1-0",
            frequency_hz=115.2712018e9,
            A_ul=7.203e-8,
            level_lower=0,
            level_upper=1,
            g_lower=1.0,
            g_upper=3.0,
            E_lower=0.0,
            E_upper=h * 115.2712018e9,
        )

    with pytest.raises(ValidationError, match="non-notational.*mass"):
        MolecularLine(
            species="CO",
            label="1-0",
            nu_ul=115.2712018e9,
            A_ul=7.203e-8,
            level_lower=0,
            level_upper=1,
            g_lower=1.0,
            g_upper=3.0,
            E_lower=0.0,
            E_upper=h * 115.2712018e9,
            mass=28.0,
        )


def test_line_name_is_read_only_and_identifies_transition():
    line = H2O_ORTHO_557

    assert line.name == "ortho-H2O:1_10-1_01"
    with pytest.raises(AttributeError):
        line.name = "mutated"


def test_einstein_b_coefficients_are_derived_from_a_ul():
    line = H2O_ORTHO_557

    assert np.isclose(line.B_ul, line.A_ul * c**2 / (2.0 * h * line.nu_ul**3))
    assert np.isclose(line.g_lower * line.B_lu, line.g_upper * line.B_ul)


def test_builtin_lines_are_ready_made_attributes_and_constants():
    assert BuiltinLines.H2O_ORTHO_557 is H2O_ORTHO_557
    assert BuiltinLines.H2O_PARA_1113 is H2O_PARA_1113
    assert BuiltinLines.CO_115 is CO_115
    assert BuiltinLines.CO_230 is CO_230
    assert BuiltinLines.NH3_572 is NH3_572
    assert BuiltinLines.OH_1667 is OH_1667
    assert H2O_ORTHO_557.name == "ortho-H2O:1_10-1_01"
    assert H2O_ORTHO_557.sigma_ul == 2.924e-18
    assert H2O_ORTHO_557.pump_lu_1au == 1.654e-5
    assert H2O_ORTHO_557.pump_ul_1au == 1.423e-5


def test_lamda_reader_yields_an_equivalent_molecular_line():
    # The LAMDA ortho-H2O file (Daniel et al. 2011, JPL spectroscopy) and the
    # built-in line describe the same transition with slightly different data:
    # LAMDA A_ul = 3.458e-3 s^-1 vs 3.497e-3 s^-1, and LAMDA energies are
    # measured from the para ground state (1_01 at 23.79 cm^-1).
    built_in = H2O_ORTHO_557
    from_lamda = Lamda.read("oh2o@daniel.dat", transition="1_10-1_01")

    assert isinstance(from_lamda, MolecularLine)
    assert from_lamda.label == "1_1_0-1_0_1"
    assert from_lamda.nu_ul == pytest.approx(built_in.nu_ul, rel=1e-6)
    assert from_lamda.A_ul == pytest.approx(built_in.A_ul, rel=0.02)
    assert (from_lamda.g_lower, from_lamda.g_upper) == (built_in.g_lower, built_in.g_upper)
    assert from_lamda.E_upper - from_lamda.E_lower == pytest.approx(
        built_in.E_upper - built_in.E_lower, rel=1e-5)
    assert from_lamda.B_ul == pytest.approx(built_in.B_ul, rel=0.02)


def test_hitran_and_cdms_reader_interfaces_are_stubs():
    with pytest.raises(NotImplementedError):
        Hitran.read("hitran.par")
    with pytest.raises(NotImplementedError):
        CDMS.read("cdms.cat")


def test_collision_data_interpolates_and_applies_detailed_balance():
    line = H2O_ORTHO_557
    collisions = CollisionData(
        partner="H2O",
        level_upper=line.level_upper,
        level_lower=line.level_lower,
        temperatures=[20.0, 100.0, 200.0],
        k_ul=[1.0e-16, 2.0e-16, 4.0e-16],
    )

    T = np.array([60.0, 150.0])
    k_ul = collisions.deexcitation_rate(T)
    expected_k_ul = np.array([1.5e-16, 3.0e-16])
    expected_k_lu = expected_k_ul * (line.g_upper / line.g_lower) * np.exp(
        -(line.E_upper - line.E_lower) / (k_B * T)
    )

    assert np.allclose(k_ul, expected_k_ul, atol=0.0)
    assert np.allclose(collisions.excitation_rate(T, line), expected_k_lu, atol=0.0)


def test_water_is_a_molecule_owning_levels_transitions_and_collisions():
    water = Water()
    line = H2O_ORTHO_557

    assert isinstance(water, Molecule)
    assert water.name == "ortho-H2O"
    assert water.mass == m_h2o
    assert water.reduced_mass == m_h2o / 2.0
    assert [level.index for level in water.levels] == [0, 1]
    assert np.allclose(water.energies, [line.E_lower, line.E_upper], atol=0.0)
    assert np.allclose(water.degeneracies, [line.g_lower, line.g_upper])
    assert water.transitions == [line]
    assert water.get_transition("1_10-1_01") is line
    assert water.collision_datasets
    assert water.collision_datasets[0].partner == "H2O"
    assert not hasattr(water, "sigma_ul")
    assert not hasattr(water, "pump_lu_1au")
    assert not hasattr(water, "pump_ul_1au")


def test_buffa2000_fit_reproduces_buffa_2000_table_1():
    from scipy.optimize import curve_fit

    def sigma_model(T, sigma_0, beta):
        return sigma_0 * (T / 100.0) ** beta

    popt, _ = curve_fit(sigma_model, BUFFA2000_TEMPERATURES, BUFFA2000_SIGMA_UL)
    assert np.allclose(popt, [BUFFA2000_FIT_SIGMA_0, BUFFA2000_FIT_BETA], rtol=1e-6)
    fit = sigma_model(BUFFA2000_TEMPERATURES, *popt)
    assert np.all(np.abs(fit / BUFFA2000_SIGMA_UL - 1.0) < 0.2)


def test_water_water_rate_matches_buffa_2000_equation_12():
    # Buffa et al. (2000) eq. (12): C [cm^3 s^-1] = 4.831e-13 sigma [A^2] sqrt(T).
    data = Water().collision_datasets[0]
    T = BUFFA2000_TEMPERATURES
    expected = 4.831e-13 * BUFFA2000_SIGMA_UL * 1.0e20 * np.sqrt(T) * 1.0e-6   # m^3 s^-1
    assert np.allclose(data.deexcitation_rate(T), expected, rtol=5e-3, atol=0.0)


def test_water_collision_sources():
    buffa = Water().collision_datasets[0]
    assert "Buffa" in buffa.source
    assert np.allclose(buffa.deexcitation_rate([5.0, 1000.0]),
                       buffa.deexcitation_rate([100.0, 800.0]), atol=0.0)   # held, not extrapolated

    fit = Water(collisions="buffa2000_fit").collision_datasets[0]
    T = np.array([5.0, 20.0, 150.0, 750.0])
    assert np.allclose(fit.deexcitation_rate(T),
                       thermal_speed(T) * buffa2000_fit_cross_section(T), rtol=1e-3, atol=0.0)

    # lee2011: the same power law (same sigma_0) with beta = -0.17.
    lee = Water(collisions="lee2011").collision_datasets[0]
    T = np.array([5.0, 20.0, 60.0, 300.0])
    expected = thermal_speed(T) * BUFFA2000_FIT_SIGMA_0 * (T / 100.0) ** LEE2011_BETA
    assert np.allclose(lee.deexcitation_rate(T), expected, rtol=1e-3, atol=0.0)
    assert np.allclose(lee2011_cross_section(T) * thermal_speed(T), expected, atol=0.0)

    with pytest.raises(ValueError):
        Water(collisions="nope")


def test_buffa2000_seven_level_table():
    # Buffa et al. (2000) Table 1, in A^2: the nine lines among the seven lowest ortho levels.
    lamda = Lamda.parse("oh2o@daniel.dat").molecule()
    labels = {line.label for line in lamda.transitions if line.level_upper < 7}
    assert set(BUFFA2000_SEVEN_LEVEL_SIGMA) == labels and len(labels) == 9
    assert np.allclose(BUFFA2000_SEVEN_LEVEL_SIGMA["1_1_0-1_0_1"], BUFFA2000_SIGMA_UL, atol=0.0)
    assert np.isclose(BUFFA2000_SEVEN_LEVEL_SIGMA["3_2_1-2_1_2"][0], 65.7e-20, atol=0.0)
    upto_400 = BUFFA2000_SEVEN_LEVEL_SIGMA["3_1_2-2_2_1"]
    assert np.all(np.isfinite(upto_400[:4])) and np.all(np.isnan(upto_400[4:]))


def test_lee2011_fits_are_log_log_least_squares():
    # Lee et al. (2011) Eq. (2), sigma = a T^b, as a straight line in (ln T, ln sigma).
    from scipy.stats import linregress

    for label, sigma in BUFFA2000_SEVEN_LEVEL_SIGMA.items():
        ok = np.isfinite(sigma)
        fit = linregress(np.log(BUFFA2000_TEMPERATURES[ok]), np.log(sigma[ok]))
        a, b = LEE2011_FITS[label]
        assert np.isclose(b, fit.slope, rtol=1e-10)
        assert np.isclose(a, np.exp(fit.intercept), rtol=1e-10, atol=0.0)
    # the exponents span Lee et al.'s |b| = 0.17-0.89, to within the fit
    b = np.array([b for _, b in LEE2011_FITS.values()])
    assert -0.93 < b.min() < -0.85 and -0.18 < b.max() < -0.16
    assert np.isclose(LEE2011_FITS["1_1_0-1_0_1"][1], -0.922, atol=1e-3)


def test_seven_level_collisions():
    lamda = Lamda.parse("oh2o@daniel.dat").molecule()
    lines = [line for line in lamda.transitions if line.level_upper < 7]
    datasets = seven_level_collisions(lines)
    assert len(datasets) == 9
    T = np.array([5.0, 30.0, 150.0, 700.0])
    for line, data in zip(lines, datasets):
        assert data.partner == "H2O"
        assert (data.level_upper, data.level_lower) == (line.level_upper, line.level_lower)
        assert np.array_equal(data.temperatures, POWER_LAW_TEMPERATURES)
        a, b = LEE2011_FITS[line.label]
        assert np.allclose(data.deexcitation_rate(T), thermal_speed(T) * a * T**b, rtol=1e-3, atol=0.0)
        # Buffa et al. eq. (12), C [cm^3 s^-1] = 4.831e-13 sigma [A^2] sqrt(T), within the fit error
        sigma = BUFFA2000_SEVEN_LEVEL_SIGMA[line.label]
        ok = np.isfinite(sigma)
        Tb = BUFFA2000_TEMPERATURES[ok]
        table = 4.831e-13 * sigma[ok] * 1.0e20 * np.sqrt(Tb) * 1.0e-6
        assert np.all(np.abs(data.deexcitation_rate(Tb) / table - 1.0) < 0.25)

    beyond = next(line for line in lamda.transitions if line.level_upper >= 7)
    with pytest.raises(ValueError):
        seven_level_collisions([beyond])
