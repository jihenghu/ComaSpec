"""Tests for `SolarPumpingMatrix`, the built-in Zakharov et al. (2007) table and `SolarPumping`."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import Molecule, make_coma
from ComaSpec.Populations.StatisticalEquilibriumSolver import StatisticalEquilibriumSolver
from ComaSpec.Rates import SolarPumping, SpontaneousEmission
from ComaSpec.Results.MeanRadiationField import MeanRadiationField
from ComaSpec.Spectroscopy import (
    BuiltinLines,
    EnergyLevel,
    Lamda,
    MolecularLine,
    SolarPumpingMatrix,
    Water,
    ZAKHAROV2007_ORTHO_H2O,
)
from ComaSpec.Spectroscopy.SolarPumpingMatrix import CM_TO_J
from ComaSpec.Utils.Validation import ValidationError

Z = ZAKHAROV2007_ORTHO_H2O


def water_without_line_pumping():
    """`Water()` with the per-line coefficients removed (same levels and line)."""

    w = Water()
    line = w.transitions[0]
    bare = MolecularLine(species=line.species, label=line.label, nu_ul=line.nu_ul, A_ul=line.A_ul,
                         level_lower=line.level_lower, level_upper=line.level_upper,
                         g_lower=line.g_lower, g_upper=line.g_upper,
                         E_lower=line.E_lower, E_upper=line.E_upper, sigma_ul=line.sigma_ul)
    return Molecule(name=w.name, levels=w.levels, transitions=[bare], mass=w.mass,
                    reduced_mass=w.reduced_mass, parent="H2O", spin_isomer="ortho")


def coma_for(molecule, r_h=1.0, ncell=3):
    return make_coma(ncell=ncell, r_nucleus=1.0e3, r_outer=1.0e8, production_rate=1.0e28,
                     heliocentric_distance=r_h, nlevel=molecule.nlevel, molecule=molecule)


def evaluate(molecule, r_h=1.0):
    return SolarPumping().evaluate(coma=coma_for(molecule, r_h), molecule=molecule,
                                   radiation_field=None)


def test_zakharov_table_layout_and_direction():
    assert Z.nlevel == 7 and Z.labels[0] == "1_0_1" and Z.labels[-1] == "3_2_1"
    assert np.all(np.diagonal(Z.G_1au) == 0.0) and np.all(Z.G_1au >= 0.0)
    # row i -> column j: 1_01 -> 1_10 and 1_10 -> 1_01 are the Water() line coefficients
    line = BuiltinLines.H2O_ORTHO_557
    assert Z.G_1au[0, 1] == line.pump_lu_1au == 1.654e-5
    assert Z.G_1au[1, 0] == line.pump_ul_1au == 1.423e-5
    assert Z.G_1au[4, 0] == 6.620e-5 and Z.G_1au[0, 4] == 1.471e-4      # 3_03 <-> 1_01
    assert np.isclose(Z.energies[0], 23.794356 * CM_TO_J, atol=0.0)
    assert "Zakharov" in Z.source


def test_zakharov_on_water_reproduces_the_per_line_coefficients():
    legacy = evaluate(Water())
    bare = water_without_line_pumping()
    mapped = bare.attach_solar_pumping(Z)
    assert mapped.metadata["coverage"]["pairs"] == [("1_0_1", "1_01"), ("1_1_0", "1_10")]
    assert np.array_equal(evaluate(bare), legacy)
    # the two-level restriction keeps only part of the pumping out of 1_01 and 1_10
    assert np.allclose(mapped.metadata["coverage"]["retained_fraction"],
                       [1.654e-5 / Z.row_sums[0], 1.423e-5 / Z.row_sums[1]])


def test_matrix_and_line_coefficients_together_are_rejected():
    w = Water()
    w.attach_solar_pumping(Z)
    with pytest.raises(ValidationError, match="counted twice"):
        evaluate(w)


def test_zakharov_on_lamda_ortho_water_by_label_and_by_energy():
    by_label = Lamda.read_molecule("oh2o@daniel.dat", solar_pumping=Z)
    m = by_label.solar_pumping
    cov = m.metadata["coverage"]
    assert by_label.nlevel == 45 and cov["match"] == "label" and cov["n_matched"] == 7
    assert len(cov["unmatched_molecule_levels"]) == 38
    assert np.allclose(cov["retained_fraction"][:7], 1.0)
    assert np.all(np.isnan(cov["retained_fraction"][7:]))
    assert np.array_equal(m.G_1au[:7, :7], Z.G_1au) and not m.G_1au[7:].any()
    assert abs(m.lost_fraction(70.0)) < 1e-14

    by_energy = Lamda.read_molecule("oh2o@daniel.dat")
    by_energy.attach_solar_pumping(Z, match="energy")
    assert np.array_equal(by_energy.solar_pumping.G_1au, m.G_1au)


def test_ortho_matrix_does_not_map_onto_para_water():
    with pytest.raises(ValidationError, match="no 'para' levels"):
        Lamda.read_molecule("ph2o@daniel.dat", solar_pumping=Z)


def test_lost_fraction_of_a_truncated_level_set():
    sub = Molecule(name="o-H2O 3 levels", levels=Z.levels[:3], transitions=[], mass=3e-26,
                   reduced_mass=1.5e-26)
    mapped = sub.attach_solar_pumping(Z)
    kept = Z.G_1au[:3, :3].sum(axis=1) / Z.row_sums[:3]
    assert np.allclose(mapped.metadata["coverage"]["retained_fraction"], kept)
    lost = mapped.lost_fraction(70.0)
    assert 0.0 < lost < 1.0
    E = Z.energies[:3] - Z.energies[0]
    x = np.array([9.0, 9.0, 15.0]) * np.exp(-E / (1.380649e-23 * 70.0))
    assert np.isclose(lost, np.sum(x * Z.row_sums[:3] * (1 - kept)) / np.sum(x * Z.row_sums[:3]))


def test_rates_scale_as_inverse_square_heliocentric_distance():
    bare = water_without_line_pumping()
    bare.attach_solar_pumping(Z)
    assert np.allclose(evaluate(bare, r_h=2.0), evaluate(bare, r_h=1.0) / 4.0, atol=0.0)
    assert np.allclose(Z.at(1.37), Z.G_1au / 1.37**2, atol=0.0)
    with pytest.raises(ValidationError):
        Z.at(0.0)


def test_fluorescence_equilibrium_of_a_two_level_molecule():
    """Only A and G: ``n_u/n_l = G_lu / (A_ul + G_ul)``, independent of density."""

    bare = water_without_line_pumping()
    bare.attach_solar_pumping(Z)
    coma = coma_for(bare, r_h=1.37)
    field = MeanRadiationField(np.zeros((coma.ncell, 1)))
    n = StatisticalEquilibriumSolver([SpontaneousEmission(), SolarPumping()]).solve(coma, bare, field)
    A = bare.transitions[0].A_ul
    expected = (1.654e-5 / 1.37**2) / (A + 1.423e-5 / 1.37**2)
    assert np.allclose(n[:, 1] / n[:, 0], expected, rtol=1e-12, atol=0.0)


def test_multilevel_molecule_without_pumping_data_warns():
    with pytest.warns(UserWarning, match="no solar-pumping data"):
        rates = evaluate(Lamda.read_molecule("hdo.dat"))
    assert not rates.any()


def test_rates_reach_pairs_without_a_radiative_line():
    oh2o = Lamda.read_molecule("oh2o@daniel.dat", solar_pumping=Z)
    rates = evaluate(oh2o)
    connected = {(l.level_lower, l.level_upper) for l in oh2o.transitions}
    connected |= {(u, l) for l, u in connected}
    pumped = {tuple(p) for p in np.argwhere(rates[0] > 0)}
    assert pumped - connected                         # e.g. 1_01 -> 3_03 (Delta J = 2)
    assert rates[0, 0, 4] == Z.G_1au[0, 4]


def test_subset_by_symmetry():
    levels = [EnergyLevel(index=k, label=f"L{k}", energy=k * 1e-22, degeneracy=1.0) for k in range(4)]
    G = np.array([[0.0, 1e-5, 0.0, 0.0], [2e-5, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 4e-5], [0.0, 0.0, 5e-5, 0.0]])
    m = SolarPumpingMatrix(G_1au=G, levels=levels, symmetry=["A", "A", "E", "E"])
    e = m.subset("E")
    assert e.labels == ("L2", "L3") and np.array_equal(e.G_1au, [[0.0, 4.0e-5], [5.0e-5, 0.0]])
    with pytest.raises(ValidationError):
        m.subset("X")
    with pytest.raises(ValidationError):
        Z.on(Water()).subset("para")


def test_matrix_validation():
    levels = Z.levels[:2]
    with pytest.raises(ValidationError):
        SolarPumpingMatrix(G_1au=[[0.0, -1e-5], [1e-5, 0.0]], levels=levels)
    with pytest.raises(ValidationError):
        SolarPumpingMatrix(G_1au=[[1e-5, 1e-5], [1e-5, 0.0]], levels=levels)
    with pytest.raises(ValidationError):
        SolarPumpingMatrix(G_1au=np.zeros((3, 3)), levels=levels)
    with pytest.raises(ValidationError):
        Molecule(name="x", levels=levels, transitions=[], mass=3e-26, reduced_mass=1.5e-26,
                 solar_pumping=Z)                         # 7 x 7 on a 2-level molecule
    with pytest.raises(ValidationError):
        Z.on(Water(), match="quantum")
