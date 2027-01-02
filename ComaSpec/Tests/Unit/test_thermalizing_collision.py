"""Tests for `ThermalizingCollision` (Crovisier 1987 thermalization approximation)."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import BackgroundGas, Molecule, make_coma
from ComaSpec.Populations.StatisticalEquilibriumSolver import StatisticalEquilibriumSolver
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.Rates import MolecularCollision, SpontaneousEmission, ThermalizingCollision
from ComaSpec.Results.MeanRadiationField import MeanRadiationField
from ComaSpec.Spectroscopy.Lamda import Lamda
from ComaSpec.Utils.Constants import k_B, m_h2o, u
from ComaSpec.Utils.Validation import ValidationError

SIGMA = 5.0e-18                     # 5e-14 cm^2
Q_W, Q_HDO, R_H, T_KIN, V = 1.6e29, 1.5e27, 1.37, 70.4, 423.5


def hdo(sigma=SIGMA):
    return Lamda.read_molecule("hdo.dat", collision_cross_section=sigma)


def coma_for(molecule, *, q_w=Q_W, production_rate=Q_HDO, ncell=30, r_outer=1.0e8):
    return make_coma(ncell=ncell, r_nucleus=2.0e3, r_outer=r_outer, heliocentric_distance=R_H,
                     nlevel=molecule.nlevel, molecule=molecule, production_rate=production_rate,
                     temperature_profile=TemperatureProfile(t0=T_KIN, a=0.0, b=1.0),
                     velocity_profile=VelocityProfile(v_terminal=V, scale=1.0),
                     background=BackgroundGas(production_rate=q_w))


def evaluate(coma, molecule):
    return ThermalizingCollision().evaluate(coma=coma, molecule=molecule, radiation_field=None)


def test_rates_are_collision_rate_times_boltzmann_of_the_destination():
    molecule = hdo()
    coma = coma_for(molecule)
    rates = evaluate(coma, molecule)
    C = ThermalizingCollision().collision_rate(coma=coma, molecule=molecule)
    x = ThermalizingCollision.boltzmann(molecule, temperature=coma.gas_temperature)
    assert rates.shape == (coma.ncell, molecule.nlevel, molecule.nlevel)
    assert np.all(np.diagonal(rates, axis1=1, axis2=2) == 0.0)
    i, j = 3, 7
    assert np.allclose(rates[:, i, j], C * x[:, j])
    assert np.allclose(rates[:, 0, j], rates[:, 5, j])           # independent of the origin
    # every level is left at C (1 - x_i)
    assert np.allclose(rates.sum(axis=2), C[:, None] * (1.0 - x))
    # every ordered pair, not only radiatively connected ones (30 levels, 115 lines)
    assert np.count_nonzero(rates[0]) == molecule.nlevel * (molecule.nlevel - 1)


def test_detailed_balance_at_the_gas_temperature():
    molecule = hdo()
    coma = coma_for(molecule)
    rates = evaluate(coma, molecule)
    x = ThermalizingCollision.boltzmann(molecule, temperature=coma.gas_temperature)
    flux = x[:, :, None] * rates
    assert np.allclose(flux, np.swapaxes(flux, 1, 2), rtol=1e-12, atol=0.0)
    E = molecule.energies - molecule.energies.min()
    g = molecule.degeneracies
    x70 = g * np.exp(-E / (k_B * T_KIN))
    assert np.allclose(x[0], x70 / x70.sum())


def test_hdo_collision_rate_in_3i_atlas():
    molecule = hdo()
    assert np.isclose(molecule.reduced_mass, 19.0 * u * m_h2o / (19.0 * u + m_h2o), atol=0.0)
    coma = coma_for(molecule, ncell=60)
    C = ThermalizingCollision().collision_rate(coma=coma, molecule=molecule)
    k = np.argmin(np.abs(coma.xcell - 1.0e6))
    r = coma.xcell[k]
    n = Q_W / (4 * np.pi * r**2 * V) * np.exp(-1.042e-5 / R_H**2 * r / V)   # water photolysis 1.3 %
    v_rel = np.sqrt(8 * k_B * T_KIN / (np.pi * molecule.reduced_mass))
    assert np.isclose(C[k], n * v_rel * SIGMA, rtol=1e-12)
    assert 5e-2 < C[k] * (1.0e6 / coma.xcell[k]) ** 2 < 7e-2     # ~6e-2 s^-1 at 1000 km


def test_rates_follow_the_collider_not_the_modelled_density():
    molecule = hdo()
    base = evaluate(coma_for(molecule), molecule)
    assert np.array_equal(base, evaluate(coma_for(molecule, production_rate=Q_HDO / 100), molecule))
    assert np.allclose(evaluate(coma_for(molecule, q_w=2 * Q_W), molecule), 2.0 * base)


def test_collision_dominated_populations_are_lte():
    molecule = hdo()
    coma = coma_for(molecule, q_w=1.0e35, ncell=4, r_outer=1.0e4)    # C >> A everywhere
    field = MeanRadiationField(np.zeros((coma.ncell, molecule.ntransition)))
    n = StatisticalEquilibriumSolver([SpontaneousEmission(), ThermalizingCollision()]).solve(
        coma, molecule, field)
    x = ThermalizingCollision.boltzmann(molecule, temperature=coma.gas_temperature)
    assert np.allclose(n / coma.total_density[:, None], x, rtol=1e-4, atol=1e-12)


def test_independent_of_level_order():
    E = np.array([0.0, 2.0e-22, 5.0e-22, 9.0e-22])
    g = np.array([1.0, 3.0, 5.0, 7.0])
    perm = np.array([2, 0, 3, 1])
    kw = dict(transitions=[], mass=19 * u, reduced_mass=9.2 * u, collision_cross_section=SIGMA)
    a = Molecule(name="a", energies=E, degeneracies=g, **kw)
    b = Molecule(name="b", energies=E[perm], degeneracies=g[perm], **kw)
    coma = coma_for(a)
    ra, rb = evaluate(coma, a), evaluate(coma, b)
    assert np.allclose(rb, ra[:, perm][:, :, perm])


def test_needs_a_cross_section_and_is_an_alternative_to_state_to_state():
    molecule = hdo(sigma=None)
    with pytest.raises(ValidationError):
        evaluate(coma_for(molecule), molecule)
    with pytest.raises(ValidationError):
        hdo(sigma=-1.0)
    # LAMDA HDO has no H2O tables and no sigma_ul: state-to-state has nothing to work with
    molecule = hdo()
    with pytest.raises(ValidationError, match="ThermalizingCollision.*collision_cross_section"):
        MolecularCollision().evaluate(
            coma=coma_for(molecule), molecule=molecule, radiation_field=None)


def test_state_to_state_collisions_accept_rates_for_some_lines_only():
    molecule = hdo()
    coma = coma_for(molecule)
    line = molecule.transitions[3]
    line.sigma_ul = 1.0e-19
    rates = MolecularCollision().evaluate(coma=coma, molecule=molecule, radiation_field=None)
    pairs = np.argwhere(rates.any(axis=0))
    assert sorted(map(tuple, pairs.tolist())) == sorted(
        [(line.level_lower, line.level_upper), (line.level_upper, line.level_lower)])


@pytest.mark.parametrize("name", ["deexcitation_coefficient", "deexcitation_coefficients"])
def test_state_to_state_collisions_accept_the_coefficients_of_a_subclass(name):
    def coefficients(self, molecule, lines, *, temperature):
        shape = (temperature.size, molecule.ntransition) if name.endswith("s") else temperature.shape
        return np.full(shape, 1.0e-17)

    molecule = hdo(sigma=None)
    own = type("Own", (MolecularCollision,), {name: coefficients})
    assert own().evaluate(coma=coma_for(molecule), molecule=molecule, radiation_field=None).any()


def test_a_subclass_that_only_scales_missing_rates_is_an_error_too():
    class Doubled(MolecularCollision):
        def deexcitation_coefficient(self, molecule, line, *, temperature):
            return 2.0 * super().deexcitation_coefficient(molecule, line, temperature=temperature)

    molecule = hdo()
    with pytest.raises(ValidationError, match="Doubled: no line of"):
        Doubled().evaluate(coma=coma_for(molecule), molecule=molecule, radiation_field=None)


def test_state_to_state_collisions_of_a_molecule_without_lines_are_zero():
    molecule = Molecule(name="a", energies=[0.0, 2.0e-22], degeneracies=[1.0, 3.0],
                        transitions=[], mass=19 * u, reduced_mass=9.2 * u)
    assert not MolecularCollision().evaluate(
        coma=coma_for(molecule), molecule=molecule, radiation_field=None).any()
