"""Tests for the background gas: collider density, ortho/para split, electrons (design D18)."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import BackgroundGas, Coma, Molecule, make_coma
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.ElectronProfile import ElectronProfile
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.Rates.MolecularCollision import MolecularCollision
from ComaSpec.Spectroscopy.Lamda import Lamda
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Utils.Indices import IDEN
from ComaSpec.Utils.Validation import ValidationError

# Salazar Manzano et al. (2026), Extended Data Table 2
Q_W, Q_HDO, R_H = 1.6e29, 1.5e27, 1.37

GRID = dict(ncell=40, r_nucleus=2.0e3, r_outer=1.0e8, heliocentric_distance=R_H)
ISOTHERMAL = TemperatureProfile(t0=70.4, a=0.0, b=1.0)


def hdo():
    return Lamda.read_molecule("hdo.dat")


def build(molecule, **kwargs):
    kwargs.setdefault("temperature_profile", ISOTHERMAL)
    return make_coma(nlevel=molecule.nlevel, molecule=molecule, **GRID, **kwargs)


def test_spin_isomer_identity_of_water_molecules():
    assert (Water().parent, Water().spin_isomer) == ("H2O", "ortho")
    assert (Lamda.read_molecule("ph2o@daniel.dat").spin_isomer,
            Lamda.read_molecule("oh2o@daniel.dat").spin_isomer) == ("para", "ortho")
    assert (hdo().parent, hdo().spin_isomer) == (None, None)
    with pytest.raises(ValidationError):
        Molecule(name="x", transitions=[], mass=1e-26, reduced_mass=1e-26, energies=[0.0, 1e-22],
                 degeneracies=[1, 3], spin_isomer="meta", parent="H2O")
    with pytest.raises(ValidationError):
        Molecule(name="x", transitions=[], mass=1e-26, reduced_mass=1e-26, energies=[0.0, 1e-22],
                 degeneracies=[1, 3], spin_isomer="para")


def test_ortho_para_shares_default_to_opr_three():
    water = BackgroundGas(production_rate=Q_W)
    assert water.ortho_para_ratio == 3.0
    assert (water.ortho_fraction, water.para_fraction) == (0.75, 0.25)
    assert water.production_rate_of(Lamda.read_molecule("ph2o@daniel.dat")) == Q_W / 4
    assert water.production_rate_of(Water()) == 0.75 * Q_W
    assert BackgroundGas(production_rate=Q_W, ortho_para_ratio=1.0).para_fraction == 0.5
    with pytest.raises(ValidationError):
        water.production_rate_of(hdo())
    with pytest.raises(ValidationError):
        BackgroundGas(production_rate=Q_W, ortho_para_ratio=0.0)


def test_para_water_density_is_a_quarter_and_the_collider_is_all_water():
    para = Lamda.read_molecule("ph2o@daniel.dat")
    v = VelocityProfile(v_terminal=423.5, scale=1.0)        # constant beyond a metre
    coma = build(para, background=BackgroundGas(production_rate=Q_W), velocity_profile=v)
    assert coma.production_rate == Q_W / 4
    assert coma.collider_names == ("H2O",)
    assert np.allclose(coma.collider("H2O"), 4.0 * coma.props[IDEN], rtol=1e-12)
    r, n = coma.xcell, coma.collider("H2O")
    expected = Q_W / (4 * np.pi * r**2 * 423.5) * np.exp(-1.042e-5 / R_H**2 * r / 423.5)
    assert np.allclose(n, expected, rtol=1e-12)


def test_trace_species_needs_its_own_production_rate():
    water = BackgroundGas(production_rate=Q_W)
    with pytest.raises(ValidationError):
        build(hdo(), background=water)
    with pytest.raises(ValueError):
        build(hdo())
    coma = build(hdo(), background=water, production_rate=Q_HDO)
    assert coma.production_rate == Q_HDO
    assert np.allclose(coma.props[IDEN] / coma.collider("H2O"), Q_HDO / Q_W, rtol=1e-12, atol=0.0)


def test_background_keeps_its_own_outflow_and_photolysis():
    v_mol = VelocityProfile(v_terminal=308.9, scale=1.0)    # CH3OH
    v_w = VelocityProfile(v_terminal=423.5, scale=1.0)      # H2O = HDO kinematics
    no_photolysis = DensityProfile(beta=0.0)
    shared = build(hdo(), production_rate=Q_HDO, velocity_profile=v_mol,
                   background=BackgroundGas(production_rate=Q_W, density_profile=no_photolysis))
    own = build(hdo(), production_rate=Q_HDO, velocity_profile=v_mol,
                background=BackgroundGas(production_rate=Q_W, velocity_profile=v_w,
                                         density_profile=no_photolysis))
    # SUBLIME convention (shared vexp) gives 423.5/308.9 = 1.37x more colliders
    assert np.allclose(shared.collider("H2O") / own.collider("H2O"), 423.5 / 308.9, rtol=1e-12)
    assert np.array_equal(shared.props[IDEN], own.props[IDEN])


def test_electrons_are_made_by_the_background_not_the_trace_species():
    v = VelocityProfile(v_terminal=423.5, scale=1.0)
    electrons = ElectronProfile(x_ne=0.2)
    coma = build(hdo(), production_rate=Q_HDO, velocity_profile=v, electron_profile=electrons,
                 background=BackgroundGas(production_rate=Q_W))
    n_e, T_e = electrons.evaluate(xcell=coma.xcell, xbound=coma.xbound, velocity=423.5, temperature=70.4,
                                  production_rate=Q_W, heliocentric_distance=R_H)
    assert np.allclose(coma.electron_density, n_e) and np.allclose(coma.electron_temperature, T_e)
    # without a background the trace species would set up its own (far weaker) ionosphere
    legacy = build(hdo(), production_rate=Q_HDO, velocity_profile=v, electron_profile=electrons)
    assert legacy.electron_density[0] < 0.2 * coma.electron_density[0]


def test_recombination_coefficient_of_sublime():
    r = np.geomspace(1e5, 1e7, 5)
    kw = dict(xcell=r, velocity=423.5, temperature=70.4, production_rate=Q_W, heliocentric_distance=R_H)
    floor = 5.0e6 / R_H**2
    n7, _ = ElectronProfile(x_ne=0.2).evaluate(**kw)
    n3, _ = ElectronProfile(x_ne=0.2, k_rec300=3.0e-13).evaluate(**kw)
    assert np.allclose((n3 - floor) / (n7 - floor), np.sqrt(7.0 / 3.0))
    with pytest.raises(ValueError):
        ElectronProfile(k_rec300=0.0)


def test_water_collisions_scale_with_the_collider_not_the_modelled_density():
    para_like = Water()
    rates = {}
    for q in (Q_W / 4, Q_W / 400):
        coma = build(para_like, production_rate=q, background=BackgroundGas(production_rate=Q_W))
        rates[q] = MolecularCollision().evaluate(coma=coma, molecule=para_like, radiation_field=None)
    assert np.array_equal(rates[Q_W / 4], rates[Q_W / 400])
    double = build(para_like, production_rate=Q_W / 4, background=BackgroundGas(production_rate=2 * Q_W))
    rates2 = MolecularCollision().evaluate(coma=double, molecule=para_like, radiation_field=None)
    assert np.allclose(rates2, 2.0 * rates[Q_W / 4])


def test_legacy_coma_collider_is_the_modelled_density():
    coma = build(Water(), production_rate=1e28)
    assert coma.collider_names == () and coma.background is None
    assert np.shares_memory(coma.collider("H2O"), coma.props)
    assert np.array_equal(coma.collider("H2O"), coma.props[IDEN])
    with pytest.raises(KeyError):
        coma.collider("CO2")


def test_coma_validates_collider_arrays():
    base = build(Water(), production_rate=1e28)
    kw = dict(xcell=base.xcell, xbound=base.xbound, props=base.props, nlevel=2)
    with pytest.raises(ValidationError):
        Coma(**kw, collider_density=np.ones((2, base.ncell)), collider_names=("H2O",))
    with pytest.raises(ValidationError):
        Coma(**kw, collider_density=np.ones((2, base.ncell)), collider_names=("H2O", "H2O"))
    coma = Coma(**kw, collider_density=np.ones((2, base.ncell)), collider_names=("H2O", "CO2"))
    assert np.array_equal(coma.collider("CO2"), np.ones(base.ncell))
    coma.collider_density[1, 0] = -1.0
    with pytest.raises(ValidationError):
        coma.validate()
