"""ComaRecipe, the shared sequence `coma_state`, and the profile kernels behind both."""

from __future__ import annotations

import pickle
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ComaSpec.Core import BackgroundGas, ComaRecipe, Nucleus, make_coma
from ComaSpec.Core.ComaFactory import coma_state, warn_default_photodissociation
from ComaSpec.Kernels import Profiles as kernels
from ComaSpec.Kernels import Rates
from ComaSpec.Populations.PopulationInitializer import LTEInitializer, PreviousSolutionInitializer
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.ElectronProfile import ElectronProfile
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.Spectroscopy.Lamda import Lamda
from ComaSpec.Utils.Backend import NUMPY

ROOT = Path(__file__).resolve().parents[3]
WATER = Lamda.read_molecule("oh2o@daniel.dat")
HDO = Lamda.read_molecule("hdo.dat")


def settings(molecule=WATER, **changes):
    values = dict(
        ncell=30, r_nucleus=2.0e3, r_outer=1.0e9, heliocentric_distance=1.37,
        nlevel=molecule.nlevel, molecule=molecule, initializer=LTEInitializer(),
        velocity_profile=VelocityProfile(v_terminal=600.0, scale=1.0e4),
        temperature_profile=TemperatureProfile(t0=70.4),
        density_profile=DensityProfile(beta=1.3e-5),
        electron_profile=ElectronProfile(x_ne=0.2),
        background=BackgroundGas(production_rate=1.6e29),
        nucleus=Nucleus(radius=2.0e3, brightness_temperature=180.0))
    values.update(changes)
    return values


def assert_same(a, b):
    for name in ("xcell", "xbound", "props", "frac", "population", "collider_density"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert a.production_rate == b.production_rate


def test_build_gives_the_same_coma_as_make_coma():
    assert_same(ComaRecipe(**settings()).build(), make_coma(**settings()))
    minimal = dict(ncell=8, r_nucleus=1.0e3, r_outer=1.0e8, heliocentric_distance=1.0, nlevel=2,
                   production_rate=1.0e28)
    a, b = ComaRecipe(**minimal).build(), make_coma(**minimal)
    assert np.array_equal(a.props, b.props) and a.collider_names == ()


def test_replace_makes_a_new_recipe_and_leaves_the_first_unchanged():
    first = ComaRecipe(**settings(HDO, production_rate=1.5e27))
    second = first.replace(production_rate=3.0e27, velocity_profile=VelocityProfile(400.0))
    assert first.production_rate == 1.5e27 and first.velocity_profile.v_terminal == 600.0
    assert_same(second.build(), make_coma(**settings(
        HDO, production_rate=3.0e27, velocity_profile=VelocityProfile(400.0))))
    assert_same(first.build(), make_coma(**settings(HDO, production_rate=1.5e27)))


def test_an_omitted_production_rate_follows_the_background():
    recipe = ComaRecipe(**settings())
    assert recipe.production_rate is None
    more = recipe.replace(background=BackgroundGas(production_rate=4.0e29))
    assert recipe.build().production_rate == pytest.approx(0.75 * 1.6e29)
    assert more.build().production_rate == pytest.approx(0.75 * 4.0e29)
    # an explicit value switches the link off, None restores it
    fixed = recipe.replace(production_rate=1.0e29)
    assert fixed.replace(background=more.background).build().production_rate == 1.0e29
    assert_same(fixed.replace(production_rate=None).build(), recipe.build())


def test_a_recipe_does_not_change_with_the_objects_it_was_made_from():
    values = settings()
    recipe = ComaRecipe(**values)
    before = recipe.build()
    values["temperature_profile"].t0 = 10.0
    values["background"].production_rate = 1.0e25
    assert_same(recipe.build(), before)
    # nor with a coma that it built
    coma = recipe.build()
    coma.frac[:] = 0.0
    coma.props[:] = 1.0
    coma.background.production_rate = 1.0e25
    coma.nucleus.emissivity = 0.1
    assert_same(recipe.build(), before)
    assert recipe.nucleus.emissivity == 1.0
    assert recipe.molecule is WATER


def test_an_initial_solution_is_kept_as_it_was():
    solved = make_coma(**settings())
    recipe = ComaRecipe(**settings(initializer=PreviousSolutionInitializer(solved)))
    expected = solved.frac.copy()
    solved.frac[:] = 1.0 / WATER.nlevel
    assert np.array_equal(recipe.build().frac, expected)


def test_a_recipe_is_read_only_and_rejects_unknown_arguments():
    recipe = ComaRecipe(**settings())
    with pytest.raises(AttributeError):
        recipe.production_rate = 1.0e28
    with pytest.raises(TypeError, match="unknown argument 't0'.*temperature_profile"):
        recipe.replace(t0=50.0)
    with pytest.raises(TypeError, match="t0"):
        ComaRecipe(**settings(), t0=50.0)


def test_invalid_values_raise_when_the_coma_is_built():
    recipe = ComaRecipe(**settings()).replace(r_outer=1.0)
    with pytest.raises(ValueError, match="r_nucleus < r_outer"):
        recipe.build()


def test_a_recipe_builds_the_same_coma_in_another_process(tmp_path):
    recipe = ComaRecipe(**settings())
    (tmp_path / "recipe.pkl").write_bytes(pickle.dumps(recipe))
    code = ("import pickle, sys, numpy as np; "
            "coma = pickle.load(open(sys.argv[1] + '/recipe.pkl', 'rb')).build(); "
            "np.savez(sys.argv[1] + '/coma.npz', props=coma.props, frac=coma.frac)")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True, cwd=ROOT)
    coma = recipe.build()
    with np.load(tmp_path / "coma.npz") as other:
        assert np.array_equal(other["props"], coma.props)
        assert np.array_equal(other["frac"], coma.frac)


class IsothermalFlow:
    """A user-written profile: only `evaluate`."""

    def __init__(self, value):
        self.value = value

    def evaluate(self, xcell):
        return np.full_like(xcell, self.value)


def test_user_written_profiles_work_in_a_recipe():
    recipe = ComaRecipe(**settings(velocity_profile=IsothermalFlow(500.0),
                                   temperature_profile=IsothermalFlow(40.0)))
    coma = recipe.build()
    assert np.all(coma.radial_velocity == 500.0) and np.all(coma.gas_temperature == 40.0)


def test_an_argument_that_cannot_be_copied_is_named():
    profile = VelocityProfile()
    profile.lock = threading.Lock()
    with pytest.raises(TypeError, match=r"velocity_profile \(VelocityProfile\) cannot be copied"):
        ComaRecipe(**settings(velocity_profile=profile))
    make_coma(**settings(velocity_profile=profile))         # does not copy


# --- the warning about the photodissociation rate -----------------------------------


@pytest.mark.parametrize("make", [make_coma, ComaRecipe])
def test_water_rate_for_another_molecule_warns_once_at_the_call(make):
    values = settings(HDO, production_rate=1.0e27, density_profile=None)
    with pytest.warns(UserWarning, match="hdo.*1.042e-05") as record:
        made = make(**values)
    assert len(record) == 1 and record[0].filename == __file__
    if make is ComaRecipe:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            made.replace(production_rate=2.0e27).build()
        with pytest.warns(UserWarning, match="hdo") as record:
            ComaRecipe(**settings()).replace(molecule=HDO, nlevel=HDO.nlevel, density_profile=None)
        assert record[0].filename == __file__


def test_no_warning_for_water_or_with_a_density_profile():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make_coma(**settings(density_profile=None))
        make_coma(**settings(HDO, production_rate=1.0e27))
        make_coma(**settings(HDO, production_rate=1.0e27, density_profile=DensityProfile()))


@pytest.mark.parametrize("name, warns", [
    ("H2O", False), ("water", False), ("o-H2O", False), ("para-H2O", False), ("oh2o", False),
    ("ph2o@daniel", False), ("o-H2O 3 levels", False),
    ("CH2O", True), ("H2CO", True), ("H2O2", True), ("H2O+", True), ("NH2OH", True), ("HDO", True),
    ("CH2OHCHO", True), ("X", True),
])
def test_water_is_recognized_by_its_whole_name(name, warns):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        warn_default_photodissociation(SimpleNamespace(name=name), None, stacklevel=1)
    assert len(record) == warns


# --- kernels -----------------------------------------------------------------------


def test_the_sequence_with_kernels_gives_the_same_coma():
    coma = make_coma(**settings())
    xb, r_h, q_bg, xp = coma.xbound, 1.37, 1.6e29, NUMPY

    def electrons(r, v, T):
        w = kernels.electron_ramp_mean(xb, kernels.contact_surface(q_bg, 1.0, xp), xp)
        T_e = kernels.electron_temperature(w, T, 1.0e4, xp)
        return kernels.electron_density(r, v, T_e, q_bg, r_h, 1.0, 0.2, 7.0e-13, xp), T_e

    state = coma_state(
        coma.xcell,
        velocity=lambda r: kernels.velocity(r, 600.0, 1.0e4, xp),
        temperature=lambda r: kernels.temperature(r, 70.4, 2.0e3, 1.0, 0.06, xp),
        density=lambda r, v: kernels.haser_density(r, v, 0.75 * q_bg, 1.3e-5, r_h, xp),
        colliders=lambda r, v: (kernels.haser_density(r, v, q_bg, 1.042e-5, r_h, xp), v),
        electrons=electrons)
    assert np.array_equal(state.velocity, coma.radial_velocity)
    assert np.array_equal(state.temperature, coma.gas_temperature)
    assert np.array_equal(state.density, coma.total_density)
    assert np.array_equal(state.collider_density, coma.collider_density[0])
    assert np.array_equal(state.electron_density, coma.electron_density)
    assert np.array_equal(state.electron_temperature, coma.electron_temperature)


def test_no_photodissociation_is_the_free_outflow():
    r, v = np.geomspace(1.0e4, 1.0e9, 20), np.full(20, 700.0)
    free = DensityProfile(photodissociation=False).evaluate(
        r, v, production_rate=1.0e28, heliocentric_distance=1.0)
    assert np.array_equal(free, 1.0e28 / (4.0 * np.pi * r**2 * v))


def test_electron_ramp_at_its_ends():
    r_cs = 1.0e6
    assert kernels.electron_ramp(np.array([0.5, 1.0, 1.5, 2.0, 3.0]) * r_cs, r_cs, NUMPY).tolist() == [
        0.0, 0.0, 0.5, 1.0, 1.0]
    # a boundary exactly at r_cs and at 2 r_cs
    mean = kernels.electron_ramp_mean(np.array([0.5, 1.0, 2.0, 4.0]) * r_cs, r_cs, NUMPY)
    assert mean.tolist() == [0.0, 0.5, 1.0]
    T = kernels.electron_temperature(np.array([0.0, 0.5, 1.0]), np.full(3, 30.0), 1.0e4, NUMPY)
    assert T.tolist() == [30.0, 5015.0, 1.0e4]


def test_lte_populations_of_a_very_cold_coma_are_defined():
    # the lowest level of ortho-H2O lies at 34.2 K: without E - E_min, all weights underflow
    values = settings(temperature_profile=TemperatureProfile(t0=0.03, a=0.0, b=1.0))
    with np.errstate(divide="raise", invalid="raise"):
        coma = make_coma(**values)
    assert np.all(coma.frac[:, 0] == 1.0) and np.all(coma.frac[:, 1:] == 0.0)


def test_lte_does_not_depend_on_the_zero_of_energy():
    T, g = np.array([5.0, 50.0]), np.array([1.0, 3.0, 5.0])
    E = np.array([0.0, 1.0e-22, 3.0e-22])
    a, b = (Rates.boltzmann(T, g, E + offset, NUMPY) for offset in (0.0, 1.0e-21))
    assert np.allclose(a, b, rtol=1.0e-13, atol=0.0)
