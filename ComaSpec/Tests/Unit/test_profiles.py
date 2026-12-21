"""Unit tests for the Profiles/ models, ComaFactory, and PopulationInitializer."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core.ComaFactory import ComaFactory, make_coma
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.ElectronProfile import ElectronProfile
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.Populations.PopulationInitializer import (
    GroundStateInitializer,
    LTEInitializer,
    PreviousSolutionInitializer,
)
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Utils.Constants import k_B
from ComaSpec.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL, NPROPS


def test_velocity_tanh_positive_increasing_bounded():
    r = np.geomspace(1e3, 1e7, 30)
    v = VelocityProfile(v_terminal=750.0, scale=1.5e5).evaluate(r)
    assert np.all(v > 0.0) and np.all(np.isfinite(v))
    assert np.all(np.diff(v) >= 0.0)                 # accelerates outward
    assert v[-1] <= 750.0 and np.isclose(v[-1], 750.0, rtol=1e-3)   # -> terminal


def test_density_inverse_square_free_outflow():
    r = np.array([1.0e3, 2.0e3])
    v = np.array([700.0, 700.0])
    n = DensityProfile(photodissociation=False).evaluate(
        r, v, production_rate=1.0e28, heliocentric_distance=1.5)
    assert np.isclose(n[1], n[0] / 4.0, rtol=1e-12)


def test_density_photodissociation_matches_formula():
    """Haser attenuation is measured from the nucleus centre, not its surface."""

    r = np.array([1.0e3, 5.0e5])
    v = np.full_like(r, 700.0)
    beta, q, r_h, r_nucleus = 1.042e-5, 1.0e28, 1.5, 1.0e3
    n = DensityProfile(beta=beta, photodissociation=True).evaluate(
        r, v, production_rate=q, heliocentric_distance=r_h, r_nucleus=r_nucleus)
    expected = q / (4 * np.pi * r**2 * v) * np.exp(-(beta / r_h**2) * r / v)
    assert np.allclose(n, expected, rtol=1e-12)

    # The exponent does not reset at the nucleus surface, so even the innermost
    # cell is already (very slightly) attenuated below the free-outflow limit.
    free_outflow = q / (4 * np.pi * r**2 * v)
    assert np.all(n < free_outflow)
    assert np.allclose(n / free_outflow, np.exp(-(beta / r_h**2) * r / v), rtol=1e-12)


def test_density_attenuation_does_not_depend_on_r_nucleus():
    """`r_nucleus` bounds the grid; it does not enter the attenuation."""

    r = np.array([2.0e3, 5.0e5])
    v = np.full_like(r, 700.0)
    profile = DensityProfile()
    common = dict(production_rate=1.0e28, heliocentric_distance=1.5)

    assert np.allclose(
        profile.evaluate(r, v, r_nucleus=1.0e3, **common),
        profile.evaluate(r, v, r_nucleus=2.0e3, **common),
        rtol=0.0,
    )


def test_density_rejects_zero_velocity():
    with pytest.raises(ValueError):
        DensityProfile().evaluate(np.array([1e3]), np.array([0.0]),
                                  production_rate=1e28, heliocentric_distance=1.5)


def test_temperature_inverse_distance_positive_decreasing():
    r = np.geomspace(1e3, 1e6, 20)
    T = TemperatureProfile(t0=150.0, r0=2.0e3, a=1.0, b=0.0).evaluate(r)
    assert np.all(T > 0.0)
    assert np.all(np.diff(T) < 0.0)                  # cools outward
    assert np.allclose(T, 150.0 * (2.0e3 / r))       # pure 1/r with b=0


def test_profile_outputs_are_vectorized_float64_c_arrays():
    r = np.geomspace(1e3, 1e6, 12)
    v = VelocityProfile().evaluate(r)
    T = TemperatureProfile().evaluate(r)
    n = DensityProfile(photodissociation=False).evaluate(
        r, v, production_rate=1e28, heliocentric_distance=1.5)
    n_e, t_e = ElectronProfile().evaluate(
        xcell=r, velocity=v, temperature=T,
        production_rate=1e28, heliocentric_distance=1.5)

    for values in (v, T, n, n_e, t_e):
        assert values.shape == r.shape
        assert values.dtype == np.float64
        assert values.flags["C_CONTIGUOUS"]
        assert np.all(np.isfinite(values))


def test_electron_biver_temperature_regimes_and_positive_density():
    r = np.geomspace(1e3, 1e6, 60)
    q, r_h, t_emax = 1.0e28, 1.5, 1.0e4
    v = VelocityProfile().evaluate(r)
    T = TemperatureProfile().evaluate(r)
    n_e, t_e = ElectronProfile(t_emax=t_emax).evaluate(
        xcell=r, velocity=v, temperature=T,
        production_rate=q, heliocentric_distance=r_h)
    assert np.all(n_e > 0.0) and np.all(np.isfinite(n_e))
    r_cs = 1.125e6 * (1e-29 * q) ** 0.75
    inner, outer = r < r_cs, r >= 2.0 * r_cs
    assert inner.any() and outer.any()
    assert np.allclose(t_e[inner], T[inner])         # thermalized with neutrals inside
    assert np.allclose(t_e[outer], t_emax)           # hot plateau outside


def test_electron_scaling_factors_x_ne_and_x_re():
    r = np.geomspace(1e3, 1e9, 80)
    q, r_h = 1.0e29, 1.0
    v = VelocityProfile().evaluate(r)
    T = TemperatureProfile().evaluate(r)
    kw = dict(xcell=r, velocity=v, temperature=T, production_rate=q, heliocentric_distance=r_h)
    floor = 5.0e6 * r_h**-2

    default = ElectronProfile()
    assert (default.x_re, default.x_ne) == (1.0, 1.0)

    # x_ne scales the ionospheric term only; the solar-wind floor is unscaled
    n_1, t_1 = ElectronProfile(x_ne=1.0).evaluate(**kw)
    n_02, t_02 = ElectronProfile(x_ne=0.2).evaluate(**kw)
    assert np.allclose(t_02, t_1)
    assert np.allclose(n_02 - floor, 0.2 * (n_1 - floor), rtol=1e-12)
    n_0, _ = ElectronProfile(x_ne=0.0).evaluate(**kw)
    assert np.allclose(n_0, floor)

    # x_re moves the contact surface (and the recombination scale) outward
    x_re = 2.0
    _, t_e = ElectronProfile(x_re=x_re).evaluate(**kw)
    r_cs = x_re * 1.125e6 * (1e-29 * q) ** 0.75
    inner, outer = r < r_cs, r >= 2.0 * r_cs
    assert inner.any() and outer.any()
    assert np.allclose(t_e[inner], T[inner])
    assert np.allclose(t_e[outer], 1.0e4)

    for bad in (dict(x_re=0.0), dict(x_re=np.nan), dict(x_ne=-0.1), dict(x_ne=np.inf)):
        with pytest.raises(ValueError):
            ElectronProfile(**bad)


def test_comafactory_builds_valid_coma():
    coma = make_coma(ncell=8, r_nucleus=1e3, r_outer=1e6,
                     production_rate=1e28, heliocentric_distance=1.5, nlevel=2)
    assert coma.props.shape == (NPROPS, 8)
    assert coma.props.flags["C_CONTIGUOUS"] and coma.props.dtype == np.float64
    assert np.all(coma.props[ITEMP] > 0.0)
    assert np.all(coma.props[IDEN] > 0.0)
    assert np.all(coma.props[IVEL] > 0.0)
    assert np.all(coma.props[IELE] > 0.0)
    assert np.all(coma.props[ITEL] > 0.0)
    assert np.all(np.diff(coma.xbound) > 0.0)
    assert np.all((coma.xbound[:-1] < coma.xcell) & (coma.xcell < coma.xbound[1:]))
    assert np.allclose(coma.frac[:, 0], 1.0)
    assert np.allclose(coma.population.sum(axis=1), coma.props[IDEN])
    assert coma.validate() is coma


def test_ground_state_initializer():
    coma = make_coma(ncell=4, r_nucleus=1e3, r_outer=1e6, production_rate=1e28,
                     heliocentric_distance=1.5, nlevel=2, initializer=GroundStateInitializer())
    assert np.allclose(coma.frac[:, 0], 1.0)
    assert np.allclose(coma.frac[:, 1], 0.0)
    assert np.allclose(coma.population.sum(axis=1), coma.props[IDEN])


def test_lte_initializer_recovers_boltzmann():
    molecule = Water()
    coma = ComaFactory(initializer=LTEInitializer()).build(
        ncell=5, r_nucleus=1e3, r_outer=1e6, production_rate=1e28,
        heliocentric_distance=1.5, nlevel=2, molecule=molecule)
    line = molecule.transitions[0]
    lo, up = line.level_lower, line.level_upper
    ratio = coma.frac[:, up] / coma.frac[:, lo]
    expected = (line.g_upper / line.g_lower) * np.exp(-(line.E_upper - line.E_lower) / (k_B * coma.gas_temperature))
    assert np.allclose(ratio, expected, rtol=1e-12)
    assert np.allclose(coma.frac.sum(axis=1), 1.0)
    assert np.allclose(coma.population.sum(axis=1), coma.props[IDEN])
    assert coma.validate() is coma


def test_previous_solution_initializer_reuses_fractions_with_current_density():
    previous = make_coma(ncell=4, r_nucleus=1e3, r_outer=1e6, production_rate=1e28,
                         heliocentric_distance=1.5, nlevel=2,
                         initializer=GroundStateInitializer(ground_level=1))
    coma = make_coma(ncell=4, r_nucleus=1e3, r_outer=1e6, production_rate=2e28,
                     heliocentric_distance=1.5, nlevel=2,
                     initializer=PreviousSolutionInitializer(previous))

    assert np.allclose(coma.frac, previous.frac)
    assert np.allclose(coma.population.sum(axis=1), coma.props[IDEN])
    assert not np.allclose(coma.population, previous.population)
    assert coma.validate() is coma


def test_previous_solution_initializer_rejects_shape_mismatch():
    frac = np.full((3, 2), 0.5, dtype=np.float64)
    with pytest.raises(ValueError, match="match coma shape"):
        make_coma(ncell=4, r_nucleus=1e3, r_outer=1e6, production_rate=1e28,
                  heliocentric_distance=1.5, nlevel=2,
                  initializer=PreviousSolutionInitializer(frac=frac))


# --- issue #20: the T_e ramp averaged over each radial cell -------------------------------

def _log_grid(r_in, r_out, ncell):
    xbound = np.geomspace(r_in, r_out, ncell + 1)
    return np.sqrt(xbound[:-1] * xbound[1:]), xbound


def test_electron_cell_mean_of_the_ramp_is_exact():
    r_cs = 3.0e4
    xb = np.array([1.0e4, 2.0e4, 3.0e4, 3.5e4, 5.0e4, 6.0e4, 7.0e4, 9.0e4])
    got = ElectronProfile.ramp_fraction_cell_mean(xb, r_cs)
    fine = [np.mean(ElectronProfile.ramp_fraction(np.linspace(a, b, 200001), r_cs))
            for a, b in zip(xb[:-1], xb[1:])]
    assert np.allclose(got, fine, atol=1e-6)
    assert got[0] == got[1] == 0.0                              # wholly inside r_cs
    assert got[-1] == 1.0                                       # wholly beyond 2 r_cs
    assert np.isclose(got[3], (0.5 * (3.5e4 + 5.0e4) - r_cs) / r_cs)  # wholly on the ramp: midpoint


def test_electron_point_values_without_boundaries_or_when_switched_off():
    xcell, xbound = _log_grid(2.0e3, 5.0e8, 100)
    kw = dict(xcell=xcell, velocity=600.0, temperature=TemperatureProfile().evaluate(xcell),
              production_rate=4.4e25, heliocentric_distance=3.6)
    point = ElectronProfile().evaluate(**kw)
    off = ElectronProfile(cell_average=False).evaluate(**kw, xbound=xbound)
    avg = ElectronProfile().evaluate(**kw, xbound=xbound)
    assert all(np.array_equal(a, b) for a, b in zip(point, off))
    r_cs = 1.125e6 * (1e-29 * 4.4e25) ** 0.75
    away = (xbound[1:] <= r_cs) | (xbound[:-1] >= 2.0 * r_cs)   # cells that miss the ramp
    assert away.any() and not away.all()
    assert np.array_equal(avg[1][away], point[1][away])
    changed = np.abs(avg[1] / point[1] - 1.0) > 0.0                # only cells that meet the ramp change
    assert np.array_equal(changed, ~away)


def test_electron_temperature_is_smooth_in_production_rate_with_cell_averaging():
    """The slope of T_e(ln Q) at a cell centre jumps where r_cs or 2 r_cs crosses it; the cell mean has no jump."""
    xcell, xbound = _log_grid(2.0e3, 5.0e8, 100)
    T = TemperatureProfile().evaluate(xcell)
    h = 1.0e-3
    lnq = np.log(4.4e25) + np.arange(-0.4, 0.4, h)

    def te(q, **extra):
        return ElectronProfile().evaluate(xcell=xcell, velocity=600.0, temperature=T,
                                          production_rate=q, heliocentric_distance=3.6, **extra)[1]

    def worst_slope_jump(**extra):
        t = np.array([te(np.exp(x), **extra) for x in lnq])
        slope = np.diff(t, axis=0) / h
        scale = np.max(np.abs(slope))
        return np.max(np.abs(np.diff(slope, axis=0))) / scale

    assert worst_slope_jump() > 0.2                  # point values: kinks, O(1) of the slope per step
    assert worst_slope_jump(xbound=xbound) < 0.05    # cell means: slope changes by O(h) per step


def test_electron_rejects_bad_boundaries():
    xcell, xbound = _log_grid(2.0e3, 5.0e8, 10)
    kw = dict(xcell=xcell, velocity=600.0, temperature=50.0, production_rate=1e26, heliocentric_distance=3.6)
    for bad in (xbound[:-1], xbound[::-1], np.where(np.arange(11) == 3, np.nan, xbound),
                np.r_[xbound[0], xbound[2], xbound[2:]]):
        with pytest.raises(ValueError):
            ElectronProfile().evaluate(**kw, xbound=bad)


def test_make_coma_cell_averages_and_accepts_electron_models_without_boundaries():
    from ComaSpec.Core.ComaFactory import make_coma

    class PointElectrons:                            # a user model with the old signature
        def evaluate(self, *, xcell, velocity, temperature, production_rate, heliocentric_distance):
            return ElectronProfile(cell_average=False).evaluate(
                xcell=xcell, velocity=velocity, temperature=temperature,
                production_rate=production_rate, heliocentric_distance=heliocentric_distance)

    kw = dict(production_rate=4.4e25, heliocentric_distance=3.6, r_nucleus=2.0e3, r_outer=5.0e8, ncell=100,
              nlevel=2)
    coma = make_coma(**kw)
    old = make_coma(electron_profile=PointElectrons(), **kw)
    want = ElectronProfile().evaluate(xcell=coma.xcell, xbound=coma.xbound, velocity=coma.radial_velocity,
                                      temperature=coma.gas_temperature, production_rate=4.4e25,
                                      heliocentric_distance=3.6)[1]
    assert np.array_equal(coma.electron_temperature, want)
    assert not np.array_equal(coma.electron_temperature, old.electron_temperature)
