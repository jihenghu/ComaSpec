"""Tests for an observer inside the coma and a beam pointed off the nucleus (design D20)."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import Nucleus
from ComaSpec.Instruments import ALMAInstrument, GaussianBeam, Instrument
from ComaSpec.RTSolvers import SphericalFormalSolver
from ComaSpec.RTSolvers.RTSolver import line_state, planck
from ComaSpec.RTSolvers.ShellRays import ShellRayTracer, SortedGrid
from ComaSpec.Tests.Unit.test_formal_solver import NU_HDO, V, alma, coma_for, hdo
from ComaSpec.Utils.Constants import h
from ComaSpec.Utils.Units import DEGREE
from ComaSpec.Utils.Validation import ValidationError

R_N, D, R_OUT = 2.0e3, 1.0e5, 1.0e7
FWHM = 0.1248 * DEGREE                                # MIRO submillimetre beam


def grid_of(coma):
    return SortedGrid(coma, coma.inner_to_outer_indices())


def hdo_line(molecule):
    return next(l for l in molecule.transitions if abs(l.nu_ul - NU_HDO) < 1e6)


# --- rays ----------------------------------------------------------------------------

def test_chords_start_at_the_observer():
    coma = coma_for(hdo(), ncell=40, r_outer=R_OUT)
    b = np.array([0.0, 1.0e3, 3.0e3, 5.0e4, 9.9e4])
    rays = ShellRayTracer.observer_rays(grid_of(coma), b, D)
    to_nucleus = np.sqrt(D**2 - b[:2]**2) - np.sqrt(R_N**2 - b[:2]**2)
    to_far_side = np.sqrt(D**2 - b[2:]**2) + np.sqrt(R_OUT**2 - b[2:]**2)
    expected = np.concatenate([to_nucleus, to_far_side])
    assert list(rays["hits"]) == [True, True, False, False, False]
    assert np.allclose(rays["s_end"], expected, rtol=1e-12)
    # the pieces add up to the same length: integrate the profile path over velocity
    y = np.linspace(-3000.0, 3000.0, 6001)
    path, _ = ShellRayTracer(n_sub=3).profile_path(grid_of(coma), np.full(coma.ncell, 200.0), rays,
                                                   np.broadcast_to(y, (b.size, y.size)))
    assert np.allclose(path.sum(axis=(1, 2)) * (y[1] - y[0]), expected, rtol=1e-6)


@pytest.mark.parametrize("distance", [R_OUT, 2.0 * R_OUT, 3.0e11])
def test_observer_outside_the_coma_gets_the_parallel_rays(distance):
    grid = grid_of(coma_for(hdo(), ncell=40, r_outer=R_OUT))
    b = np.array([0.0, 1.0e3, 5.0e4, 9.0e6])
    far, near = ShellRayTracer.observer_rays(grid, b), ShellRayTracer.observer_rays(grid, b, distance)
    assert far.keys() == near.keys()
    assert all(np.array_equal(far[key], near[key]) for key in far)


def test_impossible_rays_are_refused():
    grid = grid_of(coma_for(hdo(), ncell=40, r_outer=R_OUT))
    for distance in (0.5 * R_N, R_N):
        with pytest.raises(ValidationError, match="outside the nucleus"):
            ShellRayTracer.observer_rays(grid, np.array([0.0]), distance)
    with pytest.raises(ValidationError):
        ShellRayTracer.observer_rays(grid, np.array([D]), D)


def test_gas_in_front_is_blue_and_gas_behind_is_red():
    coma = coma_for(hdo(), ncell=40, r_outer=R_OUT)
    grid, sigma = grid_of(coma), np.full(coma.ncell, 30.0)
    rays = ShellRayTracer.observer_rays(grid, np.array([0.0, 3.0e3]), D)
    y = np.array([[+V, -V]] * 2)                       # blue-shifted, red-shifted
    path, _ = ShellRayTracer(n_sub=3).profile_path(grid, sigma, rays, y)
    blue, red = path.sum(axis=1).T
    assert blue[0] > 0 and red[0] == pytest.approx(0, abs=1e-30)      # ends on the nucleus
    assert blue[1] > 0 and red[1] > 10 * blue[1]       # the far side is R_out / D times longer


# --- formal solver -------------------------------------------------------------------

def test_isothermal_lte_coma_in_front_of_the_nucleus():
    molecule = hdo()
    nucleus = Nucleus(radius=R_N, brightness_temperature=200.0, emissivity=1.0)
    coma = coma_for(molecule, ncell=60, r_outer=R_OUT, v=1e-3, q=1.0, nucleus=nucleus)
    coma.population[:] = coma.frac * 1.0e15            # uniform and static
    line = hdo_line(molecule)
    nu = np.array([line.nu_ul])
    I, I_end = SphericalFormalSolver().intensity(coma, molecule, [line], np.array([0.0]), nu, distance=D)
    state = line_state(coma, molecule, line, background_temperature=2.725)
    tau = state.K[0] / (np.sqrt(2 * np.pi) * state.sigma_v[0]) * (D - R_N)
    assert 0.1 < tau < 20
    surface, gas = planck(line.nu_ul, 200.0), planck(line.nu_ul, 70.4)
    assert np.isclose(I_end[0, 0], surface, rtol=1e-9, atol=0.0)
    # the level energies in the data file are rounded, so S = B_nu(T) to a few 1e-6
    assert np.isclose(I[0, 0], surface * np.exp(-tau) + gas * (1 - np.exp(-tau)), rtol=1e-5, atol=0.0)


def test_optically_thin_column_seen_from_inside():
    molecule = hdo()
    q = 1.0e22
    coma = coma_for(molecule, ncell=240, r_outer=R_OUT, q=q)
    line = hdo_line(molecule)
    nu = NU_HDO + np.arange(-1.5e6, 1.5e6, 1.0e4)
    b = np.array([0.0, 3.0e3, 3.0e4])
    I, _ = SphericalFormalSolver(background_temperature=0.0).intensity(coma, molecule, [line], b, nu,
                                                                       distance=D)
    per_molecule = h * line.nu_ul / (4 * np.pi) * line.A_ul * coma.frac[0][line.level_upper]
    s = b[1:]
    column = q / (4 * np.pi * V) * np.concatenate([
        [1 / R_N - 1 / D],                             # n ~ 1/r² from the nucleus to the observer
        (np.arctan(np.sqrt(D**2 - s**2) / s) + np.arctan(np.sqrt(R_OUT**2 - s**2) / s)) / s])
    assert np.allclose(I.sum(axis=1) * 1.0e4, per_molecule * column, rtol=1e-2, atol=0.0)


def test_solve_uses_the_distance_of_the_instrument():
    molecule = hdo()
    coma = coma_for(molecule, ncell=60, r_outer=R_OUT, q=1.0e26)
    instrument = ALMAInstrument(distance=D, beam=GaussianBeam(bmaj=FWHM), flux_recovery=1.0,
                                spectral_windows=alma().spectral_windows)
    solver = SphericalFormalSolver()
    sol = solver.solve(coma, molecule, instrument).metadata["formal_solution"]
    args = (coma, molecule, [hdo_line(molecule)], sol.impact_parameter, sol.frequency)
    inside, _ = solver.intensity(*args, distance=D)
    outside, _ = solver.intensity(*args)
    assert np.array_equal(sol.intensity, inside)
    assert not np.allclose(inside, outside, rtol=1e-3, atol=0)


# --- beam and sky quadrature -----------------------------------------------------------

class Probe(Instrument):
    """The geometry of an instrument, without a detector."""

    def model_frequencies(self, *args, **kwargs):
        raise NotImplementedError

    def observe(self, *args, **kwargs):
        raise NotImplementedError


def sky_integral(instrument, f, n_rho=3000, n_phi=1500):
    """``∫ B f(b) dOmega`` by a midpoint sum over the sky, polar about the beam centre."""

    beam, offset = instrument.beam, instrument.pointing_offset
    rho = (np.arange(n_rho) + 0.5) * beam.extent / n_rho
    phi = (np.arange(n_phi) + 0.5) * np.pi / n_phi      # the other half is its mirror image
    sin_rho = np.sin(rho)[:, None]
    # unit vectors; the nucleus is along z and the beam centre in the x-z plane
    x = sin_rho * np.cos(phi) * np.cos(offset) + np.cos(rho)[:, None] * np.sin(offset)
    y = sin_rho * np.sin(phi)
    b = instrument.distance * np.hypot(x, y)
    B = np.exp(-4 * np.log(2) * (rho / beam.bmaj) ** 2)
    return (f(b).sum(axis=1) * B * np.sin(rho)).sum() * 2 * (beam.extent / n_rho) * (np.pi / n_phi)


LIMB = np.arcsin(R_N / D)
CASES = {
    "inside the nucleus": (FWHM, 0.0),
    "inside, off centre": (FWHM, 0.5 * LIMB),
    "across the limb": (FWHM, LIMB),
    "off the limb": (FWHM, 2.0 * LIMB),
    "wide, on the nucleus": (2.0 * DEGREE, 0.0),
    "wide, across the limb": (2.0 * DEGREE, LIMB),
    "far off the nucleus": (FWHM, 60.0 * DEGREE),
}


@pytest.mark.parametrize("fwhm, offset", CASES.values(), ids=CASES.keys())
def test_quadrature_matches_a_sum_over_the_sky(fwhm, offset):
    probe = Probe(distance=D, beam=GaussianBeam(bmaj=fwhm), pointing_offset=offset)
    q = probe.sky_quadrature(r_min=R_N)
    b = q.impact_parameter
    assert np.all(np.diff(b) > 0) and np.all(b < D)
    assert np.isclose(q.weight.sum(), sky_integral(probe, np.ones_like), rtol=1e-4, atol=0.0)
    assert np.isclose(q.weight.sum(), probe.beam.solid_angle, rtol=1e-3, atol=0.0)

    def brightness(b):                                 # a bright nucleus in a 1/b coma
        return np.where(b < R_N, 3.0, R_N / np.maximum(b, R_N))
    assert np.isclose(q.weight @ brightness(b), sky_integral(probe, brightness), rtol=1e-3, atol=0.0)


@pytest.mark.parametrize("fwhm, offset", CASES.values(), ids=CASES.keys())
def test_quadrature_converges_with_the_number_of_rays(fwhm, offset):
    probe = Probe(distance=D, beam=GaussianBeam(bmaj=fwhm), pointing_offset=offset)

    def flux(n_ray):
        q = probe.sky_quadrature(r_min=R_N, n_ray=n_ray)
        return q.weight @ np.where(q.impact_parameter < R_N, 3.0, R_N / q.impact_parameter)
    reference = flux(256)
    assert np.isclose(flux(64), reference, rtol=1e-6, atol=0.0)
    assert abs(flux(64) - reference) <= abs(flux(8) - reference)


def test_quadrature_is_cut_at_the_outer_coma():
    probe = Probe(distance=10 * R_OUT, beam=GaussianBeam(bmaj=5.0 * DEGREE), pointing_offset=4.0 * DEGREE)
    q = probe.sky_quadrature(r_min=R_N, r_max=R_OUT)
    assert q.impact_parameter.max() < R_OUT and q.metadata["truncated_by_r_max"]
    away = Probe(distance=10 * R_OUT, beam=GaussianBeam(bmaj=FWHM), pointing_offset=20.0 * DEGREE)
    with pytest.raises(ValidationError, match="misses the coma"):
        away.sky_quadrature(r_min=R_N, r_max=R_OUT)


def test_pointing_that_cannot_be_handled_is_refused():
    elliptical = Probe(distance=D, beam=GaussianBeam(bmaj=FWHM, bmin=0.8 * FWHM), pointing_offset=LIMB)
    with pytest.raises(ValidationError, match="elliptical"):
        elliptical.sky_quadrature(r_min=R_N)
    for offset in (-LIMB, 90.0 * DEGREE, np.nan):
        with pytest.raises(ValidationError):
            Probe(distance=D, beam=GaussianBeam(bmaj=FWHM), pointing_offset=offset)
