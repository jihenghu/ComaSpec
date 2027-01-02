"""Tests for `MIROInstrument`, its windows and the boxcar channel response."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import Nucleus
from ComaSpec.Instruments import MIRO_BANDS, Instrument, MIROInstrument, SpectralWindow, miro_window
from ComaSpec.Instruments.MIROInstrument import MIRO_BEAM_FWHM
from ComaSpec.RTSolvers import SphericalFormalSolver
from ComaSpec.RTSolvers.RTSolver import planck
from ComaSpec.Spectroscopy import Lamda
from ComaSpec.Tests.Unit.test_formal_solver import coma_for
from ComaSpec.Utils.Constants import h, k_B
from ComaSpec.Utils.Units import ARCSEC
from ComaSpec.Utils.Validation import ValidationError

R_N, T_SURF = 2.0e3, 180.0
WATER = Lamda.read_molecule("oh2o@daniel.dat")
LINE = next(line for line in WATER.transitions if abs(line.nu_ul - 556.936e9) < 1e6)
WINDOW = miro_window("H2_16O", nu_ref=LINE.nu_ul)


def antenna_temperature(nu, T):
    """Of a blackbody filling the beam (Lee et al. 2011, Eq. 8)."""
    x = h * nu / k_B
    return x / np.expm1(x / T)


def observe(*, q=1.0e24, empty=False, distance=1.0e5, r_outer=1.0e7, **kwargs):
    coma = coma_for(WATER, ncell=40, q=q, r_nucleus=R_N, r_outer=r_outer, T=40.0, background=False,
                    nucleus=Nucleus(radius=R_N, brightness_temperature=T_SURF, emissivity=1.0))
    if empty:
        coma.population[:] = 0.0
    kwargs.setdefault("spectral_windows", WINDOW)
    instrument = MIROInstrument(distance=distance, **kwargs)
    return SphericalFormalSolver(n_ray=32).solve(coma, WATER, instrument, lines=[LINE])


# --- channels ------------------------------------------------------------------------

def test_boxcar_channel():
    window = SpectralWindow.from_axis(crval=557.0e9, cdelt=44.0e3, nchan=64, nu_ref=557.0e9,
                                      window_function="boxcar")
    assert np.isclose(window.resolution, 44.0e3, rtol=1e-3)
    assert np.isclose(window.effective_bandwidth, 44.0e3, rtol=1e-2)
    nu = window.model_frequencies(oversample=5)
    for grid in (nu, nu + 0.37 * (nu[1] - nu[0])):     # nodes need not sit on the channel centres
        W, info = window.channel_weights(grid)
        assert np.allclose(W.sum(axis=1), 1.0) and info["max_renormalization"] < 1e-6
        # a straight line is averaged to its value at the channel centre
        assert np.allclose(W @ (grid - 557.0e9), window.frequency - 557.0e9, atol=0.03 * 44.0e3)
    # channels are adjacent and do not overlap: the interior of the band is counted once
    W, _ = window.channel_weights(nu)
    inside = (nu > window.frequency[1]) & (nu < window.frequency[-2])
    assert np.allclose(W[:, inside].sum(axis=0), 1.0 / 5.0)


@pytest.mark.parametrize("band", MIRO_BANDS)
def test_band_windows(band):
    window = miro_window(band)
    rest, (v_lo, v_hi) = MIRO_BANDS[band]
    assert window.name == band and window.nu_ref == rest
    assert np.isclose(window.channel_width, 44.0e3) and np.all(np.diff(window.velocity) > 0)
    assert v_lo <= window.velocity[0] < v_lo + 25 and v_hi - 25 < window.velocity[-1] <= v_hi
    assert np.isclose(np.abs(window.velocity).min(), 0.0, atol=1e-6)


def test_default_instrument_has_all_bands():
    miro = MIROInstrument(distance=1.0e5)
    assert isinstance(miro, Instrument) and np.isclose(miro.beam.bmaj / ARCSEC, 450.0)
    assert [w.name for w in miro.spectral_windows] == list(MIRO_BANDS)
    with pytest.raises(ValidationError, match="name the one"):
        miro.spectral_window()
    with pytest.raises(ValidationError, match="no MIRO band"):
        miro_window("HDO")


# --- antenna temperature -----------------------------------------------------------------

def test_blackbody_filling_the_beam():
    spectrum = observe(empty=True)
    expected = antenna_temperature(WINDOW.frequency, T_SURF)
    assert spectrum.ta.shape == spectrum.ta_continuum.shape == WINDOW.frequency.shape
    assert np.allclose(spectrum.ta_continuum, expected, rtol=1e-5)
    assert np.array_equal(spectrum.ta, np.zeros(WINDOW.nchan))
    assert antenna_temperature(LINE.nu_ul, 38.0) == pytest.approx(26.0, abs=0.2)    # quoted by Lee


def test_nucleus_smaller_than_the_beam_is_diluted():
    distance = 2.0e6
    spectrum = observe(empty=True, distance=distance)
    filled = 1.0 - np.exp(-4 * np.log(2) * (R_N / distance / MIRO_BEAM_FWHM) ** 2)
    cmb = antenna_temperature(LINE.nu_ul, 2.725)
    expected = filled * antenna_temperature(WINDOW.frequency, T_SURF) + (1 - filled) * cmb
    assert 0.1 < filled < 0.5
    assert np.allclose(spectrum.ta_continuum, expected, rtol=1e-5)


def test_background_beyond_the_coma_is_kept():
    # a coma much smaller than the beam: most of the beam sees the sky past it
    miro = MIROInstrument(distance=1.0e9, spectral_windows=WINDOW)
    q = miro.sky_quadrature(r_min=R_N, r_max=1.0e5)
    nu = miro.model_frequencies()
    sky = np.broadcast_to(planck(nu, 50.0), (q.nray, nu.size))
    spectrum = miro.observe(np.zeros_like(sky), quadrature=q, nu=nu, boundary=sky)
    assert q.metadata["truncated_by_r_max"]
    assert np.allclose(spectrum.ta_continuum, antenna_temperature(WINDOW.frequency, 50.0), rtol=1e-6)


def test_line_vanishes_far_from_its_centre_and_absorbs_the_nucleus():
    spectrum = observe(q=1.0e24)
    far = np.abs(spectrum.velocity) > 2500
    assert np.all(np.abs(spectrum.ta[far]) < 1e-6)
    deepest = np.argmin(spectrum.ta)
    assert spectrum.ta[deepest] < -50 and -600 < spectrum.velocity[deepest] < -200   # v = 423 m/s
    total = spectrum.ta + spectrum.ta_continuum
    assert np.all(total > 0)


def test_beam_efficiency_scales_the_antenna_temperature():
    full, part = observe(), observe(beam_efficiency=0.9)
    assert np.allclose(part.ta, 0.9 * full.ta) and np.allclose(part.ta_continuum, 0.9 * full.ta_continuum)
    assert np.allclose(part.tb, full.ta)


def test_error_beam():
    distance, f = 1.0e5, 0.03
    plain = observe(empty=True)
    spectrum = observe(empty=True, error_beam_fraction=f)
    # the nucleus fills the main beam and part of the wide one
    seen = 1.0 - np.exp(-4 * np.log(2) * (np.arcsin(R_N / distance) / (10 * MIRO_BEAM_FWHM)) ** 2)
    assert 0.5 < seen < 0.95
    expected = (1 - f + f * seen) * plain.ta_continuum
    assert np.allclose(spectrum.ta_continuum, expected, rtol=1e-4)
    miro = MIROInstrument(distance=distance, spectral_windows=WINDOW, error_beam_fraction=f)
    q = miro.sky_quadrature(r_min=R_N)
    assert np.all(np.diff(q.impact_parameter) >= 0)
    assert np.isclose(q.weight.sum(), miro.beam.solid_angle, rtol=1e-4, atol=0.0)


@pytest.mark.parametrize("options", [
    dict(beam_efficiency=0.0), dict(beam_efficiency=1.1), dict(error_beam_fraction=1.0),
    dict(error_beam_fraction=-0.1), dict(error_beam_fraction=0.03, error_beam_ratio=1.0),
    dict(error_beam_fraction=0.03, pointing_offset=np.radians(88.0)), dict(spectral_windows=[]),
    dict(spectral_windows=[WINDOW, WINDOW]),
])
def test_bad_settings_are_refused(options):
    with pytest.raises(ValidationError):
        MIROInstrument(distance=1.0e5, **options)
