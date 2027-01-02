"""Tests for the instrument layer: beam, spectral window, ALMA image-cube model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ComaSpec.Core.Observer import Observer
from ComaSpec.Instruments import (
    ALMAInstrument,
    GaussianBeam,
    Instrument,
    SkyQuadrature,
    SpectralWindow,
    read_fits_header,
)
from ComaSpec.Results.Spectrum import Spectrum
from ComaSpec.Utils.Constants import c, k_B
from ComaSpec.Utils.Units import ARCSEC, AU, DEGREE, JANSKY
from ComaSpec.Utils.Validation import ValidationError

# Salazar Manzano et al. (2026), Extended Data Table 1, 4 November 2025
DELTA = 2.24 * AU
NU_HDO = 241.561550e9
CUBE_B6 = (Path(__file__).resolve().parents[3] / "examples" / "ALMA_3IATLAS" / "casa_nov4"
           / "nov4.b6.spw28.cube.natural.fits")


def band6_window(nchan=64, **kwargs):
    kwargs.setdefault("channel_average", 2)
    return SpectralWindow.from_axis(crval=NU_HDO - 32 * 244140.625, cdelt=244140.625, nchan=nchan,
                                    nu_ref=NU_HDO, name="spw28", **kwargs)


# --- GaussianBeam -------------------------------------------------------------------

def test_gaussian_beam_peak_fwhm_and_solid_angle():
    beam = GaussianBeam.from_arcsec(5.94, 4.65, 76.6)
    major = np.array([np.sin(beam.bpa), np.cos(beam.bpa)])     # (east, north)
    minor = np.array([np.cos(beam.bpa), -np.sin(beam.bpa)])
    assert beam.response(0.0, 0.0) == 1.0
    assert np.isclose(beam.response(*(0.5 * beam.bmaj * major)), 0.5)
    assert np.isclose(beam.response(*(0.5 * beam.bmin * minor)), 0.5)

    t = np.linspace(-4, 4, 1601) * beam.bmaj
    X, Y = np.meshgrid(t, t)
    numeric = beam.response(X, Y).sum() * (t[1] - t[0]) ** 2
    assert np.isclose(numeric, beam.solid_angle, rtol=1e-6, atol=0.0)
    assert np.isclose(beam.solid_angle, np.pi * beam.bmaj * beam.bmin / (4 * np.log(2)), atol=0.0)


def test_radial_response_is_the_azimuthal_average():
    beam = GaussianBeam.from_arcsec(5.94, 4.65, 30.0)
    theta = np.array([0.0, 1.0, 3.0, 6.0, 10.0]) * ARCSEC
    phi = np.linspace(0.0, 2 * np.pi, 4001)[:-1]
    brute = beam.response(theta[:, None] * np.sin(phi), theta[:, None] * np.cos(phi)).mean(axis=1)
    assert np.allclose(beam.radial_response(theta), brute, rtol=1e-10, atol=1e-300)
    assert beam.radial_response(beam.extent) < 1e-9


def test_gaussian_beam_rejects_bad_widths():
    with pytest.raises(ValidationError):
        GaussianBeam(bmaj=1e-5, bmin=2e-5)
    with pytest.raises(ValidationError):
        GaussianBeam(bmaj=-1e-5)


# --- SpectralWindow -----------------------------------------------------------------

@pytest.mark.parametrize("width, resolution, effective_bw", [
    (244140.625, 282226.5625, 390625.0),     # Band 6 spw28/30, measurement set
    (122070.3125, 141113.28125, 195312.5),   # Band 5 spw26/28
])
def test_hanning_two_channel_average_matches_alma_measurement_set(width, resolution, effective_bw):
    window = SpectralWindow.from_axis(crval=240e9, cdelt=width, nchan=16, nu_ref=240e9,
                                      window_function="hanning", channel_average=2)
    assert np.isclose(window.native_width, width / 2)
    assert np.isclose(window.resolution, resolution, rtol=1e-3)
    assert np.isclose(window.effective_bandwidth, effective_bw, rtol=1e-3)


def test_single_channel_responses():
    hanning = SpectralWindow.from_axis(crval=240e9, cdelt=1e5, nchan=8, nu_ref=240e9)
    uniform = SpectralWindow.from_axis(crval=240e9, cdelt=1e5, nchan=8, nu_ref=240e9,
                                       window_function="uniform")
    assert np.isclose(hanning.resolution, 2.0e5, rtol=1e-3)
    assert np.isclose(hanning.effective_bandwidth, 8.0 / 3.0 * 1e5, rtol=1e-3)
    assert np.isclose(uniform.resolution, 1.2067e5, rtol=1e-3)
    dnu = np.linspace(-300, 300, 600001) * 1e5
    assert np.isclose(hanning.channel_response(dnu).sum() * (dnu[1] - dnu[0]), 1.0, atol=1e-5)


def test_window_axes_and_subwindow():
    window = band6_window(rms=0.021)
    assert window.nchan == 64
    assert np.isclose(window.channel_width, 244140.625)
    k0 = np.argmin(np.abs(window.frequency - NU_HDO))
    assert np.isclose(window.velocity[k0], 0.0, atol=1e-6)
    # radio convention: higher frequency, negative velocity
    assert np.all(np.diff(window.velocity) < 0)
    assert np.isclose(window.velocity[k0 + 1], -c * 244140.625 / NU_HDO)

    sub = window.subwindow(NU_HDO - 1e6, NU_HDO + 1e6)
    assert sub.nchan == 9 and sub.rms == 0.021 and sub.channel_average == 2
    with pytest.raises(ValidationError):
        SpectralWindow(frequency=[1e9, 2e9, 4e9], nu_ref=1e9)


def test_channel_weights_rows_sum_to_one_and_require_coverage():
    window = band6_window(nchan=16)
    nu = window.model_frequencies(oversample=8)
    W, info = window.channel_weights(nu)
    assert W.shape == (16, nu.size)
    assert np.allclose(W.sum(axis=1), 1.0)
    assert info["max_renormalization"] < 1e-3
    with pytest.raises(ValidationError):
        window.channel_weights(nu[20:-20])


def test_channel_reproduces_a_flat_spectrum_and_conserves_line_area():
    window = band6_window(nchan=64)
    nu = window.model_frequencies(oversample=64)
    W, _ = window.channel_weights(nu)
    assert np.allclose(W @ np.ones_like(nu), 1.0)
    # a line much narrower than a channel: the channel sum keeps its area
    sigma = 0.02 * window.channel_width
    line = np.exp(-0.5 * ((nu - NU_HDO) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    S = W @ line
    assert np.isclose(S.sum() * window.channel_width, 1.0, rtol=1e-3)
    # ... spread by the response: at a channel centre the channel keeps
    # 2 R_native(1/2) = 0.849 of the area, each neighbour R_native(3/2) + R_native(5/2) = 0.073
    k = np.argmax(S)
    assert np.isclose(window.frequency[k], NU_HDO)
    share = S * window.channel_width
    assert np.isclose(share[k], 0.8488, rtol=2e-3)
    assert np.allclose(share[[k - 1, k + 1]], 0.0727, rtol=2e-2)


# --- Instrument / sky quadrature --------------------------------------------------------

def paper_band6(**kwargs):
    kwargs.setdefault("flux_recovery", 0.62)
    return ALMAInstrument(distance=DELTA, beam=GaussianBeam.from_arcsec(5.94, 4.65, 76.6),
                          spectral_windows=band6_window(rms=0.021), **kwargs)


def test_alma_instrument_is_an_observer_and_reproduces_paper_geometry():
    b6 = paper_band6()
    assert isinstance(b6, Instrument) and isinstance(b6, Observer)
    # Extended Data Table 1: 5.94" x 4.65" -> 9649 x 7554 km; 8.81" x 7.45" -> 14312 x 12102 km
    assert np.allclose(b6.projected([b6.beam.bmaj, b6.beam.bmin]) / 1e3, [9649, 7554], rtol=5e-4)
    b5 = GaussianBeam.from_arcsec(8.81, 7.45)
    assert np.allclose(np.array([b5.bmaj, b5.bmin]) * DELTA / 1e3, [14312, 12102], rtol=5e-4)
    # Methods: effective radius 3 sigma of BMEAN = 5.26" -> ~11,000 km
    assert np.isclose(3 * GaussianBeam.from_arcsec(5.26).bmean / 2.3548 * DELTA / 1e3, 10_900, rtol=0.01)


def test_quadrature_integrates_constant_and_inverse_radius_brightness():
    b6 = paper_band6()
    q = b6.sky_quadrature(r_min=2.0e3, n_ray=64)
    assert isinstance(q, SkyQuadrature) and q.nray == 68
    assert np.all(np.diff(q.impact_parameter) > 0)
    # uniform brightness fills the beam: sum w = Omega_beam
    assert np.isclose(q.weight.sum(), b6.beam.solid_angle, rtol=1e-8, atol=0.0)
    # coma-like I = 1/b, circular beam: S = (2 pi/Delta) * (1/2) sqrt(pi/a)
    circ = ALMAInstrument(distance=DELTA, beam=GaussianBeam.from_arcsec(5.26),
                          spectral_windows=band6_window())
    q = circ.sky_quadrature(r_min=2.0e3)
    a = 4 * np.log(2) / circ.beam.bmaj**2
    assert np.isclose(q.weight @ (1.0 / q.impact_parameter),
                      2 * np.pi / DELTA * 0.5 * np.sqrt(np.pi / a), rtol=1e-6, atol=0.0)


def test_quadrature_truncates_at_the_outer_coma():
    b6 = paper_band6()
    q = b6.sky_quadrature(r_min=2.0e3, r_max=3.0e6)
    assert q.impact_parameter.max() < 3.0e6 and q.metadata["truncated_by_r_max"]
    with pytest.raises(ValidationError):
        b6.sky_quadrature(r_min=4.0e6, r_max=3.0e6)


def test_observe_returns_jy_per_beam_spectrum_on_the_channels():
    b6 = paper_band6()
    window = b6.spectral_window("spw28")
    q = b6.sky_quadrature(r_min=2.0e3, n_ray=48)
    nu = b6.model_frequencies(oversample=8)
    # optically thin line: I(b, nu) = (K/b) phi(nu), integrated intensity K/b
    K = 1.0e-14
    sigma = 400.0 / c * NU_HDO
    phi = np.exp(-0.5 * ((nu - NU_HDO) / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma)
    I = (K / q.impact_parameter)[:, None] * phi[None, :]
    cont = 3.0e-20
    spectrum = b6.observe(I + cont, quadrature=q, nu=nu, continuum=cont)

    assert isinstance(spectrum, Spectrum)
    assert spectrum.flux_density.shape == window.frequency.shape == spectrum.tb.shape
    assert spectrum.ta is None
    expected = 0.62 * (q.weight @ (K / q.impact_parameter)) / JANSKY        # Jy/beam Hz
    assert np.isclose(spectrum.flux_density.sum() * window.channel_width, expected, rtol=1e-3)
    assert np.isclose(spectrum.integrated_flux(), expected * c / NU_HDO, rtol=1e-3, atol=0.0)
    assert np.allclose(spectrum.tb, spectrum.flux_density * JANSKY * c**2
                       / (2 * k_B * window.frequency**2 * b6.beam.solid_angle), atol=0.0)
    assert spectrum.metadata["flux_recovery"] == 0.62 and spectrum.metadata["rms"] == 0.021


def test_observe_rejects_mismatched_rays_and_other_frames():
    b6 = paper_band6()
    q = b6.sky_quadrature(r_min=2.0e3)
    nu = b6.model_frequencies()
    with pytest.raises(ValidationError):
        b6.observe(np.zeros((q.nray - 1, nu.size)), quadrature=q, nu=nu)
    topo = ALMAInstrument(distance=DELTA, beam=b6.beam,
                          spectral_windows=band6_window(frame="TOPOCENT"))
    with pytest.raises(NotImplementedError):
        topo.observe(np.zeros((q.nray, nu.size)), quadrature=q, nu=nu)


def test_window_lookup_and_validation():
    b6 = ALMAInstrument(distance=DELTA, beam=GaussianBeam.from_arcsec(5.94, 4.65),
                        spectral_windows=[band6_window(), band6_window().subwindow(NU_HDO, 1e12, name="hi")])
    assert b6.spectral_window("hi").name == "hi"
    with pytest.raises(ValidationError):
        b6.spectral_window()
    with pytest.raises(KeyError):
        b6.spectral_window("spw99")
    with pytest.raises(ValidationError):
        paper_band6(flux_recovery=1.5)


# --- FITS --------------------------------------------------------------------------

def write_cube_header(path, cards):
    text = "".join(f"{k:<8}= {v:>20}".ljust(80) for k, v in cards.items()) + "END".ljust(80)
    text = text.ljust(-(-len(text) // 2880) * 2880)
    path.write_bytes(text.encode("ascii"))


def test_from_fits_reads_beam_channels_and_frame(tmp_path):
    cube = tmp_path / "cube.fits"
    write_cube_header(cube, {
        "SIMPLE": "T", "NAXIS": 3, "NAXIS1": 96, "NAXIS2": 96, "NAXIS3": 1907,
        "BMAJ": 1.643748548296E-03, "BMIN": 1.292805539237E-03, "BPA": 7.663946533203E+01,
        "CTYPE3": "'FREQ    '", "CRVAL3": 2.413290204205E+11, "CDELT3": 2.441660000000E+05,
        "CRPIX3": 1.0, "RESTFRQ": 2.415615500000E+11, "SPECSYS": "'SOURCE  '",
        "OBJECT": "'ATLAS_C2025_N1'",
    })
    assert read_fits_header(cube)["SIMPLE"] is True
    alma = ALMAInstrument.from_fits(cube, distance=DELTA, flux_recovery=0.62, channel_average=2,
                                    rms=0.021, name="b6.spw28")
    window = alma.spectral_window()
    assert window.nchan == 1907 and window.frame == "SOURCE" and window.name == "b6.spw28"
    assert np.isclose(window.frequency[0], 2.413290204205e11)
    assert np.isclose(window.nu_ref, NU_HDO)
    assert np.isclose(alma.beam.bmaj / ARCSEC, 5.9175, rtol=1e-4)
    assert np.isclose(alma.beam.bpa / DEGREE, 76.639, rtol=1e-4)
    assert alma.metadata["object"] == "ATLAS_C2025_N1"


@pytest.mark.skipif(not CUBE_B6.is_file(), reason="4 Nov 2025 Band 6 cube not present")
def test_from_fits_on_the_band6_cube():
    alma = ALMAInstrument.from_fits(CUBE_B6, distance=DELTA, flux_recovery=0.62, channel_average=2)
    window = alma.spectral_window()
    assert window.frame == "SOURCE"
    assert window.frequency.min() < NU_HDO < window.frequency.max()
    # restoring beam close to the paper's 5.94" x 4.65"
    assert np.allclose([alma.beam.bmaj / ARCSEC, alma.beam.bmin / ARCSEC], [5.94, 4.65], atol=0.05)
