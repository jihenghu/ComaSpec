"""MIRO on Rosetta: the submillimetre receiver with its spectrometer (CTS).

A single-dish radiometer reports the power in its beam as an antenna
temperature (Lee et al. 2011, Eq. 7),

    ``T_A(nu) = eta c²/(2 nu² k_B) · ∫ I_nu B dOmega / ∫ B dOmega``

with `B` the beam and `eta` the beam efficiency. A source at temperature `T`
that fills the beam therefore gives ``(h nu/k_B) / [exp(h nu/(k_B T)) - 1]``, not
`T` (their Eq. 8): 26 K for 38 K at 557 GHz.

The spectrum is split in two. `Spectrum.ta` is the line without the continuum,
as in the frequency-switched Level 4 data, negative where the gas absorbs the
nucleus. `Spectrum.ta_continuum` is the nucleus and the background without the
line. Their sum is the total of Lee et al., Figs. 7 and 8.

**Beam.** A circular Gaussian of 7.5' (FWHM). The measured map is 7.7' x 7.5'
and has a faint wide pedestal, which an optional error beam represents: with
``error_beam_fraction=f`` a share `f` of the power comes from a Gaussian
`error_beam_ratio` times wider (Biver et al. 2019: 3 %, 10 times).

**Spectral windows.** The CTS bands of eight lines (`MIRO_BANDS`), with 44 kHz
channels taken as rectangles. Rest frequencies are those of the MIRO User
Manual, and a molecule file may differ from them: LAMDA puts H2_16O at
556.936070 GHz, 37 m/s away. `miro_window(band, nu_ref=line.nu_ul)` puts the
velocity axis on the line of the model.

**Not modelled.**

* The frequency-switched negative image of the line, 10 MHz (5.4 km/s) away and
  clear of the water line.
* Spillover, about 4 % of the power: use `beam_efficiency` to compare with data.
* Sideband gains, the 188 GHz continuum channel and the measured 2-D beam map.
* The spacecraft velocity along the line of sight: use the `velocity_offset` of
  the formal solver.
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np

from ..Results.Spectrum import Spectrum
from ..Kernels import Instruments as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Constants import c, k_B
from ..Utils.Units import ARCSEC
from ..Utils.Validation import ValidationError
from .GaussianBeam import GaussianBeam
from .Instrument import Instrument, SkyQuadrature
from .SpectralWindow import SpectralWindow

#: FWHM of the submillimetre beam [rad] (Lee et al. 2011).
MIRO_BEAM_FWHM = 7.5 * 60.0 * ARCSEC
#: CTS channel width [Hz].
CTS_CHANNEL_WIDTH = 44.0e3

#: The lines of the CTS: rest frequency [Hz] (MIRO User Manual) and the velocity
#: range [m/s] of the folded Level 4 spectra.
MIRO_BANDS = MappingProxyType({
    "H2_16O": (556936.002e6, (-3990.0, 3990.0)),
    "H2_17O": (552020.960e6, (-2160.0, 3200.0)),
    "H2_18O": (547676.440e6, (-3020.0, 2400.0)),
    "CO": (576267.9305e6, (-3990.0, 3990.0)),
    "NH3": (572498.3784e6, (-2620.0, 4000.0)),
    "CH3OH_553": (553146.296e6, (-3980.0, 4000.0)),
    "CH3OH_568": (568566.054e6, (-2580.0, 2670.0)),
    "CH3OH_579": (579151.005e6, (-2550.0, 2590.0)),
})


def miro_window(band, *, nu_ref=None, name=None):
    """The CTS window of one line of `MIRO_BANDS`, velocity ascending.

    One channel is centred on zero velocity. `nu_ref` [Hz] replaces the rest
    frequency of the band.
    """

    if band not in MIRO_BANDS:
        raise ValidationError(f"no MIRO band {band!r}; have {list(MIRO_BANDS)}")
    rest, (v_lo, v_hi) = MIRO_BANDS[band]
    rest = rest if nu_ref is None else float(nu_ref)
    dv = c * CTS_CHANNEL_WIDTH / rest
    k = np.arange(int(np.ceil(v_lo / dv)), int(np.floor(v_hi / dv)) + 1)
    return SpectralWindow(frequency=rest - k * CTS_CHANNEL_WIDTH, nu_ref=rest,
                          window_function="boxcar", name=band if name is None else name)


class MIROInstrument(Instrument):
    """The MIRO submillimetre beam and spectrometer.

    Parameters
    ----------
    distance
        Distance of the spacecraft from the nucleus centre [m], usually inside
        the coma.
    pointing_offset
        Angle between the beam centre and the nucleus centre [rad]; zero is nadir.
    beam
        Main beam; a circular Gaussian of 7.5' by default.
    spectral_windows
        `SpectralWindow` objects; by default `miro_window` of all `MIRO_BANDS`.
    beam_efficiency
        Share of the received power that comes through the beam, ``(0, 1]``.
    error_beam_fraction, error_beam_ratio
        Share of the beam power in a second, wider Gaussian (off by default) and
        its width relative to the main beam.
    """

    def __init__(self, *, distance, pointing_offset=0.0, beam=None, spectral_windows=None,
                 beam_efficiency=1.0, error_beam_fraction=0.0, error_beam_ratio=10.0,
                 metadata=None):
        beam = GaussianBeam(bmaj=MIRO_BEAM_FWHM) if beam is None else beam
        if spectral_windows is None:
            spectral_windows = [miro_window(band) for band in MIRO_BANDS]
        super().__init__(distance=distance, beam=beam, pointing_offset=pointing_offset,
                         spectral_windows=spectral_windows, metadata=metadata)
        self.beam_efficiency = float(beam_efficiency)
        if not 0.0 < self.beam_efficiency <= 1.0:
            raise ValidationError("beam_efficiency must be in (0, 1]")
        self.error_beam_fraction = float(error_beam_fraction)
        if not 0.0 <= self.error_beam_fraction < 1.0:
            raise ValidationError("error_beam_fraction must be in [0, 1)")
        self.error_beam = None
        if self.error_beam_fraction > 0.0:
            if not isinstance(beam, GaussianBeam):
                raise ValidationError("an error beam needs a GaussianBeam as main beam")
            ratio = float(error_beam_ratio)
            if not (np.isfinite(ratio) and ratio > 1.0):
                raise ValidationError("error_beam_ratio must be finite and above one")
            self.error_beam = GaussianBeam(bmaj=ratio * beam.bmaj, bmin=ratio * beam.bmin, bpa=beam.bpa)
            if self.pointing_offset + self.error_beam.extent >= 0.5 * np.pi:
                raise ValidationError("the error beam reaches 90 deg or more from the nucleus")

    def model_frequencies(self, window=None, *, oversample=4, **kwargs):
        """Model grid [Hz]: 11 kHz steps (6 m/s), well below the thermal width of a line."""

        return super().model_frequencies(window, oversample=oversample, **kwargs)

    def sky_quadrature(self, *, r_min, r_max=None, n_ray=64, n_inner=4):
        """Rays and weights of the main beam, joined by those of the error beam.

        Each beam has its own nodes, since one set cannot resolve both. The
        weights still sum to the solid angle of the main beam.
        """

        options = dict(r_min=r_min, r_max=r_max, n_ray=n_ray, n_inner=n_inner)
        main = super().sky_quadrature(**options)
        if self.error_beam is None:
            return main
        f = self.error_beam_fraction
        wide = self._beam_quadrature(self.error_beam, **options)
        b = np.concatenate([main.impact_parameter, wide.impact_parameter])
        weight = np.concatenate([(1.0 - f) * main.weight,
                                 f * self.beam.solid_angle / self.error_beam.solid_angle * wide.weight])
        order = np.argsort(b)
        truncated = main.metadata["truncated_by_r_max"] or wide.metadata["truncated_by_r_max"]
        return SkyQuadrature(impact_parameter=b[order], weight=weight[order],
                             metadata={**main.metadata, "truncated_by_r_max": truncated,
                                       "error_beam": dict(wide.metadata)})

    def observe(self, intensity, *, quadrature, nu, window=None, boundary=None):
        """Antenna temperatures on the window's channels.

        `intensity` `(nray, nnu)` [W m^-2 Hz^-1 sr^-1] is the line intensity on
        `quadrature`'s rays at the model frequencies `nu`, and `boundary` the
        continuum of the same rays. Without `boundary` there is no
        `ta_continuum`.
        """

        window = self.spectral_window(window)
        if window.frame != "SOURCE":
            raise NotImplementedError(f"{window.name}: frame {window.frame!r}; only the comet "
                                      "rest frame ('SOURCE') is supported")
        nu = np.asarray(nu, dtype=np.float64)
        W, info = window.channel_weights(nu)
        to_kelvin = c**2 / (2.0 * k_B * nu**2) / self.beam.solid_angle
        tb = kernels.channel_average(W, to_kelvin * self.beam_flux(intensity, quadrature), NUMPY)
        ta_continuum = None
        if boundary is not None:
            flux = self.beam_flux(boundary, quadrature)
            if quadrature.metadata.get("truncated_by_r_max"):
                # sky beyond the coma: the background, as on the outermost ray
                beyond = self.beam.solid_angle - quadrature.weight.sum()
                flux = flux + beyond * np.asarray(boundary)[-1]
            ta_continuum = self.beam_efficiency * kernels.channel_average(W, to_kelvin * flux, NUMPY)
        info.update({
            "instrument": type(self).__name__,
            "spectral_window": window.name,
            "beam": repr(self.beam),
            "beam_efficiency": self.beam_efficiency,
            "error_beam_fraction": self.error_beam_fraction,
            "distance": self.distance,
            "pointing_offset": self.pointing_offset,
            "quadrature": dict(quadrature.metadata),
        })
        return Spectrum(frequency=window.frequency, velocity=window.velocity,
                        ta=self.beam_efficiency * tb, tb=tb, ta_continuum=ta_continuum, metadata=info)

    def __repr__(self) -> str:
        names = ", ".join(str(w.name) for w in self.spectral_windows)
        return (f"MIROInstrument({self.beam!r}, distance={self.distance:.4e} m, "
                f"pointing_offset={self.pointing_offset:.4e} rad, windows=[{names}], "
                f"beam_efficiency={self.beam_efficiency}, "
                f"error_beam_fraction={self.error_beam_fraction})")


__all__ = ["MIROInstrument", "MIRO_BANDS", "MIRO_BEAM_FWHM", "CTS_CHANNEL_WIDTH", "miro_window"]
