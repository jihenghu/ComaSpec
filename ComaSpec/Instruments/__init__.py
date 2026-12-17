"""Instrument models and beam-convolution helpers.

* `Instrument` — the observer as the formal solver sees it: which rays to trace
  (`sky_quadrature`) and how to reduce their intensities to a `Spectrum`;
* `BeamPattern` / `GaussianBeam` — peak-normalized angular response;
* `SpectralWindow` — channel frequencies and the channel response;
* `ALMAInstrument` — the nucleus pixel of an ALMA image cube, in Jy/beam;
* `MIROInstrument` — the submillimetre channel of Rosetta/MIRO, in antenna temperature.
"""

from .ALMAInstrument import ALMAInstrument, read_fits_header
from .BeamPattern import BeamPattern
from .GaussianBeam import GaussianBeam
from .Instrument import Instrument, SkyQuadrature
from .MIROInstrument import MIRO_BANDS, MIROInstrument, miro_window
from .SpectralWindow import SpectralWindow

__all__ = [
    "ALMAInstrument",
    "BeamPattern",
    "GaussianBeam",
    "Instrument",
    "MIROInstrument",
    "MIRO_BANDS",
    "SkyQuadrature",
    "SpectralWindow",
    "miro_window",
    "read_fits_header",
]
