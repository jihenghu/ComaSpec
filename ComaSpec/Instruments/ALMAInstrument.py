"""ALMA (12-m array or ACA) as seen in a deconvolved image cube.

The quantity compared with the data is the spectrum of one image pixel, in
Jy/beam. A deconvolved image is the sky convolved with the restoring beam
(FITS `BMAJ`, `BMIN`, `BPA`), so at the pixel on the nucleus

    ``S_k = f_rec ∫ R_k(nu) [ ∫ ΔI_nu(theta) B(theta) dOmega ] dnu``   [Jy/beam]

with `B` the peak-normalized restoring beam (`GaussianBeam`), `R_k` the
correlator channel response (`SpectralWindow`), `ΔI` the continuum-subtracted
line intensity and `f_rec` a flux-recovery factor. The interferometer filters
out extended emission it has no short baselines for; `f_rec` carries that loss
as one number, as estimated from a `simobserve`/`tclean` mock observation of the
model (0.62 for the 4 November 2025 ACA data of 3I/ATLAS, Salazar Manzano et
al. 2026). A visibility-domain treatment is outside this model. The Rayleigh-
Jeans brightness temperature is ``T_B = S c² / (2 k_B nu² Omega_beam)``.

One instance is one image: one restoring beam and the spectral windows imaged
with it. Construct it directly, or from the cube with `from_fits`, which reads
the beam, the channel axis, the rest frequency and the frame from the header;
the correlator settings that are not in the image header — the window function
and the channel averaging (SDM `WINDOW_FUNCTION`, `NUM_BIN`) — are passed in.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..Results.Spectrum import Spectrum
from ..Kernels import Instruments as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Constants import c, k_B
from ..Utils.Units import DEGREE, JANSKY
from ..Utils.Validation import ValidationError
from .GaussianBeam import GaussianBeam
from .Instrument import Instrument
from .SpectralWindow import SpectralWindow


class ALMAInstrument(Instrument):
    """An ALMA image cube: restoring beam, spectral windows, flux recovery.

    Parameters
    ----------
    distance
        Geocentric distance of the comet `Delta` [m].
    beam
        Restoring beam (`GaussianBeam`).
    spectral_windows
        One `SpectralWindow` or a sequence of them, all imaged with `beam`.
    flux_recovery
        Fraction of the model flux recovered by the interferometer, ``(0, 1]``.
    """

    def __init__(self, *, distance, beam, spectral_windows, flux_recovery=1.0, metadata=None):
        super().__init__(distance=distance, beam=beam, spectral_windows=spectral_windows,
                         metadata=metadata)
        self.flux_recovery = float(flux_recovery)
        if not (np.isfinite(self.flux_recovery) and 0.0 < self.flux_recovery <= 1.0):
            raise ValidationError("flux_recovery must be in (0, 1]")

    @classmethod
    def from_fits(cls, path, *, distance, flux_recovery=1.0, window_function="hanning",
                  channel_average=1, rms=None, name=None, metadata=None):
        """Instrument for one CASA image cube (beam, channels, rest frequency, frame)."""

        path = Path(path)
        header = read_fits_header(path)
        missing = [k for k in ("BMAJ", "BMIN", "BPA", "RESTFRQ") if k not in header]
        if missing:
            raise ValidationError(f"{path.name}: header lacks {missing} "
                                  "(per-channel beams are not supported)")
        beam = GaussianBeam(bmaj=header["BMAJ"] * DEGREE, bmin=header["BMIN"] * DEGREE,
                            bpa=header["BPA"] * DEGREE)
        axis = next((i for i in range(1, int(header.get("NAXIS", 0)) + 1)
                     if str(header.get(f"CTYPE{i}", "")).strip() == "FREQ"), None)
        if axis is None:
            raise ValidationError(f"{path.name}: no FREQ axis")
        window = SpectralWindow.from_axis(
            crval=header[f"CRVAL{axis}"], cdelt=header[f"CDELT{axis}"],
            nchan=header[f"NAXIS{axis}"], crpix=header.get(f"CRPIX{axis}", 1.0),
            nu_ref=header["RESTFRQ"], window_function=window_function,
            channel_average=channel_average, rms=rms,
            frame=str(header.get("SPECSYS", "SOURCE")).strip(),
            name=name or path.name,
        )
        info = {"source_file": str(path)}
        for key in ("OBJECT", "TELESCOP", "DATE-OBS", "BUNIT"):
            if key in header:
                info[key.lower().replace("-", "_")] = header[key]
        info.update(metadata or {})
        return cls(distance=distance, beam=beam, spectral_windows=window,
                   flux_recovery=flux_recovery, metadata=info)

    # --- observation ---------------------------------------------------------------
    def observe(self, intensity, *, quadrature, nu, window=None, continuum=None, boundary=None):
        """Jy/beam spectrum of the nucleus pixel on the window's channels.

        `intensity` `(nray, nnu)` [W m^-2 Hz^-1 sr^-1] is the bin-averaged
        intensity on `quadrature`'s rays at the model frequencies `nu`, in the
        comet rest frame; `continuum` is subtracted when given. `boundary`, the
        continuum behind the line, is not used: the cube is continuum-subtracted.
        """

        window = self.spectral_window(window)
        if window.frame != "SOURCE":
            raise NotImplementedError(f"{window.name}: frame {window.frame!r}; only the comet "
                                      "rest frame ('SOURCE') is supported")
        S_model = self.beam_flux(intensity, quadrature, continuum=continuum) / JANSKY
        W, info = window.channel_weights(nu)
        S = self.flux_recovery * kernels.channel_average(W, S_model, NUMPY)
        tb = S * JANSKY * c**2 / (2.0 * k_B * window.frequency**2 * self.beam.solid_angle)
        info.update({
            "instrument": type(self).__name__,
            "spectral_window": window.name,
            "flux_recovery": self.flux_recovery,
            "beam": repr(self.beam),
            "distance": self.distance,
            "rms": window.rms,
            "quadrature": dict(quadrature.metadata),
        })
        return Spectrum(frequency=window.frequency, velocity=window.velocity,
                        flux_density=S, tb=tb, metadata=info)

    def __repr__(self) -> str:
        names = ", ".join(str(w.name) for w in self.spectral_windows)
        return (f"ALMAInstrument({self.beam!r}, distance={self.distance:.4e} m, "
                f"windows=[{names}], flux_recovery={self.flux_recovery})")


def read_fits_header(path):
    """Primary-HDU header of a FITS file as a dict (strings, ints, floats, bools)."""

    header = {}
    with open(path, "rb") as fh:
        while True:
            block = fh.read(2880)
            if len(block) < 2880:
                raise ValidationError(f"{Path(path).name}: no END card in the primary header")
            for i in range(0, 2880, 80):
                card = block[i:i + 80].decode("ascii", errors="replace")
                key = card[:8].strip()
                if key == "END":
                    return header
                if card[8:10] != "= ":
                    continue
                raw = card[10:].strip()
                if raw.startswith("'"):
                    header[key] = raw.split("'")[1].rstrip()
                    continue
                raw = raw.split("/")[0].strip()
                if raw in ("T", "F"):
                    header[key] = raw == "T"
                    continue
                for cast in (int, float):
                    try:
                        header[key] = cast(raw)
                        break
                    except ValueError:
                        continue


__all__ = ["ALMAInstrument", "read_fits_header"]
