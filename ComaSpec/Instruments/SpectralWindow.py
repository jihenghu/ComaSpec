"""A spectrometer window: channel frequencies and the channel response.

A channel does not sample the sky spectrum at its centre frequency: it is the
spectrum weighted by the channel response `R_k(nu)` (``∫ R_k dnu = 1``),

    ``S_k = ∫ R_k(nu) S(nu) dnu``.

For an FX correlator such as ALMA's, the lag spectrum is tapered by a window
function before the Fourier transform. With native channel spacing `delta` and
``x = (nu - nu_k)/delta``, the native response is

    ``uniform``:  ``R(x) = sinc(x)``                                   FWHM 1.21 delta
    ``hanning``:  ``R(x) = ½ sinc(x) + ¼ [sinc(x-1) + sinc(x+1)]``     FWHM 2 delta

(`sinc(x) = sin(pi x)/(pi x)`, each divided by `delta` to make it a density).
A chirp-transform spectrometer such as MIRO's has no lag window. Its channels
are modelled as adjacent rectangles,

    ``boxcar``:   ``R(x) = 1`` for ``|x| < 1/2``, else 0               FWHM 1 delta

Averaging `N` adjacent native channels (`channel_average`, the SDM
`NUM_BIN`) gives output channels of width ``channel_width = N delta`` whose
response is the mean of `N` native responses offset by ``m - (N-1)/2``. For
Hanning with `N = 2` this gives a FWHM of 1.156 and an effective (noise)
bandwidth of 1.600 output channels, the `RESOLUTION` and `EFFECTIVE_BW` that
ALMA records in the measurement set (282.2 kHz and 390.6 kHz for 244.1 kHz
channels).

Frequencies are in the frame named by `frame`. ``"SOURCE"`` is the comet rest
frame — the frame of an image made with CASA ``specmode='cubesource'`` and the
frame the radiative transfer works in — so no observer Doppler correction is
applied. The velocity axis uses the radio convention ``v = c (1 - nu/nu_ref)``
about the reference frequency `nu_ref`.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

from ..Utils.Constants import c
from ..Utils.Validation import ValidationError, as_float64_c

WINDOW_FUNCTIONS = ("uniform", "hanning", "boxcar")

#: Half-width of the response kept when weighting a model grid, in native
#: channels. The Hanning response falls as x^-3, so beyond 16 channels less
#: than 1e-4 of its area is dropped (and restored by renormalization).
DEFAULT_SUPPORT = 16


class SpectralWindow:
    """Uniformly spaced channels and their frequency response.

    Parameters
    ----------
    frequency
        Channel centre frequencies `(nchan,)` [Hz], uniformly spaced, either
        order.
    nu_ref
        Reference (rest) frequency of the velocity axis [Hz].
    window_function
        ``"hanning"`` (ALMA default), ``"uniform"`` or ``"boxcar"`` (MIRO).
    channel_average
        Native channels averaged per output channel (SDM `NUM_BIN`).
    rms
        Optional channel noise [Jy/beam], carried as metadata for fits.
    frame
        Spectral reference frame of `frequency` (``"SOURCE"`` = comet rest frame).
    name
        Label, e.g. ``"spw28"``.
    """

    def __init__(self, *, frequency, nu_ref, window_function="hanning", channel_average=1,
                 rms=None, frame="SOURCE", name=None):
        self.frequency = as_float64_c(frequency, name="frequency", ndim=1)
        if self.frequency.size < 2:
            raise ValidationError("a spectral window needs at least two channels")
        if np.any(self.frequency <= 0.0):
            raise ValidationError("frequency must be positive")
        spacing = np.diff(self.frequency)
        self.channel_width = float(np.abs(spacing).mean())
        if not np.allclose(spacing, spacing[0], rtol=1.0e-6, atol=0.0):
            raise ValidationError("channels must be uniformly spaced")
        self.nu_ref = float(nu_ref)
        if not np.isfinite(self.nu_ref) or self.nu_ref <= 0.0:
            raise ValidationError("nu_ref must be finite and positive")
        if window_function not in WINDOW_FUNCTIONS:
            raise ValidationError(f"window_function must be one of {WINDOW_FUNCTIONS}, "
                                  f"got {window_function!r}")
        self.window_function = window_function
        if int(channel_average) != channel_average or channel_average < 1:
            raise ValidationError("channel_average must be a positive integer")
        self.channel_average = int(channel_average)
        self.rms = None if rms is None else float(rms)
        self.frame = str(frame)
        self.name = name

    @classmethod
    def from_axis(cls, *, crval, cdelt, nchan, crpix=1.0, **kwargs):
        """Channels from a FITS-style axis: ``nu_k = crval + (k + 1 - crpix) cdelt``."""

        k = np.arange(int(nchan), dtype=np.float64)
        return cls(frequency=crval + (k + 1.0 - crpix) * cdelt, **kwargs)

    # --- axes ----------------------------------------------------------------
    @property
    def nchan(self):
        return int(self.frequency.size)

    @property
    def velocity(self):
        """Radio velocity ``c (1 - nu/nu_ref)`` of each channel [m s^-1]."""
        return c * (1.0 - self.frequency / self.nu_ref)

    @property
    def native_width(self):
        """Native correlator channel spacing `delta = channel_width / N` [Hz]."""
        return self.channel_width / self.channel_average

    def subwindow(self, nu_min, nu_max, *, name=None):
        """The channels with ``nu_min <= nu <= nu_max``, same response and frame."""

        keep = (self.frequency >= nu_min) & (self.frequency <= nu_max)
        if keep.sum() < 2:
            raise ValidationError(f"fewer than two channels in [{nu_min}, {nu_max}] Hz")
        return SpectralWindow(frequency=self.frequency[keep], nu_ref=self.nu_ref,
                              window_function=self.window_function,
                              channel_average=self.channel_average, rms=self.rms,
                              frame=self.frame, name=self.name if name is None else name)

    # --- channel response ----------------------------------------------------
    def channel_response(self, dnu):
        """`R(nu - nu_k)` [Hz^-1] at frequency offsets `dnu` [Hz] from a channel centre."""

        x = np.asarray(dnu, dtype=np.float64) / self.native_width
        N = self.channel_average
        response = np.zeros_like(x)
        for m in range(N):
            xm = x - (m - 0.5 * (N - 1))
            if self.window_function == "hanning":
                response += 0.5 * np.sinc(xm) + 0.25 * (np.sinc(xm - 1.0) + np.sinc(xm + 1.0))
            elif self.window_function == "boxcar":
                response += np.where(np.abs(xm) < 0.5, 1.0, 0.0)
            else:
                response += np.sinc(xm)
        return response / (N * self.native_width)

    @cached_property
    def resolution(self):
        """FWHM of the channel response [Hz] (ALMA `RESOLUTION`)."""

        dnu = np.linspace(-4.0, 4.0, 80001) * self.channel_width
        r = self.channel_response(dnu)
        above = dnu[r >= 0.5 * r.max()]
        return float(above.max() - above.min())

    @cached_property
    def effective_bandwidth(self):
        """Noise-equivalent bandwidth ``(∫R)² / ∫R²`` [Hz] (ALMA `EFFECTIVE_BW`)."""

        dnu = np.linspace(-200.0, 200.0, 400001) * self.native_width
        r = self.channel_response(dnu)
        step = dnu[1] - dnu[0]
        return float((r.sum() * step) ** 2 / ((r**2).sum() * step))

    def model_frequencies(self, *, oversample=8, support=DEFAULT_SUPPORT):
        """Uniform model grid [Hz], ascending, that the channel weights need.

        Spacing ``native_width / oversample``, covering every channel's response
        out to ``support`` native channels. A formal solver evaluates the
        bin-averaged spectrum on these frequencies.
        """

        step = self.native_width / int(oversample)
        lo = self.frequency.min() - support * self.native_width
        hi = self.frequency.max() + support * self.native_width
        n = int(np.ceil((hi - lo) / step)) + 1
        return lo + step * np.arange(n, dtype=np.float64)

    def channel_weights(self, nu, *, support=DEFAULT_SUPPORT):
        """Weights `W (nchan, nnu)` with ``S_k = sum_j W_kj S(nu_j)``.

        `nu` is a uniform model grid (as from `model_frequencies`) whose bins
        hold the bin-averaged spectrum. Each row is ``R_k(nu_j) dnu`` kept within
        `support` native channels and renormalized to one; the largest
        correction is returned in the metadata dict.
        """

        nu = as_float64_c(nu, name="nu", ndim=1)
        if nu.size < 2:
            raise ValidationError("nu needs at least two points")
        step = np.diff(nu)
        if not np.allclose(step, step[0], rtol=1.0e-6, atol=0.0) or step[0] <= 0.0:
            raise ValidationError("nu must be uniform and ascending")
        half = support * self.native_width
        if nu[0] > self.frequency.min() - half + step[0] or nu[-1] < self.frequency.max() + half - step[0]:
            raise ValidationError("model grid does not cover the channel responses; "
                                  "use model_frequencies()")
        dnu = nu[None, :] - self.frequency[:, None]
        if self.window_function == "boxcar":
            # the edges fall on or between the nodes: weight each bin by its overlap
            edge = 0.5 * self.channel_width
            overlap = np.minimum(dnu + 0.5 * step[0], edge) - np.maximum(dnu - 0.5 * step[0], -edge)
            W = np.maximum(overlap, 0.0) / self.channel_width
        else:
            W = np.where(np.abs(dnu) <= half, self.channel_response(dnu) * step[0], 0.0)
        area = W.sum(axis=1)
        W /= area[:, None]
        metadata = {"support_native_channels": support,
                    "max_renormalization": float(np.max(np.abs(area - 1.0)))}
        return np.ascontiguousarray(W), metadata

    def __repr__(self) -> str:
        return (f"SpectralWindow({self.name!r}, nchan={self.nchan}, "
                f"{self.frequency.min() / 1e9:.6f}-{self.frequency.max() / 1e9:.6f} GHz, "
                f"width={self.channel_width / 1e3:.3f} kHz, {self.window_function}, "
                f"N={self.channel_average}, frame={self.frame})")


__all__ = ["DEFAULT_SUPPORT", "SpectralWindow", "WINDOW_FUNCTIONS"]
