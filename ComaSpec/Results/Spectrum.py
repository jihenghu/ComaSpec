"""`Spectrum` — the instrument-comparable output of a synthetic observation.

Members are populated only when computed: a single-dish radiometer such as
MIRO fills `ta` and `ta_continuum`, an interferometer such as ALMA fills `flux_density` [Jy/beam]
and its Rayleigh-Jeans `tb`. Every populated array has the shape of
`frequency`, ``(nbin,)``, so ``len(ta) = len(bins)``. A new instrument adds a
member here; the formal solver's interface is unchanged.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Validation import ValidationError, as_float64_c


class Spectrum:
    """Observed-frame spectrum on the instrument's bins.

    * `frequency` `(nbin,)` [Hz] — bin (channel) centres;
    * `velocity` `(nbin,)` [m s^-1] — radio velocity about the reference frequency;
    * `ta` `(nbin,)` [K] — antenna temperature of the line, continuum removed;
    * `ta_continuum` `(nbin,)` [K] — antenna temperature without the line (nucleus and
      background); ``ta + ta_continuum`` is the total a radiometer receives;
    * `tb` `(nbin,)` [K] — brightness temperature (Rayleigh-Jeans for ALMA);
    * `flux_density` `(nbin,)` [Jy/beam];
    * `metadata` — instrument, window and processing details.
    """

    def __init__(self, *, frequency, velocity=None, ta=None, tb=None, flux_density=None,
                 ta_continuum=None, metadata=None):
        self.frequency = as_float64_c(frequency, name="frequency", ndim=1)
        shape = self.frequency.shape
        self.velocity = None if velocity is None else as_float64_c(velocity, name="velocity", shape=shape)
        self.ta = None if ta is None else as_float64_c(ta, name="ta", shape=shape)
        self.tb = None if tb is None else as_float64_c(tb, name="tb", shape=shape)
        self.flux_density = (None if flux_density is None
                             else as_float64_c(flux_density, name="flux_density", shape=shape))
        self.ta_continuum = (None if ta_continuum is None
                             else as_float64_c(ta_continuum, name="ta_continuum", shape=shape))
        if self.ta is None and self.tb is None and self.flux_density is None:
            raise ValidationError("a Spectrum needs at least one of ta, tb, flux_density")
        self.metadata = {} if metadata is None else dict(metadata)

    @property
    def nbin(self):
        return int(self.frequency.size)

    def integrated_flux(self, *, v_min=-np.inf, v_max=np.inf):
        """``∫ S dv`` over ``v_min <= v <= v_max`` [Jy/beam m s^-1] (channel sum)."""

        if self.flux_density is None or self.velocity is None:
            raise ValidationError("integrated_flux needs flux_density and velocity")
        keep = (self.velocity >= v_min) & (self.velocity <= v_max)
        dv = np.abs(np.diff(self.velocity)).mean()
        return float(self.flux_density[keep].sum() * dv)


__all__ = ["Spectrum"]
