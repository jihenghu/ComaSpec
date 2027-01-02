"""`FormalSolution` — emergent intensities along the observer's lines of sight."""

from __future__ import annotations

import numpy as np

from ..Utils.Validation import ValidationError, as_float64_c


class FormalSolution:
    """Ray-by-ray result of a formal solver, before the instrument.

    * `intensity` `(nray, nnu)` [W m^-2 Hz^-1 sr^-1] — emergent intensity;
    * `boundary` `(nray, nnu)` — the continuum that enters each ray at its far end
      (the background, or the nucleus continuum on nucleus-bound rays, without the
      coma emission that the nucleus reflects); the continuum-subtracted line
      intensity is ``intensity - boundary``;
    * `impact_parameter` `(nray,)` [m], `frequency` `(nnu,)` [Hz];
    * `lines` — labels of the transitions included; `metadata`.
    """

    def __init__(self, *, intensity, boundary, impact_parameter, frequency, lines=(), metadata=None):
        self.impact_parameter = as_float64_c(impact_parameter, name="impact_parameter", ndim=1)
        self.frequency = as_float64_c(frequency, name="frequency", ndim=1)
        shape = (self.impact_parameter.size, self.frequency.size)
        self.intensity = as_float64_c(intensity, name="intensity", shape=shape)
        self.boundary = as_float64_c(np.broadcast_to(boundary, shape), name="boundary", shape=shape)
        self.lines = tuple(lines)
        self.metadata = {} if metadata is None else dict(metadata)
        if self.intensity.size == 0:
            raise ValidationError("a FormalSolution needs at least one ray and one frequency")

    @property
    def line_intensity(self):
        """Continuum-subtracted intensity ``intensity - boundary`` `(nray, nnu)`."""
        return self.intensity - self.boundary

    @property
    def nray(self):
        return int(self.impact_parameter.size)


__all__ = ["FormalSolution"]
