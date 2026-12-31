"""Spontaneous emission — radiative decay `u -> l` at the Einstein `A` rate.

    ``R^sp(u -> l) = A_ul``   [s^-1]

Under plain Λ-iteration the rate is a property of the transition alone,
identical in every cell, and `radiation_field` is not read. Under accelerated
Λ-iteration the controller passes an effective field carrying
`ali_lambda_star` (`MeanRadiationField.accelerated`), and the rate becomes
``A_ul (1 - Λ*)`` per cell: the share of the emission that the cell re-absorbs
itself is handled implicitly instead of through `jBar`.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Rates as kernels
from ..Spectroscopy.LineTable import LineTable
from ..Utils.Backend import NUMPY
from .TransitionMechanism import TransitionMechanism


class SpontaneousEmission(TransitionMechanism):
    """Spontaneous radiative decay of every transition of the molecule."""

    def evaluate(self, *, coma, molecule, radiation_field):
        lines = LineTable.from_lines(molecule.transitions)
        lam = getattr(radiation_field, "ali_lambda_star", None)
        if lam is None:
            lam = np.zeros((coma.ncell, molecule.ntransition))
        # Under accelerated Λ-iteration the locally re-absorbed share is already
        # removed from jBar (MeanRadiationField.accelerated).
        return self.downward(kernels.spontaneous_emission(lines.A_ul, lam, NUMPY), lines, molecule)


__all__ = ["SpontaneousEmission"]
