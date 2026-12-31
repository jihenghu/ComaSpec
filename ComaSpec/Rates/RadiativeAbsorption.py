"""Radiative absorption — radiation-induced excitation `l -> u`.

    ``R^abs(l -> u) = B_lu jBar_ul``   [s^-1]

The upward partner of :class:`~ComaSpec.Rates.StimulatedEmission.StimulatedEmission`:
both read the same profile-integrated `jBar_ul` of the transition, and
`g_lower B_lu = g_upper B_ul` ties their coefficients together, so listing one
without the other breaks radiative detailed balance in the rate matrix.
"""

from __future__ import annotations

from ..Spectroscopy.LineTable import LineTable
from .TransitionMechanism import TransitionMechanism


class RadiativeAbsorption(TransitionMechanism):
    """Absorption out of the lower level driven by the local mean intensity."""

    def evaluate(self, *, coma, molecule, radiation_field):
        jBar = self.mean_intensity(radiation_field, coma=coma, molecule=molecule)
        lines = LineTable.from_lines(molecule.transitions)
        return self.upward(lines.B_lu * jBar, lines, molecule)


__all__ = ["RadiativeAbsorption"]
