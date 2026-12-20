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

from .TransitionMechanism import TransitionMechanism


class SpontaneousEmission(TransitionMechanism):
    """Spontaneous radiative decay of every transition of the molecule."""

    def evaluate(self, *, coma, molecule, radiation_field):
        rates = self.zero_rates(coma, molecule)
        lam = getattr(radiation_field, "ali_lambda_star", None)
        for t, line in enumerate(molecule.transitions):
            if lam is None:
                self.add_pair(rates, line, rate_ul=line.A_ul)
            else:
                # accelerated Λ-iteration: the locally re-absorbed share is
                # already removed from jBar (MeanRadiationField.accelerated)
                self.add_pair(rates, line, rate_ul=line.A_ul * (1.0 - lam[:, t]))
        return rates


__all__ = ["SpontaneousEmission"]
