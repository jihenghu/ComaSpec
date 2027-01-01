"""State-to-state neutral collisions with the ambient water gas.

Each collision moves the molecule along one of its transitions, at a rate set
by that transition's own coefficient — the collisional selection of real
molecular collisions. The alternative, for molecules without state-to-state
rates, is `ThermalizingCollision`; a mechanism list uses one or the other.

For a thermal collider `c` the rate of `i -> j` is

    ``C^(c)_ij(r) = n_c(r) k^(c)_ij[T_g(r)]``   [s^-1]

with the collider density `n_c = coma.collider("H2O")` — the *total* water of the
background gas, ortho and para alike, whatever the modelled molecule is (HDO,
CH3OH, or one spin isomer of water itself; design D18) — at the gas kinetic
temperature `T_g = coma.props[ITEMP]`. A coma built without a background falls
back to `props[IDEN]`, the self-collision of a coma of water only.

The mechanism owns its collision model, in this order of preference per
transition:

1. **Tabulated coefficients.** If the molecule carries `CollisionData` for the
   transition with partner ``"H2O"``, `k_ul(T_g)` is interpolated from the table
   at the local temperature (`numpy.interp`, so values outside the tabulated
   range are held at the end points rather than extrapolated).
2. **Hard-sphere kinetic estimate.** Otherwise
   ``k_ul = <v> sigma_ul`` with the mean relative speed
   ``<v> = sqrt(8 k_B T_g / (pi mu))`` from `molecule.reduced_mass` and the
   transition-specific cross-section `line.sigma_ul`. A transition with neither
   a table nor a cross-section contributes nothing. If that is so for **every**
   transition, `evaluate` raises a `ValidationError`: the model would have no
   neutral collisions. This is the case for molecules read from the LAMDA files
   (HDO, CH3OH, ...) without rates with H2O. `molecule.collision_cross_section`
   is not used here, only by `ThermalizingCollision`.

The upward coefficient is never tabulated separately — it follows from detailed
balance, ``k_lu = k_ul (g_upper/g_lower) exp(-(E_upper - E_lower)/(k_B T_g))``,
which drives the populations to Boltzmann at `T_g` when collisions dominate.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Rates as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Validation import ValidationError
from .TransitionMechanism import TransitionMechanism

#: Collision partner these rates describe (the `CollisionData.partner` label).
PARTNER = "H2O"


class MolecularCollision(TransitionMechanism):
    """Neutral-collider excitation and de-excitation at the gas temperature."""

    partner = PARTNER

    def evaluate(self, *, coma, molecule, radiation_field):
        density = coma.collider(self.partner)
        rates = self.collision_rates(density, molecule, temperature=coma.gas_temperature)
        if molecule.transitions and np.any(density > 0.0) and not rates.any():
            raise ValidationError(
                f"{self.name}: no line of {molecule.name!r} has a collision rate with "
                f"{self.partner} (neither a CollisionData table nor sigma_ul), so there would be "
                "no neutral collisions. Use ThermalizingCollision() instead, which needs the "
                "molecule's collision_cross_section [m^2], or attach rates; to leave these "
                f"collisions out on purpose, remove {self.name} from the mechanisms")
        return rates

    def deexcitation_coefficients(self, molecule, lines, *, temperature):
        """`k_ul (ncell, nline)` of all lines; `lines` is the `LineTable` of the molecule."""

        speed = self.thermal_speed(molecule, temperature=temperature)
        return self.with_tables(speed[:, None] * lines.sigma_ul, molecule, temperature=temperature)

    def deexcitation_coefficient(self, molecule, line, *, temperature):
        """`k_ul(T_g)` [m^3 s^-1]: tabulated where available, kinetic otherwise."""

        data = self.collision_dataset(molecule, line, partner=self.partner)
        if data is not None:
            return data.deexcitation_rate(temperature)
        return self.thermal_speed(molecule, temperature=temperature) * line.sigma_ul

    def thermal_speed(self, molecule, *, temperature):
        """Mean relative speed ``sqrt(8 k_B T / (pi mu))`` [m s^-1]."""

        T = np.asarray(temperature, dtype=np.float64)
        return kernels.mean_relative_speed(T, molecule.reduced_mass, NUMPY)


__all__ = ["PARTNER", "MolecularCollision"]
