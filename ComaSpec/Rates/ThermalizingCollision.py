"""Thermalizing collisions with the ambient water gas (Crovisier 1987).

For molecules without state-to-state rates with water (HDO, CH3OH, ...), each
collision is taken to erase the molecule's rotational state: it leaves in level
`j` with the Boltzmann probability at the gas kinetic temperature, whatever
level `i` it came from,

    ``C = n_H2O <v> sigma``                                  [s^-1]
    ``<v> = sqrt(8 k_B T_g / (pi mu))``
    ``R_ij = C x_j^LTE(T_g)``,  ``x_j^LTE = g_j exp(-E_j / k_B T_g) / Z(T_g)``

for every ordered pair ``i != j`` — radiatively connected or not. The single
parameter is `molecule.collision_cross_section` (`sigma`, 5e-14 cm² as usual
for comets); `mu` is `molecule.reduced_mass` (the pair with H2O for LAMDA
molecules) and `n_H2O` the total water `coma.collider("H2O")` (design D18).
Detailed balance holds by construction, ``x_i^LTE R_ij = C x_i^LTE x_j^LTE =
x_j^LTE R_ji``, so the populations go to LTE at `T_g` where collisions dominate;
each level is left at the rate ``C (1 - x_i^LTE)``. Per cell the rate matrix is
the rank-one outer product ``C 1 x^LTE`` with its diagonal removed.

This is the treatment of SUBLIME-D1DC with `xsec` set, used by Salazar Manzano
et al. (2026) for HDO and CH3OH. It replaces `MolecularCollision`, which uses
state-to-state coefficients; a mechanism list holds one or the other.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Rates as kernels
from ..Utils.Backend import NUMPY
from ..Utils.Validation import ValidationError
from .TransitionMechanism import TransitionMechanism

#: Collision partner (the `coma.collider` name).
PARTNER = "H2O"


class ThermalizingCollision(TransitionMechanism):
    """Collisions that redistribute the molecule over a Boltzmann distribution at `T_g`."""

    partner = PARTNER

    def evaluate(self, *, coma, molecule, radiation_field):
        sigma = getattr(molecule, "collision_cross_section", None)
        if sigma is None:
            raise ValidationError(
                f"{self.name}: molecule {molecule.name!r} has no collision_cross_section [m^2]")
        C = self.collision_rate(coma=coma, molecule=molecule)                 # (ncell,)
        x_lte = self.boltzmann(molecule, temperature=coma.gas_temperature)   # (ncell, nlevel)
        return kernels.thermalizing(C, x_lte, NUMPY)                         # rates[c, i, j] = C x_j

    def collision_rate(self, *, coma, molecule):
        """Total collision rate `C = n_H2O <v> sigma` per cell [s^-1]."""

        T_gas = coma.gas_temperature
        return (coma.collider(self.partner) * self.thermal_speed(molecule, temperature=T_gas)
                * molecule.collision_cross_section)

    @staticmethod
    def thermal_speed(molecule, *, temperature):
        """Mean relative speed ``sqrt(8 k_B T / (pi mu))`` [m s^-1]."""

        T = np.asarray(temperature, dtype=np.float64)
        return kernels.mean_relative_speed(T, molecule.reduced_mass, NUMPY)

    @staticmethod
    def boltzmann(molecule, *, temperature):
        """`x^LTE (ncell, nlevel)` at each cell's temperature, normalized per cell."""

        T = np.asarray(temperature, dtype=np.float64)
        return kernels.boltzmann(T, molecule.degeneracies, molecule.energies, NUMPY)


__all__ = ["PARTNER", "ThermalizingCollision"]
