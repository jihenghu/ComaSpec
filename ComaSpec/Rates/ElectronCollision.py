"""Electron-impact collisions.

    ``C^(e)_ij(r) = n_e(r) k^(e)_ij[T_e(r)]``   [s^-1]

Electron rates use the *electron* fields — `n_e = coma.props[IELE]` and
`T_e = coma.props[ITEL]` — never the neutral temperature. In a coma the two
differ by a large factor over much of the relevant volume, and electron impact
dominates the excitation exactly where the neutral density has dropped away.

The mechanism owns its collision model, in this order of preference per
transition:

1. **Tabulated coefficients**, if the molecule carries `CollisionData` for the
   transition with partner ``"e-"``, interpolated to the local `T_e`.
2. **Born dipole approximation** otherwise. For a dipole-allowed transition the
   thermally averaged de-excitation coefficient is

       ``<v> = sqrt(8 k_B T_e / (pi m_e))``
       ``sigma_e = m_e e^2 c^3 A_ul / (16 pi^2 eps0 h^2 nu_ul^4)``
       ``a = h nu_ul / (2 k_B T_e)``
       ``k_ul = 2 <v> sigma_e a e^a K0(a)``

   with `K0` the modified Bessel function of the second kind. The dipole
   strength enters only through `A_ul`, so no extra per-transition data is
   needed. `e^a K0(a)` is evaluated as the exponentially scaled `k0e`, which
   stays finite at the small `T_e` where `e^a` alone would overflow.

Either way the upward coefficient comes from detailed balance at `T_e`.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Rates as kernels
from ..Utils.Backend import NUMPY
from ..Utils.LineTable import method_replaced
from .TransitionMechanism import TransitionMechanism

#: Collision partner these rates describe (the `CollisionData.partner` label).
PARTNER = "e-"


class ElectronCollision(TransitionMechanism):
    """Electron-impact excitation and de-excitation at the electron temperature."""

    partner = PARTNER

    def evaluate(self, *, coma, molecule, radiation_field):
        return self.collision_rates(coma.electron_density, molecule,
                                    temperature=coma.electron_temperature)

    def deexcitation_coefficients(self, molecule, lines, *, temperature):
        """`k_ul (ncell, nline)` of all lines; `lines` is the `LineTable` of the molecule."""

        if method_replaced(self, "born_dipole_coefficient", ElectronCollision):
            return self.coefficients_line_by_line(molecule, temperature=temperature)
        k_ul = self.born_dipole_coefficient(lines, temperature=temperature[:, None])
        return self.with_tables(k_ul, molecule, temperature=temperature)

    def deexcitation_coefficient(self, molecule, line, *, temperature):
        """`k_ul(T_e)` [m^3 s^-1]: tabulated where available, Born dipole otherwise."""

        data = self.collision_dataset(molecule, line, partner=self.partner)
        if data is not None:
            return data.deexcitation_rate(temperature)
        return self.born_dipole_coefficient(line, temperature=temperature)

    def born_dipole_coefficient(self, line, *, temperature):
        """Thermally averaged Born dipole `k_ul(T_e)` [m^3 s^-1] from `A_ul`.

        The built-in rates pass a `LineTable` with all lines and temperatures `(ncell, 1)`. A
        subclass that replaces this method gets one `line` and temperatures `(ncell,)`.
        """

        T_e = np.asarray(temperature, dtype=np.float64)
        return kernels.born_dipole(line.A_ul, line.nu_ul, T_e, NUMPY)


__all__ = ["PARTNER", "ElectronCollision"]
