"""Electron density and temperature — Biver (1997) style model.

Electron temperature rises from the neutral value near the nucleus to a hot outer
plateau across the contact-surface scale `r_cs`:

    r_cs = x_re * 1.125e6 * q29^0.75 ,   r_rec = x_re * 3.2e6 * q29^0.5 ,   q29 = 1e-29 * Q

    T_e(r) = T_kin                              (r < r_cs)
           = T_kin + (t_emax - T_kin)(r-r_cs)/r_cs   (r_cs <= r < 2 r_cs)
           = t_emax                             (r >= 2 r_cs)

On a radial grid, `T_e(r_i)` at a cell centre r_i has kinks as a function of Q: its
slope jumps whenever r_cs or 2 r_cs crosses r_i (issue #20). When the cell
boundaries are given (`xbound`, as `ComaFactory` does), the ramp is averaged over
each cell instead, analytically, in r:

    T_e,i = T_kin,i + (t_emax - T_kin,i) <w>_i ,   w(r) = clip((r - r_cs)/r_cs, 0, 1)
    <w>_i = [W(r_i+1/2) - W(r_i-1/2)] / (r_i+1/2 - r_i-1/2)
    W(r)  = (clip(r, r_cs, 2 r_cs) - r_cs)^2 / (2 r_cs) + max(r - 2 r_cs, 0)

<w>_i is continuously differentiable in r_cs, so T_e, n_e and every model output
are smooth in Q. Cells wholly inside r_cs or beyond 2 r_cs keep the point values;
a cell wholly on the ramp gets the ramp at its arithmetic midpoint. T_kin stays at
the cell centre. `cell_average=False` restores the point values.

Electron density from ionization/recombination balance plus a floor:

    k_ion = 4.1e-7 / r_h^2 ,   k_rec = k_rec300 (300/T_e)^0.5   [m^3 s^-1]
    n_e = x_ne * sqrt(Q k_ion / (v k_rec r_h^2)) (T_e/300)^0.15 (r_rec/r^2)(1 - e^{-r/r_rec})
          + 5.0e6 / r_h^2

The scaling factors follow Zakharov et al. (2007, eqs. 4-5): `x_re` scales the
contact and recombination surfaces, `x_ne` scales the ionospheric electron
density but not the solar-wind floor `5e6 / r_h^2`. The defaults
`x_re = 1, x_ne = 1` give the unscaled Biver (1997) model, which matches the
Giotto measurements at 1P/Halley (Xie & Mumma 1992).

The recombination coefficient at 300 K, `k_rec300`, defaults to 7.0e-13 m^3 s^-1
(7e-7 cm^3 s^-1, Biver 1997). SUBLIME-D1DC, the code of Salazar Manzano et al.
(2026), uses 3.0e-13 m^3 s^-1 (from RATE12), which raises the ionospheric
electron density by sqrt(7/3) = 1.53.

Values used in the literature:

    work                                     target              x_re   x_ne
    Biver (1997); Lee et al. (2011)          67P (Lee)           1      1    (no scaling factors)
    Zakharov et al. (2007)                   model comae         1      1    (notes 0.2 is preferred)
    Biver et al. (2007), Odin H2O 557 GHz    several comets      -      0.2
    Hartogh et al. (2010)                    C/2008 Q3 Garradd   -      0.2
    de Val-Borro et al. (2010)               81P/Wild 2          -      0.2
    Bockelee-Morvan et al. (2012)            C/2009 P1 Garradd   -      0.2
    Biver et al. (2019), Rosetta/MIRO        67P                 -      0.2
    Salazar Manzano et al. (2026)            3I/ATLAS            -      0.2

The x_ne = 0.2 entries after Zakharov et al. (2007) are as cited by Salazar
Manzano et al. (2026, Methods); "-" means x_re is not stated (taken as 1).

Electron fields are independent inputs to the electron-impact rates; swap in any
model returning finite, non-negative `(n_e, T_e)` arrays.
"""

from __future__ import annotations

import numpy as np


class ElectronProfile:
    def __init__(self, t_emax=1.0e4, x_re=1.0, x_ne=1.0, k_rec300=7.0e-13, cell_average=True):
        if not np.isfinite(t_emax) or t_emax <= 0.0:
            raise ValueError("t_emax must be finite and positive")
        if not np.isfinite(x_re) or x_re <= 0.0:
            raise ValueError("x_re (contact-surface scaling) must be finite and positive")
        if not np.isfinite(x_ne) or x_ne < 0.0:
            raise ValueError("x_ne (electron-density scaling) must be finite and non-negative")
        if not np.isfinite(k_rec300) or k_rec300 <= 0.0:
            raise ValueError("k_rec300 (recombination coefficient at 300 K) must be finite and positive")
        self.k_rec300 = float(k_rec300)
        self.t_emax = float(t_emax)
        self.x_re = float(x_re)
        self.x_ne = float(x_ne)
        self.cell_average = bool(cell_average)

    @staticmethod
    def ramp_fraction(r, r_cs):
        """w(r) = clip((r - r_cs)/r_cs, 0, 1) at the points r."""
        return np.clip((np.asarray(r, dtype=np.float64) - r_cs) / r_cs, 0.0, 1.0)

    @staticmethod
    def ramp_fraction_cell_mean(xbound, r_cs):
        """Mean of w(r) over each cell [xbound[i], xbound[i+1]], in r."""
        xb = np.asarray(xbound, dtype=np.float64)
        w_int = (np.clip(xb, r_cs, 2.0 * r_cs) - r_cs) ** 2 / (2.0 * r_cs) + np.maximum(xb - 2.0 * r_cs, 0.0)
        w = np.diff(w_int) / np.diff(xb)
        w[xb[1:] <= r_cs] = 0.0                  # exact end values for cells that miss the ramp
        w[xb[:-1] >= 2.0 * r_cs] = 1.0
        return w

    def evaluate(self, *, xcell, velocity, temperature, production_rate, heliocentric_distance,
                 xbound=None):
        r = np.asarray(xcell, dtype=np.float64)
        v = np.broadcast_to(np.asarray(velocity, dtype=np.float64), r.shape)
        t_kin = np.broadcast_to(np.asarray(temperature, dtype=np.float64), r.shape)
        r_h = float(heliocentric_distance)
        q = float(production_rate)
        if not np.isfinite(q) or q <= 0.0:
            raise ValueError("production_rate must be finite and positive")
        if not np.isfinite(r_h) or r_h <= 0.0:
            raise ValueError("heliocentric_distance must be finite and positive")
        if not np.all(np.isfinite(r)) or np.any(r <= 0.0):
            raise ValueError("xcell must be finite and positive")
        if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
            raise ValueError("velocity must be finite and positive")
        if not np.all(np.isfinite(t_kin)) or np.any(t_kin <= 0.0):
            raise ValueError("temperature must be finite and positive")
        if xbound is not None:
            xbound = np.asarray(xbound, dtype=np.float64)
            if xbound.shape != (r.size + 1,) or r.ndim != 1:
                raise ValueError("xbound must have one more entry than xcell")
            if (not np.all(np.isfinite(xbound)) or np.any(xbound <= 0.0)
                    or np.any(np.diff(xbound) <= 0.0)
                    or not np.all((xbound[:-1] < r) & (r < xbound[1:]))):
                raise ValueError("xbound must be positive, increasing and bracket each xcell")

        q29 = 1.0e-29 * q
        r_cs = self.x_re * 1.125e6 * q29**0.75
        r_rec = self.x_re * 3.2e6 * q29**0.5

        if xbound is not None and self.cell_average:
            w = self.ramp_fraction_cell_mean(xbound, r_cs)
            t_e = np.where(w <= 0.0, t_kin,
                           np.where(w >= 1.0, self.t_emax, t_kin + (self.t_emax - t_kin) * w))
        else:                                    # point values, as before issue #20
            t_e = np.empty_like(r)
            inner = r < r_cs
            mid = (r >= r_cs) & (r < 2.0 * r_cs)
            outer = r >= 2.0 * r_cs
            t_e[inner] = t_kin[inner]
            t_e[mid] = t_kin[mid] + (self.t_emax - t_kin[mid]) * (r[mid] - r_cs) / r_cs
            t_e[outer] = self.t_emax

        k_ion = 4.1e-7 * r_h**-2
        k_rec = self.k_rec300 * (300.0 / t_e) ** 0.5
        n_e = (
            self.x_ne
            * np.sqrt(q * k_ion / (v * k_rec * r_h**2))
            * (t_e / 300.0) ** 0.15
            * (r_rec / r**2)
            * (1.0 - np.exp(-r / r_rec))
            + 5.0e6 * r_h**-2
        )
        if not np.all(np.isfinite(n_e)) or np.any(n_e < 0.0):
            raise ValueError("electron density profile produced non-physical values")
        if not np.all(np.isfinite(t_e)) or np.any(t_e <= 0.0):
            raise ValueError("electron temperature profile produced non-physical values")
        return np.ascontiguousarray(n_e, dtype=np.float64), np.ascontiguousarray(t_e, dtype=np.float64)
