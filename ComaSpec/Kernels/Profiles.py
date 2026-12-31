"""Radial profiles: outflow velocity, gas temperature, Haser density and electrons.

The models are described, with their references, in `ComaSpec/Profiles/`. `r` holds the cell
centres and `xbound` the cell boundaries [m]; both are part of the grid and do not vary with
the parameters. `r_h` is the heliocentric distance [AU].
"""

from __future__ import annotations


def velocity(r, v_terminal, scale, xp):
    """Accelerating outflow ``v = v_terminal tanh(r / scale)`` [m s^-1]."""

    return v_terminal * xp.tanh(r / scale)


def temperature(r, t0, r0, a, b, xp):
    """Gas kinetic temperature ``T = t0 (a r0 / r + b)`` [K]."""

    return t0 * (a * r0 / r + b)


def haser_density(r, v, production_rate, beta, r_h, xp):
    """Haser density ``n = Q / (4 pi r² v) exp(-(beta / r_h²) r / v)`` [m^-3].

    `beta` is the photodissociation rate at 1 AU [s^-1]; 0 gives the free outflow. The coma is
    far smaller than `r_h`, so the whole of it has one rate. The travel time is approximated by
    ``r / v(r)``, with the local velocity; it is too short if the gas starts slowly, which matters
    for short-lived gases (numbers in `Profiles/DensityProfile.py`, issue #46).
    """

    n = production_rate / (4.0 * xp.pi * r**2 * v)
    return n * xp.exp(-(beta / r_h**2) * r / v)


def contact_surface(production_rate, x_re, xp):
    """Contact-surface radius ``r_cs = x_re 1.125e6 (1e-29 Q)^0.75`` [m]."""

    return x_re * 1.125e6 * (1.0e-29 * production_rate) ** 0.75


def electron_ramp(r, r_cs, xp):
    """``w(r) = clip((r - r_cs) / r_cs, 0, 1)`` at the points `r`.

    Its slope in `r_cs` jumps where a point crosses `r_cs` or ``2 r_cs``.
    """

    return xp.minimum(xp.maximum((r - r_cs) / r_cs, 0.0), 1.0)


def electron_ramp_mean(xbound, r_cs, xp):
    """Mean of `electron_ramp` over each cell, in `r`; its slope in `r_cs` is continuous.

    ``<w>_i = [W(r_i+1/2) - W(r_i-1/2)] / (r_i+1/2 - r_i-1/2)`` with
    ``W(r) = (clip(r, r_cs, 2 r_cs) - r_cs)² / (2 r_cs) + max(r - 2 r_cs, 0)``.
    """

    clipped = xp.minimum(xp.maximum(xbound, r_cs), 2.0 * r_cs)
    integral = (clipped - r_cs) ** 2 / (2.0 * r_cs) + xp.maximum(xbound - 2.0 * r_cs, 0.0)
    w = (integral[1:] - integral[:-1]) / (xbound[1:] - xbound[:-1])
    w = xp.where(xbound[1:] <= r_cs, 0.0, w)            # exact values for cells that miss the ramp
    return xp.where(xbound[:-1] >= 2.0 * r_cs, 1.0, w)


def electron_temperature(w, T, t_emax, xp):
    """``T_e = T + (t_emax - T) w`` [K], exactly `T` and `t_emax` at the ends of the ramp."""

    return xp.where(w <= 0.0, T, xp.where(w >= 1.0, t_emax, T + (t_emax - T) * w))


def electron_density(r, v, T_e, production_rate, r_h, x_re, x_ne, k_rec300, xp):
    """Electron density from ionization and recombination, plus the solar wind [m^-3].

    ``n_e = x_ne sqrt(Q k_ion / (v k_rec r_h²)) (T_e/300)^0.15 (r_rec/r²) (1 - e^{-r/r_rec})
    + 5e6 / r_h²`` with ``k_ion = 4.1e-7 / r_h²``, ``k_rec = k_rec300 (300/T_e)^0.5`` and
    ``r_rec = x_re 3.2e6 (1e-29 Q)^0.5``.
    """

    r_rec = x_re * 3.2e6 * (1.0e-29 * production_rate) ** 0.5
    k_ion = 4.1e-7 * r_h**-2
    k_rec = k_rec300 * (300.0 / T_e) ** 0.5
    return (
        x_ne
        * xp.sqrt(production_rate * k_ion / (v * k_rec * r_h**2))
        * (T_e / 300.0) ** 0.15
        * (r_rec / r**2)
        * (1.0 - xp.exp(-r / r_rec))
        + 5.0e6 * r_h**-2
    )


__all__ = ["contact_surface", "electron_density", "electron_ramp", "electron_ramp_mean",
           "electron_temperature", "haser_density", "temperature", "velocity"]
