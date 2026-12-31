"""Kernels of the excitation rates.

Rates of lines have the shape `(ncell, nline)`, or anything that broadcasts to it: quantities
of a cell enter as `(ncell, 1)`, constants of a line as `(nline,)`. Pair rates are
`P (ncell, nlevel, nlevel)`, with ``P[c, i, j]`` the rate ``i -> j`` in cell `c`.

All of them assume ``T > 0``. Only `detailed_balance` reports where that does not hold.
"""

from __future__ import annotations

from ..Utils.Constants import c, e, epsilon0, h, k_B, m_e


def detailed_balance(rate_ul, g_ratio, delta_E, T, xp):
    """``k_lu = k_ul (g_upper/g_lower) e^{-(E_upper - E_lower)/(k_B T)}``, as `(k_lu, valid)`.

    `valid` has the shape of the collider temperature `T`, and is false where `T` is not
    finite and positive; the exponential is replaced by 1 there.
    """

    valid = xp.isfinite(T) & (T > 0.0)
    exponent = xp.where(valid, -delta_E / (k_B * xp.where(valid, T, 1.0)), 0.0)
    return rate_ul * g_ratio * xp.exp(exponent), valid


def pair_matrix(rates, level_from, level_to, nlevel, xp):
    """Pair rates `P` from the rates `(ncell, nline)` of lines that go `level_from -> level_to`.

    Lines that share a pair of levels are added. The level indices must lie in ``[0, nlevel)``:
    others would end up in a wrong pair, so the caller checks them.
    """

    P = xp.add_at(rates, level_from * nlevel + level_to, nlevel * nlevel)
    return P.reshape((rates.shape[0], nlevel, nlevel))


def spontaneous_emission(A_ul, lambda_star, xp):
    """``A_ul (1 - Lambda*)``; ``Lambda* = 0`` is the plain rate ``A_ul``."""

    return A_ul * (1.0 - lambda_star)


def tabulated_coefficient(T, T_table, k_table, xp):
    """``k_ul(T)`` by linear interpolation in a table, held at its end points outside it."""

    return xp.interp(T, T_table, k_table)


def mean_relative_speed(T, mass, xp):
    """``<v> = sqrt(8 k_B T/(pi m))`` [m s^-1], with `mass` the reduced mass of the pair."""

    return xp.sqrt(8.0 * k_B * T / (xp.pi * mass))


def born_dipole(A_ul, nu_ul, T, xp):
    """Electron de-excitation coefficient `k_ul` [m^3 s^-1] in the Born dipole approximation.

    ``k_ul = 2 <v> sigma_e a e^a K0(a)`` with ``a = h nu/(2 k_B T)`` and
    ``sigma_e = m_e e^2 c^3 A_ul/(16 pi^2 eps0 h^2 nu^4)``. ``k0e(a) = e^a K0(a)`` stays finite
    where ``e^a`` alone would overflow.
    """

    speed = mean_relative_speed(T, m_e, xp)
    sigma_e = (m_e * e**2 * c**3 * A_ul) / (16.0 * xp.pi**2 * epsilon0 * h**2 * nu_ul**4)
    a = h * nu_ul / (2.0 * k_B * T)
    return 2.0 * speed * sigma_e * a * xp.k0e(a)


def boltzmann(T, g, E, xp):
    """LTE level fractions ``x_j = g_j e^{-(E_j - E_min)/(k_B T)}/Z`` at `T (ncell,)`.

    Energies are taken from the lowest level, so that a cold cell does not give 0/0.
    """

    weights = g * xp.exp(-(E - E.min()) / (k_B * T[:, None]))
    return weights / xp.sum(weights, axis=1, keepdims=True)


def thermalizing(collision_rate, x_lte, xp):
    """Pair rates ``P_ij = C x_j^LTE`` for ``i != j``, zero on the diagonal."""

    diagonal = xp.eye(x_lte.shape[1]) > 0.0
    return xp.where(diagonal, 0.0, collision_rate[:, None, None] * x_lte[:, None, :])


__all__ = ["boltzmann", "born_dipole", "detailed_balance", "mean_relative_speed", "pair_matrix",
           "spontaneous_emission", "tabulated_coefficient", "thermalizing"]
