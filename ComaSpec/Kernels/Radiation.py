"""Kernels of radiation and escape: Planck intensity, escape probability, source function."""

from __future__ import annotations

from ..Utils.Constants import c, h, k_B


def planck(nu, T, xp):
    """``B_nu(T) = (2 h nu^3/c^2) / (e^{h nu/(k_B T)} - 1)``; zero at ``T = 0``.

    Also zero for ``h nu > 600 k_B T``, where the Wien tail is below 1e-260 of the
    prefactor and the exponential or its derivative could overflow. The cut is made for
    float64. For ``T > 0``, a NaN frequency gives NaN.
    """

    warm = T > 0.0
    x = h * nu / (k_B * xp.where(warm, T, 1.0))
    shines = warm & ~(x > 600.0)   # not `x <= 600`, which would turn NaN into 0
    return xp.where(shines, (2.0 * h * nu**3 / c**2) / xp.expm1(xp.where(shines, x, 1.0)), 0.0)


def escape_beta(tau, xp):
    """``beta(tau) = (1 - e^-tau)/tau`` for ``tau >= 0``, with ``beta(0) = 1``."""

    small = tau < 1.0e-4
    safe = xp.where(small, 1.0, tau)
    series = 1.0 - tau / 2.0 + tau**2 / 6.0
    return xp.where(small, series, -xp.expm1(-safe) / safe)


def trapped_per_tau(tau, xp):
    """``(1 - beta(tau))/tau = (tau - 1 + e^-tau)/tau^2``, finite at ``tau = 0`` (= 1/2)."""

    small = tau < 1.0e-2
    safe = xp.where(small, 1.0, tau)
    series = 0.5 - tau / 6.0 + tau**2 / 24.0 - tau**3 / 120.0
    return xp.where(small, series, (safe + xp.expm1(-safe)) / safe**2)


def source_function(K, E, inverted, xp):
    """``S = E/K`` and where it is defined: `(S, defined)`, with ``S = 0`` elsewhere.

    `defined` is false where the opacity `K` is not positive or the populations are inverted.
    """

    defined = (K > 0.0) & ~inverted
    return xp.where(defined, E / xp.where(defined, K, 1.0), 0.0), defined


__all__ = ["escape_beta", "planck", "source_function", "trapped_per_tau"]
