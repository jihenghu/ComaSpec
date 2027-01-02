"""Kernels of the line optics: Doppler width and profile, opacity and emission of the lines."""

from __future__ import annotations

from ..Utils.Constants import c, h, k_B


def doppler_width(T, mass, sigma_v_turb, xp):
    """``sigma_v = sqrt(k_B T/m + sigma_v_turb^2)`` [m s^-1], the standard deviation; ``T >= 0``."""

    return xp.sqrt(k_B * T / mass + sigma_v_turb**2)


def gaussian_profile(x, width, xp):
    """``phi(x) = exp(-x^2/(2 width^2)) / (sqrt(2 pi) width)``, with `x` and `width` in the same unit."""

    return xp.exp(-0.5 * (x / width) ** 2) / (xp.sqrt(2.0 * xp.pi) * width)


def gaussian_integral(lower, upper, width, xp):
    """``∫ phi(x) dx`` from `lower` to `upper`, both measured from the line centre."""

    scale = xp.sqrt(2.0) * width
    return 0.5 * (xp.erf(upper / scale) - xp.erf(lower / scale))


def opacity_coefficient(n_lower, n_upper, B_ul, B_lu, xp):
    """``kappa = n_lower B_lu - n_upper B_ul`` [J^-1 s^-1 m^-1], negative if inverted."""

    return n_lower * B_lu - n_upper * B_ul


def opacity_and_emission(n_lower, n_upper, A_ul, B_ul, B_lu, xp):
    """Opacity and emission per unit velocity profile, as `(K, E, inverted)`.

    ``K = (h c/4pi) kappa`` and ``E = (h c/4pi) n_upper A_ul``. Where the populations are
    `inverted` (``kappa < 0``), ``K = 0``.
    """

    prefactor = h * c / (4.0 * xp.pi)
    kappa = opacity_coefficient(n_lower, n_upper, B_ul, B_lu, xp)
    inverted = kappa < 0.0
    return xp.where(inverted, 0.0, prefactor * kappa), prefactor * A_ul * n_upper, inverted


__all__ = ["doppler_width", "gaussian_integral", "gaussian_profile", "opacity_and_emission",
           "opacity_coefficient"]
