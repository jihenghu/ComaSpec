"""Kernels of the excitation rates."""

from __future__ import annotations

from ..Utils.Constants import k_B


def detailed_balance(rate_ul, g_ratio, delta_E, T, xp):
    """``k_lu = k_ul (g_upper/g_lower) e^{-(E_upper - E_lower)/(k_B T)}``, as `(k_lu, valid)`.

    `valid` has the shape of the collider temperature `T`, and is false where `T` is not
    finite and positive; the exponential is replaced by 1 there.
    """

    valid = xp.isfinite(T) & (T > 0.0)
    exponent = xp.where(valid, -delta_E / (k_B * xp.where(valid, T, 1.0)), 0.0)
    return rate_ul * g_ratio * xp.exp(exponent), valid


__all__ = ["detailed_balance"]
