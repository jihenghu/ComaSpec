"""Kernels of the excitation rates."""

from __future__ import annotations

from ..Utils.Constants import k_B


def detailed_balance(rate_ul, g_ratio, delta_E, T, xp):
    """``k_lu = k_ul (g_upper/g_lower) e^{-(E_upper - E_lower)/(k_B T)}``, as `(k_lu, valid)`.

    `valid` is false if any collider temperature `T` is not finite and positive.
    """

    valid = xp.all(xp.isfinite(T) & (T > 0.0))
    safe_T = xp.where(T > 0.0, T, 1.0)
    return rate_ul * g_ratio * xp.exp(-delta_E / (k_B * safe_T)), valid


__all__ = ["detailed_balance"]
