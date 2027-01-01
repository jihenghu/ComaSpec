"""Kernels of the non-LTE iteration: the effective field of ALI, relaxation and residual.

The order of one iteration is `nonlte_update` in `Populations/NonLTESolver.py`.
"""

from __future__ import annotations

#: Smallest normal float64: keeps 0/0 out of the relative clip depth.
TINY = 2.2250738585072014e-308


def effective_field(jBar, lambda_star, S, defined, xp):
    """``jBar_eff = jBar - Lambda* S`` of accelerated Lambda-iteration: `(jBar_eff, Lambda*, depth)`.

    All arrays are `(ncell, nline)`. ``Lambda*`` is `lambda_star` clipped to ``[0, 1]`` where
    the source function `S` is `defined`, and 0 elsewhere. ``jBar_eff`` is clipped at zero;
    `depth` is the clipped amount relative to ``max(jBar, Lambda* S)``, positive exactly
    where the clip binds.
    """

    lam = xp.minimum(xp.maximum(xp.where(defined, lambda_star, 0.0), 0.0), 1.0)
    local = lam * xp.where(defined, S, 0.0)
    difference = jBar - local
    scale = xp.maximum(xp.maximum(jBar, local), TINY)
    depth = xp.where(difference < 0.0, -difference / scale, 0.0)
    return xp.maximum(difference, 0.0), lam, depth


def relax(previous, equilibrium, w, xp):
    """``(1 - w) n^k + w n_SE``. The fixed point does not depend on `w`."""

    return (1.0 - w) * previous + w * equilibrium


def relative_change(population, previous, floor, xp):
    """``max |n^{k+1} - n^k| / max(n^{k+1}, n_floor)``; 0 where both `population` and `floor` are 0.

    Populations are `(ncell, nlevel)` and not negative, `floor` broadcasts to them. A NaN in either
    population gives NaN, so that a loop without other checks does not take it for convergence;
    only a NaN in `previous` where `population` and `floor` are both 0 counts as 0.
    """

    scale = xp.maximum(population, floor)
    solved = scale != 0.0   # not `scale > 0`, which would drop a NaN
    change = xp.abs(population - previous) / xp.where(solved, scale, 1.0)
    return xp.where(solved, change, 0.0).max(initial=0.0)


__all__ = ["effective_field", "relative_change", "relax"]
