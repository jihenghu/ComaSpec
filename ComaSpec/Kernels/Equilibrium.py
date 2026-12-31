"""Kernels of the statistical equilibrium ``M n = rhs``, one linear system per cell."""

from __future__ import annotations


def equilibrium_system(P, production, destruction, n_tot, row, xp):
    """`(M, rhs)` from the pair rates `P (ncell, nlevel, nlevel)`.

    ``M_ij = P_ji`` for ``i != j`` and ``M_ii = -sum_j P_ij - D_i``; ``rhs_i = -P_i``, with
    `production` ``P_i`` and `destruction` ``D_i``, both `(ncell, nlevel)`. The equation of level
    `row` is replaced by ``sum_i n_i = n_tot``. A cell without molecules (``n_tot = 0``) gets the
    identity and a zero right-hand side, so its solution is zero.
    """

    identity = xp.eye(P.shape[1])
    normalization = identity[row] > 0.0
    active = n_tot > 0.0
    outflow = -xp.sum(P, axis=2) - destruction
    M = xp.where(identity > 0.0, outflow[:, :, None], P.swapaxes(1, 2))
    M = xp.where(normalization[:, None], 1.0, M)
    M = xp.where(active[:, None, None], M, identity)
    rhs = xp.where(normalization, n_tot[:, None], -production)
    return M, xp.where(active[:, None], rhs, 0.0)


def solve_populations(M, rhs, xp):
    """Level densities `(ncell, nlevel)` that solve ``M n = rhs``.

    Calls `solve`: for a singular matrix NumPy raises `LinAlgError`, JAX returns values that
    are not finite. The caller checks for both.
    """

    return xp.solve(M, rhs[..., None])[..., 0]


def clean_populations(populations, n_tot, tolerance, xp):
    """Set round-off negatives to zero and restore ``sum_i n_i = n_tot``: `(n, valid)`.

    `valid` has one value per cell, false where a density is below ``-tolerance n_tot``, too
    negative for round-off, or where nothing is left to normalize. Cells without molecules are
    set to zero.
    """

    valid = xp.all(populations >= -tolerance * n_tot[:, None], axis=1)
    active = n_tot > 0.0
    n = xp.where(active[:, None], xp.maximum(populations, 0.0), 0.0)
    total = xp.sum(n, axis=1)
    filled = active & (total > 0.0)
    valid = valid & (filled | ~active)
    scale = xp.where(filled, n_tot / xp.where(filled, total, 1.0), 1.0)
    return n * scale[:, None], valid


__all__ = ["clean_populations", "equilibrium_system", "solve_populations"]
