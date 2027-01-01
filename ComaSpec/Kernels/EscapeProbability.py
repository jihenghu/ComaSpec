"""Kernels of the Sobolev escape probability (`LocalEscapeProbabilitySolver`)."""

from __future__ import annotations

from .Radiation import escape_beta, trapped_per_tau


def line_of_sight_gradient(divergence, dvdr, mu, floor, xp):
    """``|dv_los/ds| = |mu^2 dv/dr + (1 - mu^2) v/r|``, at least `floor`; `(ncell, n_mu)`.

    `divergence` is ``v/r`` and `dvdr` ``dv/dr``, both `(ncell,)`; `mu (n_mu,)`.
    """

    mu2 = mu**2
    return xp.maximum(xp.abs(mu2 * dvdr[:, None] + (1.0 - mu2) * divergence[:, None]), floor)


def sobolev_field(K, E, J_ext, gradient, weights, xp):
    """``jBar = <(1 - beta)/tau · tau S> + <beta> J_ext``: `(jBar, escape, lambda_star)`, `(ncell, nline)`.

    ``tau = K/|dv_los/ds|`` and ``tau S = E/|dv_los/ds|``; `gradient (ncell, n_mu)`, and ``<...>`` is the
    sum over the directions with `weights (n_mu,)`. ``escape = <beta>``, and
    ``lambda_star = <1 - beta>`` is formed as ``<(1 - beta)/tau · tau>``, like the trapped term:
    ``1 - <beta>`` would lose ``~eps/tau`` to cancellation in a thin direction, and
    ``lambda_star · S`` would then differ from the trapped part of `jBar` by more than round-off.
    """

    tau = K[:, :, None] / gradient[:, None, :]
    trapped = trapped_per_tau(tau, xp)
    escape = escape_beta(tau, xp) @ weights
    jBar = (trapped * (E[:, :, None] / gradient[:, None, :])) @ weights + escape * J_ext
    return jBar, escape, (trapped * tau) @ weights


__all__ = ["line_of_sight_gradient", "sobolev_field"]
