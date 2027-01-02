"""Kernels of the rays through spherical shells: between the cells and the nucleus, to an observer, and
from everywhere to a cell.

**Cells and nucleus.** A ray from a cell to the nucleus only goes inwards, and a ray that leaves the nucleus
surface only goes outwards, so each crosses every shell at most once. All rays therefore fit
in arrays with one entry per shell; a shell that a ray does not cross has length zero.
Shells are ordered from the inside out. The line of sight, the projected velocity and the
profile average along a piece are those of `RTSolvers/ShellRays.py`.

**Observer.** A line of sight passes most shells twice, before and after its point of closest
approach, and misses the shells inside that point. Which shells it crosses follows from the grid
and the impact parameters alone, so the caller lists the crossings once (`crossed_shells` in
`RTSolvers/ShellRays.py`) and the kernels work on that list, `(ncross, ...)`.

**All directions at a cell**, for the Λ operator: the same list of crossings, for the rays that arrive at
one cell. Each line is transferred alone, so the pieces of a crossing are summed first: `K` and `E`
are constant in a shell, and the sum is exact. Two crossings of one shell stay separate.

Independent of the level populations are the directions, the pieces, the projected velocity and the
profiles.
"""

from __future__ import annotations

from .Radiation import escape_beta


def nucleus_directions(r, R_N, nodes, weights, xp):
    """Directions from radius `r (ncell,)` that end on the nucleus: `(eta, weight)`, `(ncell, nray)`.

    Gauss-Legendre in the polar angle between ``cos(theta_c) = -sqrt(1 - (R_N/r)^2)`` and pi;
    the weights are ``(1/2) sin(theta) dtheta``.
    """

    edge = xp.arccos(-xp.sqrt(xp.maximum(1.0 - (R_N / r) ** 2, 0.0)))[:, None]
    half = 0.5 * (xp.pi - edge)
    theta = edge + half * (nodes + 1.0)
    return xp.cos(theta), 0.5 * half * weights * xp.sin(theta)


def _split(start, end, fractions, xp):
    length = (end - start)[..., None]
    step = 1.0 / fractions.shape[0]
    return start[..., None] + length * fractions, start[..., None] + length * (fractions + step)


def inward_pieces(r, eta, rb, fractions, xp):
    """Where the rays ``eta < 0`` of each cell cross the shells: `(s_a, s_b)`, distances from the cell.

    `r (ncell,)`, `eta (ncell, nray)`, `rb (nshell + 1,)`; the result is
    `(ncell, nray, nshell, npiece)`, each crossing split into equal pieces that start at the
    `fractions` ``0, 1/n, 2/n, ...``. The radius ``R_k`` is crossed at
    ``s = -r eta - sqrt(R_k^2 - b^2)``, with ``b^2 = r^2 (1 - eta^2)``; boundaries outside the
    cell are moved to the cell.
    """

    b2 = (r[:, None] ** 2 * (1.0 - eta**2))[..., None]
    closest = (-r[:, None] * eta)[..., None]
    R = xp.minimum(rb, r[:, None])[:, None, :]
    s = closest - xp.sqrt(xp.maximum(R**2 - b2, 0.0))
    return _split(s[..., 1:], s[..., :-1], fractions, xp)


def outward_pieces(R_N, eta, rb, fractions, xp):
    """As `inward_pieces`, for rays ``eta > 0 (nray,)`` from the nucleus surface: `(nray, nshell, npiece)`."""

    b2 = (R_N**2 * (1.0 - eta**2))[:, None]
    s = (-R_N * eta)[:, None] + xp.sqrt(xp.maximum(rb**2 - b2, 0.0))
    return _split(s[:, :-1], s[:, 1:], fractions, xp)


def projected_velocity(x, b2, r, v, xp):
    """Gas velocity along the photon's direction, ``u = -v(R) x/R`` with ``R = sqrt(b^2 + x^2)``.

    ``x = r_i eta + s`` is the distance along the ray from its point of closest approach, `b2` the
    square of the impact parameter. ``R^2 = r_i^2 + 2 r_i eta s + s^2`` is the same number, but near the
    nucleus it is a small difference of large ones when ``r_i`` is large. `v` is linear between the
    cell radii `r` and constant beyond them.
    """

    R = xp.sqrt(b2 + x**2)
    return -xp.interp(R, r, v) * x / R


def shell_profile(s_a, s_b, r_i, eta, y, r, v, sigma_v, xp):
    """``D = Σ_pieces <phi_v> Δs`` of every shell, `(..., ny, nshell)`.

    `s_a`, `s_b` are `(..., nshell, npiece)`, `r_i` and `eta` the starting radius and direction,
    both `(...)`, `y (..., ny)` the velocities at which the profile is wanted. `v` is linear between the
    cell radii `r`; `sigma_v (nshell,)`. With the projected velocity ``u = -v(R) (r_i eta + s)/R``
    linear along a piece,

        ``<phi_v> = [Φ((y - u_a)/sigma_v) - Φ((y - u_b)/sigma_v)] / (u_b - u_a)``,

    and ``phi_v`` at the middle of the piece where ``|u_b - u_a| < 1e-4 sigma_v``.
    """

    start = (r_i * eta)[..., None, None]
    b2 = (r_i**2 * (1.0 - eta**2))[..., None, None]
    u_a = projected_velocity(start + s_a, b2, r, v, xp)
    u_b = projected_velocity(start + s_b, b2, r, v, xp)
    width = sigma_v[:, None]
    du = u_b - u_a
    still = xp.abs(du) < 1.0e-4 * width
    offset = y[..., None, None]                                    # (..., ny, 1, 1)
    u_a, u_b, du, still, ds = (
        a[..., None, :, :] for a in (u_a, u_b, du, still, s_b - s_a))
    z_a, z_b = (offset - u_a) / width, (offset - u_b) / width
    # Φ(z_a) - Φ(z_b) in the lower tail, where the difference keeps its precision
    flip = xp.where(z_a + z_b > 0.0, -1.0, 1.0)
    moving = flip * (xp.ndtr(flip * z_a) - xp.ndtr(flip * z_b)) / xp.where(still, 1.0, du)
    middle = xp.exp(-0.5 * (0.5 * (z_a + z_b)) ** 2) / (xp.sqrt(2.0 * xp.pi) * width)
    return xp.sum(xp.where(still, middle, moving) * ds, axis=-1)


def piece_profile(u, ds, y, sigma_v, xp):
    """``<phi_v> Δs`` of every piece, `(ncross, npiece, ny)`: the average of `shell_profile`, not summed.

    `u (ncross, npiece + 1)` is the projected velocity at the ends of the pieces, which neighbours
    share, `ds (ncross, npiece)` their lengths, `y` the velocities at which the profile is wanted,
    `(ny,)` or for each crossing `(ncross, 1, ny)`, and `sigma_v (ncross,)` the width in the crossed shell.
    """

    width = sigma_v[:, None, None]
    z = (y - u[..., None]) / width
    # Φ(z) from its small tail q = Φ(-|z|): the differences below keep their precision
    tail = xp.ndtr(-xp.abs(z))
    above = z > 0.0
    tail_a, tail_b, above_a, above_b = tail[:, :-1], tail[:, 1:], above[:, :-1], above[:, 1:]
    difference = xp.where(above_a,
                          xp.where(above_b, tail_b - tail_a, 1.0 - tail_a - tail_b),
                          xp.where(above_b, tail_a + tail_b - 1.0, tail_a - tail_b))
    du = (u[:, 1:] - u[:, :-1])[..., None]
    still = xp.abs(du) < 1.0e-4 * width
    middle = xp.exp(-0.5 * (0.5 * (z[:, :-1] + z[:, 1:])) ** 2) / (xp.sqrt(2.0 * xp.pi) * width)
    return xp.where(still, middle, difference / xp.where(still, 1.0, du)) * ds[..., None]


def ray_intensity(dtau, emission, table, I_end, xp):
    """Intensity at the observer, ``I = Σ_pieces e^{-τ_before} emission beta(Δτ) + I_end e^{-τ_total}``.

    `dtau` and `emission` are `(ncross, npiece, ny)`: ``Σ_lines K <phi_v> Δs`` and ``Σ_lines E <phi_v> Δs``.
    `table (nray, nslot)` holds the crossings of each ray from the observer outwards, filled up with
    `ncross`, which stands for an empty one; `I_end (nray, ny)`.
    """

    nray, nslot = table.shape
    _, npiece, ny = dtau.shape
    empty = xp.zeros((1, npiece, ny))      # not `0 * dtau`, which would spread a NaN to other rays

    def along_rays(a):
        return xp.take(xp.concatenate([a, empty], axis=0), table, axis=0).reshape(
            (nray, nslot * npiece, ny))

    path = along_rays(dtau)
    tau = xp.cumsum(path, axis=1)
    emitted = along_rays(emission * escape_beta(dtau, xp))
    return xp.sum(xp.exp(-(tau - path)) * emitted, axis=1) + I_end * xp.exp(-tau[:, -1])


def nucleus_correction(D, K, excess, ray_weight, freq_weight, xp):
    """``ΔjBar = Σ_rays w Σ_y w_y e^{-τ} [I_N(y) - jBar^ext]``, `(ncell, nline)`.

    `D (ncell, nray, ny, nshell)`, `K (nshell, nline)`, ``τ = Σ_shells D K``; `excess` is the bracket,
    `(nline,)` or `(ncell, nray, ny, nline)`.
    """

    tau = (D.reshape(-1, K.shape[0]) @ K).reshape(D.shape[:-1] + (K.shape[1],))
    weight = (ray_weight[:, :, None] * freq_weight)[..., None]
    return xp.sum(weight * xp.exp(-tau) * excess, axis=(1, 2))


def surface_field(D, K, E, weight, xp):
    """``F_in/pi`` at the nucleus surface, from the gas and as the transmitted part of the background.

    `D (nray, ny, nshell)` of the outward rays, `K` and `E` `(nshell, nline)`, `weight (nray,)` =
    ``2 eta d eta``. Returns two arrays `(ny, nline)`: ``Σ w Σ_shells e^{-τ_before} E D beta(K D)`` and
    ``Σ w e^{-τ_total}``. `K` and `E` are constant in a shell, so the sum over shells equals the sum
    over the pieces of each shell exactly, for any number of pieces.
    """

    path = D[..., None]
    dtau = path * K
    tau = xp.cumsum(dtau, axis=2)
    emitted = xp.exp(-(tau - dtau)) * (path * E) * escape_beta(dtau, xp)
    w = weight[:, None, None]
    return (xp.sum(w * xp.sum(emitted, axis=2), axis=0),
            xp.sum(w * xp.exp(-tau[:, :, -1]), axis=0))


def surface_coupling(D, K, weight, xp):
    """Share of each shell's source function in ``F_in/pi`` at the nucleus surface, `(ny, nshell, nline)`.

    ``Σ_rays w e^{-τ_before} (1 - e^{-Δτ})`` with the arguments of `surface_field`, whose part from the
    gas is the sum over the shells of this times ``S = E/K``.
    """

    dtau = D[..., None] * K
    before = xp.cumsum(dtau, axis=2) - dtau
    return xp.sum(weight[:, None, None, None] * xp.exp(-before) * -xp.expm1(-dtau), axis=0)


def lambda_row(D, K, E, weight, shell, table, slot, freq_weight, nshell, xp):
    """What the gas sends to one cell, averaged over directions and the profile, for each line alone.

    `D (ncross, ny)` is ``<phi_v> Δs`` of each crossing, `K` and `E` `(ncross, nline)` the opacity and
    emission there, `weight (ncross,)` the weight of its ray and `shell (ncross,)` its shell. `table`
    is that of `ray_intensity`; `slot (ncross,)` are the positions of the crossings in the
    flattened table. `K` must not be negative, as `line_states` ensures. Returns

    * ``Σ w Σ_y w_y e^{-τ_before} E D beta(Δτ)``, `(nline,)`, which needs no division by `K`;
    * the row of Λ, ``Σ w Σ_y w_y e^{-τ_before} (1 - e^{-Δτ})`` of each shell, `(nshell, nline)`;
    * ``e^{-τ_total}`` of each ray, `(nray, nline, ny)`.
    """

    nray, nslot = table.shape
    _, ny = D.shape
    nline = K.shape[1]
    path = D[:, None, :]
    dtau = path * K[:, :, None]
    along = xp.take(xp.concatenate([dtau, xp.zeros((1, nline, ny))], axis=0), table, axis=0)
    tau = xp.cumsum(along, axis=1)
    before = xp.take((tau - along).reshape((nray * nslot, nline, ny)), slot, axis=0)
    # (1 - e^{-Δτ}) = K D beta(Δτ): one factor serves the emission and the coupling
    share = weight[:, None] * ((xp.exp(-before) * path * escape_beta(dtau, xp)) @ freq_weight)
    coupling = xp.add_at((K * share).swapaxes(0, 1), shell, nshell).swapaxes(0, 1)
    return xp.sum(E * share, axis=0), coupling, xp.exp(-tau[:, -1])


def ray_average(intensity, weight, freq_weight, xp):
    """``Σ_rays w Σ_y w_y I``, `(nline,)`, of `intensity (nray, nline, ny)`."""

    return xp.sum(weight[:, None] * (intensity @ freq_weight), axis=0)


def reflected_coupling(reach, index, fraction, coupling, xp):
    """Row of Λ by way of the nucleus surface, `(nshell, nline)`, before the factor ``1 - epsilon``.

    `reach (nray, nline, ny)` is ``w w_y e^{-τ}`` of the rays that end on the nucleus, `coupling
    (npoint, nshell, nline)` the table of `surface_coupling`, read at `index` and `fraction`
    `(nray, ny)` as by `interpolate`. The weights are collected on the points of the table first.
    """

    nline = reach.shape[1]
    values = reach.swapaxes(0, 1).reshape((nline, -1))
    index, fraction = index.reshape(-1), fraction.reshape(-1)
    npoint = coupling.shape[0]
    on_points = (xp.add_at(values * (1.0 - fraction), index, npoint)
                 + xp.add_at(values * fraction, index + 1, npoint))
    return xp.einsum("ty,yst->st", on_points, coupling)


def interpolate(table, index, fraction, xp):
    """Linear interpolation between the rows `index` and `index + 1` of `table (ny, nline)`."""

    f = fraction[..., None]
    return xp.take(table, index, axis=0) * (1.0 - f) + xp.take(table, index + 1, axis=0) * f


__all__ = ["interpolate", "inward_pieces", "lambda_row", "nucleus_correction", "nucleus_directions",
           "outward_pieces", "piece_profile", "projected_velocity", "ray_average", "ray_intensity",
           "reflected_coupling", "shell_profile", "surface_coupling", "surface_field"]
