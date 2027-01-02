"""Ray tracing through spherical shells: the long-characteristic kernel shared by
`SphericalLambdaSolver` (rays from every cell over directions) and
`SphericalFormalSolver` (observer rays at impact parameters); design D19.

From a point at radius ``r_i`` a ray is followed backwards along ``d``,
``eta = d·r_hat`` its direction cosine. At path length ``s`` it is at radius

    ``R(s) = sqrt(r_i^2 + 2 r_i eta s + s^2) = sqrt(b^2 + (r_i eta + s)^2)``,

crossing each shell boundary ``R_k`` at ``s = -r_i eta ± sqrt(R_k^2 - b^2)`` with
impact parameter ``b = r_i sqrt(1 - eta^2)``. Rays with
``eta < -sqrt(1 - (R_N/r_i)^2)`` end on the nucleus, the rest leave through the
outer boundary. Directions come in three families — outward, inward missing the
nucleus, nucleus-bound — each with its own Gauss–Legendre rule in the polar
angle, so the family edges are quadrature boundaries. Each chord between two
crossings lies in one shell and is split into `n_sub` pieces.

The gas velocity projected on the photon's direction of propagation (``-d``) is
``u(s) = -v(R) (r_i eta + s)/R``. Within a piece `u` is taken linear in `s`,
which makes the profile average along the piece exact:

    ``<phi_v>_piece Δs = Δs/(u_b - u_a) · [Φ((y-u_a)/sigma) - Φ((y-u_b)/sigma)]``

with `Φ` the normal CDF — the static ``Δs phi_v(y - u)`` when the velocity
change vanishes, the Sobolev resonance length when it is large.

Observer rays (`observer_rays`) are the same record with the receiving point on
the observer-side outer boundary, ``r_i = R_out`` and ``eta = -sqrt(1 - b²/R_out²)``,
or at the observer itself, ``r_i = D``, when it is inside the coma (design D20);
``u`` is the gas velocity toward the observer.

`profile_path` is geometry and profiles: it depends on the grid, the velocity
and the Doppler widths, not on the populations. `transfer` applies opacity and
emission, summed over any lines that share a piece, and integrates the ray.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

from ..Utils.Validation import ValidationError
from .RTSolver import escape_beta

_SQRT_2PI = np.sqrt(2.0 * np.pi)


class ShellRayTracer:
    """Direction and frequency quadrature plus the piecewise profile path integral.

    `n_mu` Gauss–Legendre nodes (in the polar angle) for the outward rays and
    for the inward rays that miss the nucleus, `n_mu_nucleus` for the rays that
    end on it; `n_freq` Gauss–Hermite nodes over the receiving profile; `n_sub`
    pieces per shell chord.
    """

    def __init__(self, *, n_mu=16, n_mu_nucleus=8, n_freq=12, n_sub=3):
        for label, value in (("n_mu", n_mu), ("n_mu_nucleus", n_mu_nucleus),
                             ("n_freq", n_freq), ("n_sub", n_sub)):
            if int(value) < 1:
                raise ValidationError(f"{label} must be at least 1")
        self.n_mu = int(n_mu)
        self.n_mu_nucleus = int(n_mu_nucleus)
        self.n_freq = int(n_freq)
        self.n_sub = int(n_sub)
        self._legendre = np.polynomial.legendre.leggauss(self.n_mu)
        self._legendre_nucleus = np.polynomial.legendre.leggauss(self.n_mu_nucleus)
        x, w = np.polynomial.hermite_e.hermegauss(self.n_freq)
        self.x_freq = x                       # in units of the receiving sigma_v
        self.w_freq = w / w.sum()             # sum to one: the profile is normalized

    @property
    def nucleus_rays(self):
        """Index of the nucleus-bound family in the output of :meth:`rays` (listed first)."""

        return slice(0, self.n_mu_nucleus)

    def rays(self, grid, k, *, nucleus_only=False):
        """Directions, weights and path endpoints for receiving cell `k` (sorted order).

        Weights are ``(1/2) sin(theta) dtheta``: summed over all families they
        average over the sphere. `nucleus_only` returns just the nucleus-bound
        family.
        """

        r_i = grid.r[k]
        R_N, R_out = grid.rb[0], grid.rb[-1]
        theta_c = np.arccos(-np.sqrt(max(0.0, 1.0 - (R_N / r_i) ** 2)))

        def family(nodes_weights, lo, hi):
            nodes, weights = nodes_weights
            half = 0.5 * (hi - lo)
            theta = lo + half * (nodes + 1.0)
            return np.cos(theta), 0.5 * half * weights * np.sin(theta)

        eta_nuc, w_nuc = family(self._legendre_nucleus, theta_c, np.pi)
        if nucleus_only:
            eta, weight = eta_nuc, w_nuc
        else:
            eta_in, w_in = family(self._legendre, 0.5 * np.pi, theta_c)
            eta_out, w_out = family(self._legendre, 0.0, 0.5 * np.pi)
            eta = np.concatenate([eta_nuc, eta_in, eta_out])
            weight = np.concatenate([w_nuc, w_in, w_out])
        hits = np.zeros(eta.size, bool)
        hits[: eta_nuc.size] = True

        b2 = r_i**2 * (1.0 - eta**2)
        s_c = -r_i * eta
        s_end = np.where(
            hits,
            s_c - np.sqrt(np.maximum(R_N**2 - b2, 0.0)),
            s_c + np.sqrt(np.maximum(R_out**2 - b2, 0.0)),
        )
        return {"eta": eta, "weight": weight, "s_c": s_c, "b2": b2, "s_end": s_end, "r_i": r_i,
                "hits": hits}

    @staticmethod
    def observer_rays(grid, impact_parameter, distance=None):
        """Lines of sight at impact parameters `b` [m] (sorted grid).

        An observer at `distance` [m] from the nucleus centre inside the coma
        receives the rays where it is, so only the gas in front of it counts.
        From outside (``distance >= R_out``, or `None`: infinitely far) they
        are received at the observer-side outer boundary. Each ray is followed
        back to the far boundary, or to the nucleus surface where ``b < R_N``;
        the record has the layout of :meth:`rays` (``"hits"`` marks nucleus-bound
        rays).
        """

        b = np.asarray(impact_parameter, dtype=np.float64)
        R_N, R_out = grid.rb[0], grid.rb[-1]
        r_i = R_out if distance is None else min(float(distance), R_out)
        if not r_i > R_N:
            raise ValidationError(f"the observer (distance {distance:g} m) must be outside "
                                  f"the nucleus (R_N = {R_N:g} m)")
        if b.ndim != 1 or np.any(b < 0.0) or np.any(b >= r_i):
            raise ValidationError(f"impact parameters must lie in [0, {r_i:g} m), the radius "
                                  "at which the rays are received")
        b2 = b**2
        s_c = np.sqrt((r_i - b) * (r_i + b))          # receiving point to closest approach
        hits = b < R_N
        s_end = np.where(hits, s_c - np.sqrt(np.maximum((R_N - b) * (R_N + b), 0.0)),
                         s_c + np.sqrt(np.maximum((R_out - b) * (R_out + b), 0.0)))
        return {"eta": -s_c / r_i, "weight": np.ones_like(b), "s_c": s_c, "b2": b2,
                "s_end": s_end, "r_i": r_i, "hits": hits}

    @staticmethod
    def transfer(dtau, emission, I_end):
        """Integrate the pieces of each ray toward its receiving point.

        `dtau` and `emission` are ``(nray, npiece, nfreq)``: the optical depth
        ``Σ_l K_l <phi_l> Δs`` and emission measure ``Σ_l E_l <phi_l> Δs`` of each
        piece, summed over the lines that share it, ordered from the receiving
        point outward. A piece emits ``S (1 - e^-Δτ) = emission · beta(Δτ)``, so

            ``I = Σ_pieces e^-τ_before · emission · beta(Δτ) + I_end e^-τ_total``.

        Returns ``(I, attenuation, transmitted)``: the intensity at the
        receiving point, ``e^-τ_before`` per piece, and ``e^-τ_total`` per ray.
        """

        tau_before = np.cumsum(dtau, axis=1) - dtau
        attenuation = np.exp(-tau_before)
        emitted = emission * escape_beta(dtau)
        transmitted = np.exp(-(tau_before[:, -1, :] + dtau[:, -1, :]))
        intensity = (attenuation * emitted).sum(axis=1) + I_end * transmitted
        return intensity, attenuation, transmitted

    def receiving_nodes(self, grid, sigma, rays, k):
        """Gauss–Hermite nodes about receiving cell `k`'s own line center ``u_k = -v_k eta``."""

        return (-grid.v[k] * rays["eta"])[:, None] + sigma[k] * self.x_freq[None, :]

    def profile_path(self, grid, sigma, rays, y):
        """``<phi_v> Δs`` per ray, piece and frequency `y (nray, ny)`, and each piece's shell."""

        eta, s_c, b2, s_end = (rays[key] for key in ("eta", "s_c", "b2", "s_end"))

        b = np.sqrt(b2)[:, None]
        disc = (grid.rb - b) * (grid.rb + b)
        root = np.sqrt(np.maximum(disc, 0.0))
        crossings = np.concatenate([s_c[:, None] - root, s_c[:, None] + root], axis=1)
        limit = s_end[:, None] * (1.0 - 1.0e-12)
        real = np.concatenate([disc > 0.0, disc > 0.0], axis=1)
        valid = real & (crossings > 0.0) & (crossings < limit)
        crossings = np.where(valid, crossings, s_end[:, None])   # pad with zero-length segments
        points = np.sort(np.concatenate(
            [np.zeros((eta.size, 1)), crossings, s_end[:, None]], axis=1), axis=1)
        points = points[:, : int(valid.sum(axis=1).max()) + 2]     # drop all-padding columns

        # Split every chord into n_sub pieces.
        a, b = points[:, :-1], points[:, 1:]
        f = np.arange(self.n_sub) / self.n_sub
        s_a = (a[..., None] + (b - a)[..., None] * f).reshape(eta.size, -1)
        s_b = (a[..., None] + (b - a)[..., None] * (f + 1.0 / self.n_sub)).reshape(eta.size, -1)
        ds = s_b - s_a

        # from closest approach: the other form of R(s) loses digits if r_i is much larger
        radius = lambda s: np.sqrt(b2[:, None] + (s - s_c[:, None]) ** 2)
        R_a, R_b, R_m = radius(s_a), radius(s_b), radius(0.5 * (s_a + s_b))
        shell = np.clip(np.searchsorted(grid.rb, R_m, side="right") - 1, 0, grid.ncell - 1)
        u_a = -grid.velocity(R_a) * (s_a - s_c[:, None]) / R_a
        u_b = -grid.velocity(R_b) * (s_b - s_c[:, None]) / R_b

        sig = sigma[shell][..., None]
        z_a = (y[:, None, :] - u_a[..., None]) / sig
        z_b = (y[:, None, :] - u_b[..., None]) / sig
        du = (u_b - u_a)[..., None]

        # Φ(z_a) - Φ(z_b) = Φ(-z_b) - Φ(-z_a): evaluate in the lower tail, where
        # the CDF is small and the difference keeps its precision.
        flip = np.where((z_a + z_b) > 0.0, -1.0, 1.0)
        cdf_diff = flip * (ndtr(flip * z_a) - ndtr(flip * z_b))
        static = np.abs(du) < 1.0e-4 * sig
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_phi = cdf_diff / du
        if np.any(static):
            # Velocity change negligible across the piece: the profile at its midpoint.
            z_m = 0.5 * (z_a + z_b)
            phi_mid = np.exp(-0.5 * z_m**2) / (_SQRT_2PI * sig)
            mean_phi = np.where(static, phi_mid, mean_phi)
        return mean_phi * ds[..., None], shell

    def surface_incidence(self, grid, sigma, K, E):
        """Radiation arriving at the nucleus surface, ``F_in/pi``, split by origin.

        From a surface point the rays that reach it come from the outward
        hemisphere only, and — the nucleus being convex — end on the outer
        boundary. ``F_in/pi = 2∫_0^1 I_in(y, eta) eta d eta`` is tabulated on a
        uniform velocity grid wide enough for every line center in the coma.
        """

        rays = surface_rays(grid, *self._legendre)
        eta, weight = rays["eta"], rays["weight"]

        span = np.max(np.abs(grid.v)) + 6.0 * np.max(sigma)
        step = 0.25 * np.min(sigma)
        y_grid = np.linspace(-span, span, int(np.ceil(2.0 * span / step)) + 1)
        D, shell = self.profile_path(grid, sigma, rays, np.broadcast_to(y_grid, (eta.size, y_grid.size)))

        ncell, ntrans = K.shape
        from_gas = np.zeros((y_grid.size, ntrans))
        from_background = np.zeros((y_grid.size, ntrans))
        via = np.zeros((ncell, y_grid.size, ntrans))
        w = weight[:, None, None]
        for t in range(ntrans):
            dtau = K[shell, t][..., None] * D
            tau_before = np.cumsum(dtau, axis=1) - dtau
            attenuation = np.exp(-tau_before)
            emitted = E[shell, t][..., None] * D * escape_beta(dtau)
            from_gas[:, t] = np.sum(w * attenuation * emitted, axis=(0, 1))
            from_background[:, t] = np.sum(
                weight[:, None] * np.exp(-(tau_before[:, -1, :] + dtau[:, -1, :])), axis=0)
            np.add.at(via[:, :, t], shell.ravel(),
                      (w * attenuation * -np.expm1(-dtau)).reshape(-1, y_grid.size))
        return SurfaceField(y_grid, from_gas, from_background, via)


def surface_rays(grid, nodes, weights):
    """The rays that arrive at a point of the nucleus surface, as a record like that of `ShellRayTracer.rays`.

    `nodes` and `weights` are a Gauss-Legendre rule, used in the polar angle of the outward
    hemisphere. The weights of the rays are ``2 eta d eta``, so that the weighted sum of the
    intensities is ``F_in/pi``. No ray ends on the nucleus, which is convex.
    """

    R_N, R_out = grid.rb[0], grid.rb[-1]
    theta = 0.25 * np.pi * (nodes + 1.0)
    eta = np.cos(theta)
    weight = 2.0 * eta * np.sin(theta) * 0.25 * np.pi * weights    # 2 eta d eta
    b2 = R_N**2 * (1.0 - eta**2)
    s_c = -R_N * eta
    return {"eta": eta, "weight": weight, "s_c": s_c, "b2": b2, "r_i": R_N,
            "s_end": s_c + np.sqrt(np.maximum(R_out**2 - b2, 0.0)),
            "hits": np.zeros(eta.size, bool)}


def crossed_shells(rb, rays):
    """The shell crossings of `rays`, `observer_rays` or `surface_rays`: `(ray, shell, s_a, s_b, table)`.

    The first four have one entry per crossing: the ray, the shell (inside out) and the
    distances from the receiving point between which the ray is in it. Crossings are ordered by
    ray, then outwards along the ray. `table (nray, nslot)` holds the crossings of each ray,
    filled up with the number of crossings. All depend on the grid and the rays only.
    """

    r_i, b, hits = rays["r_i"], np.sqrt(rays["b2"])[:, None], rays["hits"][:, None]
    half_chord = lambda R: np.sqrt(np.maximum((R - b) * (R + b), 0.0))
    closest = rays["s_c"][:, None]                         # negative on a ray that starts outwards
    half = half_chord(rb)                                  # half chord inside each boundary
    half_in = half_chord(np.minimum(rb, r_i))              # not beyond the receiving point
    entered = rb[1:] > b                                   # the shell reaches down to the ray
    passed = rb[:-1] > b                                   # and the ray continues inside it
    # inwards, to the inner boundary of the shell, or through to its far side
    near_a = np.maximum(closest - half_in[:, 1:], 0.0)
    near_b = np.where(passed, np.maximum(closest - half_in[:, :-1], 0.0), closest + half[:, 1:])
    near = entered & (near_b > near_a)          # shells behind the receiving point have length zero
    # outwards again, unless the ray ended on the nucleus
    far_a, far_b = np.maximum(closest + half[:, :-1], 0.0), closest + half[:, 1:]
    far = passed & ~hits & (far_b > far_a)

    ncell = rb.size - 1
    along = np.concatenate([np.arange(ncell)[::-1], np.arange(ncell)])
    ray, slot = np.nonzero(np.concatenate([near[:, ::-1], far], axis=1))
    s_a = np.concatenate([near_a[:, ::-1], far_a], axis=1)[ray, slot]
    s_b = np.concatenate([near_b[:, ::-1], far_b], axis=1)[ray, slot]
    position = np.arange(ray.size) - np.searchsorted(ray, ray)
    table = np.full((b.size, int(position.max()) + 1), ray.size)
    table[ray, position] = np.arange(ray.size)
    return ray, along[slot], s_a, s_b, table


class NucleusBoundary:
    """What a radiative nucleus sends into the coma, transition by transition.

    ``I_N(y) = epsilon B_nu(T_B) + (1 - epsilon) F_in(y)/pi``, split into the
    part the gas does not make (thermal emission and reflected background) and
    the reflected gas emission, with the latter's per-shell weights for `Λ`.
    """

    def __init__(self, nucleus, molecule, surface):
        self.nucleus = nucleus
        self.albedo = nucleus.reflectance
        self.thermal = np.array([nucleus.thermal_intensity(line.nu_ul)
                                 for line in molecule.transitions])
        self.surface = surface

    @classmethod
    def from_coma(cls, coma, molecule, tracer, grid, sigma, K, E):
        """`None` unless `coma.nucleus` has a brightness temperature."""

        nucleus = getattr(coma, "nucleus", None)
        if nucleus is None or not nucleus.radiative:
            return None
        surface = tracer.surface_incidence(grid, sigma, K, E) if nucleus.reflectance > 0.0 else None
        return cls(nucleus, molecule, surface)

    def intensity(self, y, t, J_ext):
        """``(external, reflected_gas, via)`` at frequencies `y`, transition `t`.

        ``I_N = external + reflected_gas``; ``reflected_gas = sum_j via_j S_j``,
        `via` shaped ``(ncell,) + y.shape``.
        """

        y = np.asarray(y)
        if self.surface is None:
            return (np.full(y.shape, self.thermal[t]), np.zeros(y.shape), None)
        from_gas, from_background, via = self.surface.at(y, t)
        external = self.thermal[t] + self.albedo * from_background * J_ext
        return external, self.albedo * from_gas, self.albedo * via


class SurfaceField:
    """``F_in/pi`` at the nucleus surface on a uniform velocity grid, by origin.

    `from_gas` is the part emitted by the coma, `from_background` the
    transmitted fraction of the outer-boundary field, and `via` the per-shell
    weights with ``from_gas = sum_j via_j S_j`` — the surface's row of `Λ`.
    """

    def __init__(self, y, from_gas, from_background, via):
        self.y, self.from_gas, self.from_background, self.via = y, from_gas, from_background, via

    def at(self, y, t):
        """Linear interpolation of the three fields of transition `t` at `y` (any shape)."""

        position = (np.asarray(y) - self.y[0]) / (self.y[1] - self.y[0])
        index = np.clip(np.floor(position).astype(int), 0, self.y.size - 2)
        frac = np.clip(position - index, 0.0, 1.0)
        lerp = lambda table: table[..., index] * (1.0 - frac) + table[..., index + 1] * frac
        return (lerp(self.from_gas[:, t]), lerp(self.from_background[:, t]),
                lerp(self.via[:, :, t]))


class SortedGrid:
    """The coma's radial grid in inner-to-outer order, with ``v(R)`` interpolation."""

    def __init__(self, coma, order):
        self.order = order
        self.ncell = coma.ncell
        self.r = coma.xcell[order]
        self.v = coma.radial_velocity[order]
        self.rb = np.sort(coma.xbound)

    def velocity(self, R):
        """Radial velocity at any radius: linear between cell centers, flat beyond."""

        return np.interp(R, self.r, self.v)


#: The methods whose work `NucleusPaths`, `CellPaths` and `SphericalFormalSolver` do with kernels, mostly
#: without calling them, as defined above. A method used for the nucleus term or the Λ operator
#: cell by cell, or for the formal solution, belongs in this list.
_LIBRARY_METHODS = [
    (cls, name, vars(cls)[name]) for cls, names in (
        (ShellRayTracer, ("nucleus_rays", "rays", "receiving_nodes", "profile_path", "surface_incidence",
                          "observer_rays", "transfer")),
        (NucleusBoundary, ("__init__", "from_coma", "intensity")),
        (SurfaceField, ("__init__", "at")),
        (SortedGrid, ("velocity",)),
    ) for name in names]


def class_method_replaced():
    """Whether one of `_LIBRARY_METHODS` was replaced on its class, e.g. by `mock.patch.object`."""

    return any(vars(cls).get(name) is not method for cls, name, method in _LIBRARY_METHODS)


def library_tracer(tracer):
    """Whether `tracer` is a `ShellRayTracer` with no method replaced, which the kernels reproduce.

    Not for a subclass, nor if a method was replaced on the tracer or on one of the classes above.
    """

    return (type(tracer) is ShellRayTracer and not class_method_replaced() and not any(
        callable(getattr(ShellRayTracer, name, None)) for name in vars(tracer)))


__all__ = ["NucleusBoundary", "ShellRayTracer", "SortedGrid", "SurfaceField",
           "class_method_replaced", "crossed_shells", "library_tracer"]
