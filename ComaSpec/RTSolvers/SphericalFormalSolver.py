"""`SphericalFormalSolver` — emergent spectra of a spherical coma by long characteristics.

For every line of sight from the instrument (impact parameter `b`) the ray is
followed from the observer, or from the observer-side outer boundary if the
observer is outside the coma, back through the shells
(`ShellRayTracer.observer_rays`), each shell chord split into `n_sub` pieces
with the line-of-sight velocity linear within a piece, which makes the profile
average along the piece exact (`profile_path`; design D19). At a model
frequency `nu` the pieces carry

    ``Δτ = Σ_l K_l <phi_l>Δs``,   ``emission = Σ_l E_l <phi_l>Δs``

summed over the lines of the window, so overlapping lines (CH3OH A+/A−) are
absorbed and emitted together, and `transfer` integrates

    ``I = Σ_pieces e^-τ_before · emission · beta(Δτ) + I_end e^-τ_total``.

`I_end` is the background ``B_nu(T_bg)``; rays with ``b < R_N`` end on the
nucleus, which sends ``epsilon B_nu(T_B) + (1 - epsilon) B_nu(T_bg)`` when it
has a brightness temperature (the coma emission it reflects is neglected) and
otherwise only blocks the coma behind it.

The rays and the projected velocity along them are made once per solution, for the
shells each ray really crosses (kernels in `Kernels/ShellRays.py`). Where only one
line contributes, a whole shell counts as one piece: ``S = E/K`` is constant in it,
so the sum over its pieces is the same. Overlapping lines need the pieces, because
their mixture changes along the shell. If a method of the tracer was replaced, in a
subclass or otherwise, the rays are traced by calling it, block by block.

Each line is evaluated only where ``|y| <= v_max + 6 sigma + |Δv|`` and the
frequencies are processed `block` at a time, so a wide window with many lines
costs in proportion to the frequencies the lines actually cover.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import ShellRays as kernels
from ..Utils.Backend import NUMPY
from .FormalRTSolver import FormalRTSolver
from .RTSolver import T_CMB, common_width, line_states, planck
from .ShellRays import ShellRayTracer, SortedGrid, library_tracer


def crossed_shells(rb, rays):
    """The shell crossings of `ShellRayTracer.observer_rays`, as `(ray, shell, s_a, s_b, table)`.

    The first four have one entry per crossing: the ray, the shell (inside out) and the
    distances from the receiving point between which the ray is in it. Crossings are ordered by
    ray, then outwards along the ray. `table (nray, nslot)` holds the crossings of each ray,
    filled up with the number of crossings. All depend on the grid and the rays only.
    """

    r_i, b, hits = rays["r_i"], np.sqrt(rays["b2"])[:, None], rays["hits"][:, None]
    half_chord = lambda R: np.sqrt(np.maximum((R - b) * (R + b), 0.0))
    closest = rays["s_c"][:, None]
    half = half_chord(rb)                                  # half chord inside each boundary
    half_in = half_chord(np.minimum(rb, r_i))              # not beyond the observer
    entered = rb[1:] > b                                   # the shell reaches down to the ray
    passed = rb[:-1] > b                                   # and the ray continues inside it
    # inwards, to the inner boundary of the shell, or through to its far side
    near_a = np.maximum(closest - half_in[:, 1:], 0.0)
    near_b = np.where(passed, np.maximum(closest - half_in[:, :-1], 0.0), closest + half[:, 1:])
    near = entered & (near_b > near_a)          # shells behind the observer have length zero
    # outwards again, unless the ray ended on the nucleus
    far = passed & ~hits

    ncell = rb.size - 1
    along = np.concatenate([np.arange(ncell)[::-1], np.arange(ncell)])
    ray, slot = np.nonzero(np.concatenate([near[:, ::-1], far], axis=1))
    s_a = np.concatenate([near_a[:, ::-1], closest + half[:, :-1]], axis=1)[ray, slot]
    s_b = np.concatenate([near_b[:, ::-1], closest + half[:, 1:]], axis=1)[ray, slot]
    position = np.arange(ray.size) - np.searchsorted(ray, ray)
    table = np.full((b.size, int(position.max()) + 1), ray.size)
    table[ray, position] = np.arange(ray.size)
    return ray, along[slot], s_a, s_b, table


class SphericalFormalSolver(FormalRTSolver):
    """Formal solution along observer rays through a spherical coma."""

    def __init__(self, *, n_sub=4, block=64, velocity_offset=0.0,
                 background_temperature=T_CMB, n_ray=64):
        super().__init__(velocity_offset=velocity_offset,
                         background_temperature=background_temperature, n_ray=n_ray)
        self.tracer = ShellRayTracer(n_sub=n_sub)
        self.block = max(1, int(block))

    @property
    def n_sub(self):
        return self.tracer.n_sub

    def intensity(self, coma, molecule, lines, impact_parameter, nu, *, distance=None):
        nu = np.asarray(nu, dtype=np.float64)
        order = coma.inner_to_outer_indices()
        grid = SortedGrid(coma, order)
        rays = self.tracer.observer_rays(grid, impact_parameter, distance)
        states = line_states(coma, molecule, lines, background_temperature=self.background_temperature)
        sigma = common_width(states, lines, name=type(self).__name__)[order]
        K, E = states.K[order].T, states.E[order].T        # (nline, ncell)

        boundary = self.boundary_intensity(coma, rays["hits"], nu)     # (nray, nnu)
        intensity = boundary.copy()
        reach = self.velocity_reach(coma, molecule)
        y = np.stack([self.sample_velocity(line, nu) for line in lines])   # (nline, nnu)
        integrate = self._integrate if library_tracer(self.tracer) else self._integrate_by_tracer
        integrate(grid, rays, sigma, K, E, y, reach, boundary, intensity)
        return intensity, boundary

    def _integrate(self, grid, rays, sigma, K, E, y, reach, boundary, intensity):
        """Write the intensity at every frequency that a line reaches into `intensity`."""

        ray, shell, s_a, s_b, table = crossed_shells(grid.rb, rays)
        n_sub = self.tracer.n_sub
        s = s_a[:, None] + (s_b - s_a)[:, None] * (np.arange(n_sub + 1) / n_sub)
        u = kernels.projected_velocity(s - rays["s_c"][ray, None], rays["b2"][ray, None],
                                       grid.r, grid.v, NUMPY)
        ds = np.diff(s, axis=1)
        sigma, K, E = sigma[shell], K[:, shell, None, None], E[:, shell, None, None]

        inside = np.abs(y) <= reach                                        # (nline, nnu)
        count = inside.sum(axis=0)
        # for one line the sum over the pieces of a shell is exact (K is never negative)
        for columns, merge in ((np.flatnonzero(count == 1), True),
                               (np.flatnonzero(count > 1), False)):
            for first in range(0, columns.size, self.block):
                cols = columns[first:first + self.block]
                dtau = np.zeros((ray.size, 1 if merge else n_sub, cols.size))
                emission = np.zeros_like(dtau)
                for t in np.flatnonzero(inside[:, cols].any(axis=1)):
                    here = inside[t, cols]
                    D = kernels.piece_profile(u, ds, y[t, cols][here], sigma, NUMPY)
                    if merge:
                        D = D.sum(axis=1, keepdims=True)
                    dtau[:, :, here] += K[t] * D
                    emission[:, :, here] += E[t] * D
                intensity[:, cols] = kernels.ray_intensity(dtau, emission, table, boundary[:, cols], NUMPY)

    def _integrate_by_tracer(self, grid, rays, sigma, K, E, y, reach, boundary, intensity):
        """As `_integrate`, by calling `profile_path` and `transfer` of the tracer."""

        active = np.flatnonzero((np.abs(y) <= reach).any(axis=0))
        nray = rays["s_c"].size
        for start in range(0, active.size, self.block):
            cols = active[start:start + self.block]
            dtau = emission = None
            for t in range(y.shape[0]):
                inside = np.abs(y[t, cols]) <= reach
                if not inside.any():
                    continue
                y_line = np.broadcast_to(y[t, cols][inside], (nray, int(inside.sum())))
                D, shell = self.tracer.profile_path(grid, sigma, rays, y_line)
                if dtau is None:
                    dtau = np.zeros(D.shape[:2] + (cols.size,))
                    emission = np.zeros_like(dtau)
                dtau[:, :, inside] += K[t][shell][..., None] * D
                emission[:, :, inside] += E[t][shell][..., None] * D
            intensity[:, cols], _, _ = self.tracer.transfer(dtau, emission, boundary[:, cols])

    def boundary_intensity(self, coma, hits, nu):
        """`I_end (nray, nnu)`: the background, or the nucleus continuum on rays that hit it."""

        background = planck(nu, self.background_temperature)
        boundary = np.broadcast_to(background, (hits.size, nu.size)).copy()
        nucleus = getattr(coma, "nucleus", None)
        if nucleus is not None and nucleus.brightness_temperature is not None and hits.any():
            eps = nucleus.emissivity
            boundary[hits] = eps * planck(nu, nucleus.brightness_temperature) + (1.0 - eps) * background
        return boundary

    def __repr__(self) -> str:
        return (f"{self.name}(n_sub={self.n_sub}, block={self.block}, "
                f"velocity_offset={self.velocity_offset:g}, "
                f"background_temperature={self.background_temperature:g}, n_ray={self.n_ray})")


__all__ = ["SphericalFormalSolver"]
