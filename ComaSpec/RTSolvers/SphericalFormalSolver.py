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
nucleus. When it has a brightness temperature it sends

    ``I_N = epsilon B_nu(T_B) + (1 - epsilon) F_in/pi``,

the same surface as in the population solve: `F_in` is the emission of the coma that
arrives at the surface and the background that the coma lets through, integrated
along `N_SURFACE` directions with all lines of the window together. Otherwise it
only blocks the coma behind it.

The continuum that is subtracted from the spectrum is ``epsilon B_nu(T_B) +
(1 - epsilon) B_nu(T_bg)``, the surface without a coma. What the nucleus
reflects of the coma emission is therefore part of the line.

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
from .ShellRays import ShellRayTracer, SortedGrid, crossed_shells, library_tracer, surface_rays

#: Directions over the sky of the nucleus surface, for the radiation it reflects.
N_SURFACE = 16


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
        reach = self._reach(coma, molecule, lines)
        y = np.stack([self.sample_velocity(line, nu) for line in lines])   # (nline, nnu)
        integrate = self._integrate if library_tracer(self.tracer) else self._integrate_by_tracer
        solve = lambda rays, I_end: self._solve_rays(
            integrate, grid, rays, sigma, K, E, y, reach, I_end)

        entering = boundary
        albedo = self._albedo(coma) if rays["hits"].any() else 0.0
        if albedo > 0.0:
            surface = surface_rays(grid, *np.polynomial.legendre.leggauss(N_SURFACE))
            background = np.broadcast_to(planck(nu, self.background_temperature),
                                         (surface["eta"].size, nu.size))
            # the continuum has the background reflected as if there were no coma
            change = surface["weight"] @ (solve(surface, background) - background)
            entering = boundary.copy()
            entering[rays["hits"]] += albedo * change
        return solve(rays, entering), boundary

    @staticmethod
    def _solve_rays(integrate, grid, rays, sigma, K, E, y, reach, I_end):
        """Intensity at the receiving end of `rays`, which `I_end` enters at the far end."""

        intensity = I_end.copy()
        integrate(grid, rays, sigma, K, E, y, reach, I_end, intensity)
        return intensity

    def _albedo(self, coma):
        """Reflectance of the nucleus; 0 if it is not radiative or `boundary_intensity` was replaced.

        A `boundary_intensity` of a user is all that leaves the surface: nothing is added to it.
        """

        nucleus = getattr(coma, "nucleus", None)
        own = getattr(self.boundary_intensity, "__func__", None) is _LIBRARY_BOUNDARY
        return nucleus.reflectance if own and nucleus is not None and nucleus.radiative else 0.0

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
        """The continuum `(nray, nnu)`: the background, or the nucleus without a coma on rays that hit it.

        It is subtracted from the spectrum. `intensity` adds the change of the reflected radiation
        by the coma to what enters the rays, unless this method is replaced.
        """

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


_LIBRARY_BOUNDARY = SphericalFormalSolver.boundary_intensity

__all__ = ["SphericalFormalSolver"]
