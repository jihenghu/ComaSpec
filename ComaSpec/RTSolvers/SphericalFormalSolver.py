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

Each line is evaluated only where ``|y| <= v_max + 6 sigma + |Δv|`` and the
frequencies are processed `block` at a time, so a wide window with many lines
costs in proportion to the frequencies the lines actually cover.
"""

from __future__ import annotations

import numpy as np

from .FormalRTSolver import FormalRTSolver
from .RTSolver import T_CMB, line_state, planck
from .ShellRays import ShellRayTracer, SortedGrid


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
        states = [line_state(coma, molecule, line, background_temperature=self.background_temperature)
                  for line in lines]
        sigma = states[0].sigma_v[order]                   # velocity space: line-independent
        K = [s.K[order] for s in states]
        E = [s.E[order] for s in states]

        boundary = self.boundary_intensity(coma, rays["hits"], nu)     # (nray, nnu)
        intensity = boundary.copy()
        reach = self.velocity_reach(coma, molecule)
        y = np.stack([self.sample_velocity(line, nu) for line in lines])   # (nline, nnu)
        active = np.flatnonzero((np.abs(y) <= reach).any(axis=0))
        nray = rays["s_c"].size
        for start in range(0, active.size, self.block):
            cols = active[start:start + self.block]
            dtau = emission = None
            for t in range(len(lines)):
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
        return intensity, boundary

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
