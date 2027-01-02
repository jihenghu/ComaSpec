"""`SphericalLambdaSolver` — the Λ operator of a spherical coma by long characteristics.

This is a formal solution of the transfer equation, not an escape-probability
model: from every cell it integrates ``dI/ds = -α I + j`` along straight rays
through all spherical shells, at frequency nodes across the receiving line,
and averages over direction and profile. No Sobolev length, no local
homogeneity and no escape probability enter; the only errors are quadrature
errors. Because the result is linear in the source functions it is written as
the Λ operator,

    ``jBar_i = sum_j Λ_ij S_j + jBar^boundary_i``,

``Λ_ij`` being the fraction of cell ``i``'s profile-weighted, angle-averaged
mean intensity that originates in cell ``j`` and survives the gas in between.
In a homologous flow, where the Sobolev result is exact, it reproduces
`LocalEscapeProbabilitySolver` away from the edges; elsewhere it is the
reference that solver is checked against.

**Geometry** (`ShellRays.py`). From the center of receiving cell ``i`` (radius ``r_i``), follow
a ray backwards along ``d``, ``eta = d·r_hat`` its direction cosine. At path
length ``s`` it is at radius

    ``R(s) = sqrt(r_i^2 + 2 r_i eta s + s^2)``,

crossing each shell boundary ``R_k`` at ``s = -r_i eta ± sqrt(R_k^2 - b^2)`` with
impact parameter ``b = r_i sqrt(1 - eta^2)``. Rays with
``eta < -sqrt(1 - (R_N/r_i)^2)`` hit the nucleus, the rest leave through the
outer boundary; the two families are integrated separately so the nucleus
shadow edge is a quadrature boundary, not a discontinuity inside one. Each
chord between two crossings lies in one shell and is split into `n_sub` pieces.
The rays and the profiles along them do not depend on the populations, so a non-LTE
solve makes them once (`CellPaths.py`).

**Velocity.** The gas velocity projected on the photon's direction of
propagation (``-d``) is ``u(s) = -v(R) (r_i eta + s)/R``. Within a piece `u` is
taken linear in `s`, which makes the profile average along the piece exact:

    ``<phi_v>_piece Δs = Δs/(u_b - u_a) · [Φ((y-u_a)/sigma) - Φ((y-u_b)/sigma)]``

with `Φ` the normal CDF. This is the Sobolev-within-a-piece formula: it tends
to the static ``Δs phi_v(y - u)`` as the velocity change vanishes and to the
Sobolev resonance length as it grows, so the result does not depend on whether
the grid resolves the Sobolev length. In particular the receiving cell's own
half-chord — the self-coupling ``Λ_ii`` — is treated the same way.

**Transfer.** At velocity-space frequency `y` a piece has
``Δτ = K <phi_v> Δs`` and emits ``S (1 - e^-Δτ) = E <phi_v> Δs · beta(Δτ)``, and
the intensity reaching the receiving point is

    ``I(y) = sum_pieces e^-τ_before · S (1 - e^-Δτ) + I_bnd e^-τ_total``.

`I_bnd` is the background ``B_nu(T_bg)`` for rays leaving the coma. Rays that
end on the nucleus start from its surface intensity (see `Core/Nucleus.py`),

    ``I_N(y) = epsilon B_nu(T_B) + (1 - epsilon) F_in(y)/pi``,

when `coma.nucleus` has a brightness temperature; otherwise the nucleus only
blocks the coma behind it and those rays, too, carry the background. The
incident ``F_in/pi`` is computed once per solve by the same ray tracing from a
surface point over the outward hemisphere. The nucleus is convex, so nothing
it sends out falls back on it and no iteration is needed. The coma emission
it reflects is linear in the source functions and enters ``Λ`` as an indirect
path ``j -> surface -> i``; thermal emission and reflected background go into
the boundary term. The continuum is flat across the line and the nucleus is at
rest, so reflection keeps the frequency.

**Self-shielding.** The inner coma is close to static and, in a thick line,
opaque across the whole velocity range the outflow covers, so it absorbs the
nucleus continuum at every frequency the outer gas could use. The nucleus
matters within a few radii, in optically thin lines, and at low production
rates — and for the observed spectrum (the formal solver), where it is the
continuum a nadir line is seen against.

**Averaging.** ``jBar_i = (1/2)∫ d eta ∫ dy phi_v,i(y) I(y)``: Gauss–Legendre in
the polar angle ``theta = arccos(eta)`` on each ray family (see
`LocalEscapeProbabilitySolver` for why `theta` and not `eta`), and
probabilists' Gauss–Hermite in `y` about the receiving cell's own line center
``u_i = v_i mu``. Frequencies exist only as
quadrature nodes inside one receiving cell's computation and are never stored.

`jBar` is accumulated from `E` (no division by the opacity); ``Λ`` and the
boundary term are returned as diagnostics, with ``Λ S + boundary = jBar``
wherever `S` is defined. The shared `escape_probability` field holds the
profile- and angle-averaged *transmission* to the far end of the rays,
whatever arrives from there; without nucleus reflection
``sum_j Λ_ij + transmission_i = 1``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..Results.MeanRadiationField import MeanRadiationField
from ..Utils.LineTable import method_replaced
from .CellPaths import CellPaths
from .RTSolver import T_CMB, RTSolver, common_width
from .ShellRays import NucleusBoundary, ShellRayTracer, SortedGrid, library_tracer


class SphericalLambdaSolver(RTSolver):
    """``jBar_i = sum_j Λ_ij S_j + jBar^boundary_i`` from rays through the shells.

    Directions are Gauss–Legendre in the polar angle: `n_mu` nodes each for the
    outward rays and for the inward rays that miss the nucleus, `n_mu_nucleus`
    for those that end on it. `n_freq` Gauss–Hermite nodes sample the
    receiving profile, and each shell chord is split into `n_sub` pieces for
    the linear-velocity approximation. The defaults hold `jBar` to a few 0.1 %
    on the example comae.
    """

    #: Bytes that one non-LTE solve may use to keep the paths along the rays between iterations,
    #: about 120 MB for 200 cells and growing with the square. The cells that do not fit are made
    #: again every time, with the same result; 0 never keeps them.
    path_memory_limit = 2**30

    def __init__(self, *, n_mu=16, n_mu_nucleus=8, n_freq=12, n_sub=3,
                 background_temperature=T_CMB):
        super().__init__(background_temperature=background_temperature)
        self.tracer = ShellRayTracer(n_mu=n_mu, n_mu_nucleus=n_mu_nucleus,
                                     n_freq=n_freq, n_sub=n_sub)

    n_mu = property(lambda self: self.tracer.n_mu)
    n_mu_nucleus = property(lambda self: self.tracer.n_mu_nucleus)
    n_freq = property(lambda self: self.tracer.n_freq)
    n_sub = property(lambda self: self.tracer.n_sub)

    def workspace(self):
        """A `CellPaths` for the iterations of one solve (see `RTSolver.workspace`).

        `None` if a subclass or an assignment replaces `solve` or the ray tracing: those are
        called as they are, without the keyword.
        """

        if method_replaced(self, "solve", _LIBRARY) or not library_tracer(self.tracer):
            return None
        return CellPaths(self.path_memory_limit)

    def solve(self, coma, molecule, *, workspace=None):
        self.check_inputs(coma, molecule)
        order = coma.inner_to_outer_indices()           # sorted position -> storage index
        grid = SortedGrid(coma, order)
        states = self.line_states(coma, molecule)
        sigma = common_width(states, molecule.transitions, name=self.name)[order]
        nucleus = getattr(coma, "nucleus", None)
        if nucleus is not None and not nucleus.radiative:
            nucleus = None

        if library_tracer(self.tracer):
            paths = CellPaths(self.path_memory_limit) if workspace is None else workspace
            jBar, boundary, escape, lam = paths.field(self.tracer, grid, sigma, states, nucleus, molecule)
        else:
            jBar, boundary, escape, lam = self._field_by_tracer(coma, molecule, grid, sigma, states)

        return MeanRadiationField(
            jBar,
            jBar_external=np.broadcast_to(states.J_ext, jBar.shape),
            escape_probability=escape,
            lambda_star=np.einsum("iit->it", lam),
            lambda_operator=lam,
            inverted=states.inverted,
            metadata={"solver": self.name, "n_mu": self.n_mu,
                      "n_mu_nucleus": self.n_mu_nucleus, "n_freq": self.n_freq,
                      "n_sub": self.n_sub,
                      "nucleus": None if nucleus is None else repr(nucleus),
                      "background_temperature": self.background_temperature,
                      "boundary": boundary},
        )

    def _field_by_tracer(self, coma, molecule, grid, sigma, states):
        """As `CellPaths.field`, by calling the methods of a user's own ray tracing."""

        ncell, ntrans = coma.ncell, molecule.ntransition
        order, tracer, J_ext = grid.order, self.tracer, states.J_ext
        K, E = states.K[order], states.E[order]         # (ncell, ntrans)
        nucleus = NucleusBoundary.from_coma(coma, molecule, tracer, grid, sigma, K, E)

        jBar = np.zeros((ncell, ntrans))
        boundary = np.zeros((ncell, ntrans))
        escape = np.zeros((ncell, ntrans))
        lam = np.zeros((ncell, ncell, ntrans))
        hit = tracer.nucleus_rays

        for k in range(ncell):
            rays = tracer.rays(grid, k)
            y = tracer.receiving_nodes(grid, sigma, rays, k)          # (nray, nfreq)
            D, shell = tracer.profile_path(grid, sigma, rays, y)     # (nray, npiece, nfreq)
            wr = rays["weight"][:, None]
            for t in range(ntrans):
                dtau = K[shell, t][..., None] * D
                intensity, attenuation, transmitted = tracer.transfer(     # gas part (nray, nfreq)
                    dtau, E[shell, t][..., None] * D, 0.0)

                # Intensity entering each ray at its far end: the background, or
                # the nucleus surface. `external` is the part not made by the gas.
                I_end = np.full(transmitted.shape, J_ext[t])
                external = I_end.copy()
                if nucleus is not None:
                    external[hit], reflected, via = nucleus.intensity(y[hit], t, J_ext[t])
                    I_end[hit] = external[hit] + reflected
                    if via is not None:
                        # Gas radiation reflected off the nucleus: an indirect Λ path.
                        reach = (wr[hit] * transmitted[hit]) * tracer.w_freq
                        lam[k, :, t] += np.einsum("jrf,rf->j", via, reach)

                jBar[k, t] = np.sum(wr * (intensity + I_end * transmitted) @ tracer.w_freq)
                boundary[k, t] = np.sum(wr * (external * transmitted) @ tracer.w_freq)
                escape[k, t] = np.sum(wr * transmitted @ tracer.w_freq)
                coupling = (attenuation * -np.expm1(-dtau)) @ tracer.w_freq       # (nray, npiece)
                lam[k, :, t] += np.bincount(shell.ravel(), weights=(wr * coupling).ravel(),
                                            minlength=ncell)

        # Back to storage order on both cell axes of Λ.
        inverse = np.empty_like(order)
        inverse[order] = np.arange(ncell)
        return jBar[inverse], boundary[inverse], escape[inverse], lam[inverse][:, inverse]

    def __repr__(self) -> str:
        return (f"{self.name}(n_mu={self.n_mu}, n_mu_nucleus={self.n_mu_nucleus}, "
                f"n_freq={self.n_freq}, n_sub={self.n_sub}, "
                f"background_temperature={self.background_temperature})")


#: The methods above, to recognize a replaced one, also if it was replaced on the class.
_LIBRARY = SimpleNamespace(solve=SphericalLambdaSolver.solve)

__all__ = ["SphericalLambdaSolver"]
