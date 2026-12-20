"""`LocalEscapeProbabilitySolver` — Sobolev escape probability in a spherical outflow.

In a flow whose velocity changes by many thermal widths over the size of the
coma, a photon emitted in the line leaves resonance with the gas after a short
distance — the Sobolev length ``L = sigma_v / |dv_los/ds|``. The radiation a
cell absorbs then comes from its own neighbourhood, and the transfer problem
becomes local: each cell sees its own source function `S`, trapped with
probability ``1 - beta``, and the incident field, reaching it with probability
``beta``:

    ``jBar_ul = (1 - <beta>) S_ul + <beta> jBar^ext_ul``.

The geometry enters through the velocity gradient along the photon's
direction. For a radial outflow ``v(r)`` and ``mu`` the cosine between the
photon and the radius vector,

    ``dv_los/ds = mu^2 dv/dr + (1 - mu^2) v/r``,

where ``v/r`` is the spherical divergence of the flow — the gradient seen by a
photon travelling sideways. The Sobolev optical depth and the escape
probability in that direction are

    ``tau_S(mu) = K / |dv_los/ds|``,     ``beta(tau) = (1 - e^-tau)/tau``,

with ``K = (h c/4pi)(n_lower B_lu - n_upper B_ul)`` (see `RTSolver`), and the
angular average is ``<beta> = (1/2) ∫_{-1}^{1} beta(tau_S(mu)) dmu``.

The integrand is even in `mu`, so the average is taken over ``mu = cos(theta)``,
``theta in [0, pi/2]``, by Gauss–Legendre quadrature **in theta**. Where the
flow coasts (``dv/dr -> 0``) ``tau_S`` grows as ``1/sin^2(theta)`` toward the
radial direction, and in the optically thin outer coma the trapped term is a
peak only ``~tau_S(mu=0)`` wide in `mu` against ``mu = 1`` — a rule uniform in
`mu` misses it (10 % error with 24 nodes), one uniform in `theta` resolves it.

The trapped term is formed as ``(1 - beta)/tau · (tau S)`` with
``tau S = E/|dv_los/ds|``, so it never divides by the opacity and stays finite
where `S` does not.

What the model leaves out, by construction: coupling between cells (a cell
never sees its neighbours' `S`), the outer boundary cutting a resonance zone
short, and the static inner coma where ``v < sigma_v`` and the Sobolev length
exceeds `r`. `SphericalLambdaSolver` includes all three. The
nucleus is handled exactly, below.

**The nucleus** (`coma.nucleus` with a brightness temperature) is added as an
exact boundary correction. For fixed populations the transfer equation is
linear in the intensity entering a ray at its far end, so replacing the
background by the nucleus surface intensity on the rays that end on the
nucleus changes the mean intensity by exactly

    ``ΔjBar = (1/2)∫_cone d eta ∫ dy phi_v(y) e^{-τ(y, eta)} [I_N(y) - jBar^ext]``,

``τ`` being the full optical depth from the cell to the nucleus surface. It is
computed by the same ray tracing as the spherical Λ solver (`ShellRays.py`) over the
nucleus cone only, so it contains the screening by the inner coma, which a
Sobolev estimate ``W <beta> B_nu(T_B)`` does not. In a thick line the static
inner coma absorbs the nucleus continuum across the whole velocity range of
the outflow (by 17 orders of magnitude at 100 km for Q = 3.7e26 s^-1) and the
correction vanishes; at low production rates the coma is transparent and it
tends to the solid-angle term ``W [I_N - jBar^ext]``. Everything else stays
Sobolev, so the correction equals the nucleus's effect in the spherical Λ solver
to rounding. It costs one ray family per cell (about a tenth of a spherical Λ
solve) and is skipped when there is no radiative nucleus.

``dv/dr`` is taken from the stored cell-center velocities by second-order
finite differences in the radial direction, so the solver works on any
`Coma` — including a reversed grid — without access to the profile object.
"""

from __future__ import annotations

import numpy as np

from ..Results.MeanRadiationField import MeanRadiationField
from ..Utils.Validation import ValidationError
from .RTSolver import T_CMB, RTSolver, escape_beta, trapped_per_tau
from .ShellRays import NucleusBoundary, ShellRayTracer, SortedGrid

#: Absolute floor on ``|dv_los/ds|`` [s^-1]: a direction with no velocity
#: gradient has an enormous, but finite, Sobolev optical depth.
GRADIENT_FLOOR = 1.0e-30


class LocalEscapeProbabilitySolver(RTSolver):
    """``jBar = (1 - <beta>) S + <beta> jBar^ext`` from the local Sobolev optical depth."""

    def __init__(self, *, n_mu=48, n_mu_nucleus=8, n_freq=12, n_sub=3,
                 background_temperature=T_CMB):
        super().__init__(background_temperature=background_temperature)
        # Ray tracing for the nucleus cone only (and, for a reflecting nucleus,
        # the surface's incident field); the Sobolev part does not use it.
        self.tracer = ShellRayTracer(n_mu_nucleus=n_mu_nucleus, n_freq=n_freq, n_sub=n_sub)
        n_mu = int(n_mu)
        if n_mu < 1:
            raise ValidationError("n_mu must be at least 1")
        self.n_mu = n_mu
        # (1/2)∫_{-1}^{1} f(mu^2) dmu = ∫_0^{pi/2} f(cos^2 theta) sin(theta) dtheta.
        nodes, weights = np.polynomial.legendre.leggauss(n_mu)
        theta = 0.25 * np.pi * (nodes + 1.0)
        self.mu = np.cos(theta)
        self.mu_weights = 0.25 * np.pi * weights * np.sin(theta)

    def velocity_gradient(self, coma):
        """Return ``(v/r, dv/dr)`` per cell [s^-1], in the coma's storage order."""

        r = coma.xcell
        v = coma.radial_velocity
        order = coma.inner_to_outer_indices()
        dvdr = np.zeros(coma.ncell, dtype=np.float64)
        if coma.ncell >= 3:
            dvdr[order] = np.gradient(v[order], r[order], edge_order=2)
        elif coma.ncell == 2:
            dvdr[:] = (v[order[1]] - v[order[0]]) / (r[order[1]] - r[order[0]])
        return v / r, dvdr

    def los_gradient(self, coma):
        """``|dv_los/ds|`` for every cell and quadrature direction, `(ncell, n_mu)`."""

        divergence, dvdr = self.velocity_gradient(coma)
        mu2 = self.mu**2
        gradient = mu2[None, :] * dvdr[:, None] + (1.0 - mu2[None, :]) * divergence[:, None]
        return np.maximum(np.abs(gradient), GRADIENT_FLOOR)

    def solve(self, coma, molecule):
        self.check_inputs(coma, molecule)
        gradient = self.los_gradient(coma)                      # (ncell, n_mu)
        shape = (coma.ncell, molecule.ntransition)
        jBar = np.empty(shape)
        escape = np.empty(shape)
        lambda_star = np.empty(shape)
        J_ext = np.empty(shape)
        inverted = np.zeros(shape, dtype=bool)

        for t, line in enumerate(molecule.transitions):
            state = self.line_state(coma, molecule, line)
            tau = state.K[:, None] / gradient                   # tau_S(mu)
            emission_measure = state.E[:, None] / gradient      # tau_S(mu) S
            beta = escape_beta(tau)
            escape[:, t] = beta @ self.mu_weights
            # Λ* = <1 - beta>, formed as <(1 - beta)/tau · tau> like the trapped
            # term rather than as 1 - <beta>: in a thin direction 1 - beta ≈ tau/2
            # would lose ~eps/tau to cancellation, and Λ*·S would then differ from
            # the trapped part of jBar by more than round-off.
            lambda_star[:, t] = (trapped_per_tau(tau) * tau) @ self.mu_weights
            trapped = (trapped_per_tau(tau) * emission_measure) @ self.mu_weights
            jBar[:, t] = trapped + escape[:, t] * state.J_ext
            J_ext[:, t] = state.J_ext
            inverted[:, t] = state.inverted

        nucleus_term = self.nucleus_correction(coma, molecule)
        if nucleus_term is not None:
            # Only a nucleus colder than the background could push this below zero.
            jBar = np.maximum(jBar + nucleus_term, 0.0)

        return MeanRadiationField(
            jBar,
            jBar_external=J_ext,
            escape_probability=escape,
            lambda_star=lambda_star,
            inverted=inverted,
            metadata={"solver": self.name, "n_mu": self.n_mu,
                      "nucleus_term": nucleus_term,
                      "background_temperature": self.background_temperature},
        )

    def nucleus_correction(self, coma, molecule):
        """``ΔjBar (ncell, ntransition)`` from a radiative nucleus, or `None`."""

        if getattr(coma, "nucleus", None) is None or not coma.nucleus.radiative:
            return None
        order = coma.inner_to_outer_indices()
        grid = SortedGrid(coma, order)
        states = [self.line_state(coma, molecule, line) for line in molecule.transitions]
        sigma = states[0].sigma_v[order]
        K = np.stack([s.K[order] for s in states], axis=-1)
        E = np.stack([s.E[order] for s in states], axis=-1)
        nucleus = NucleusBoundary.from_coma(coma, molecule, self.tracer, grid, sigma, K, E)

        correction = np.zeros((coma.ncell, molecule.ntransition))
        for k in range(coma.ncell):
            rays = self.tracer.rays(grid, k, nucleus_only=True)
            y = self.tracer.receiving_nodes(grid, sigma, rays, k)
            D, shell = self.tracer.profile_path(grid, sigma, rays, y)
            for t, state in enumerate(states):
                transmitted = np.exp(-np.sum(K[shell, t][..., None] * D, axis=1))
                external, reflected, _ = nucleus.intensity(y, t, state.J_ext)
                excess = external + reflected - state.J_ext
                correction[k, t] = np.sum(rays["weight"][:, None] * transmitted * excess
                                          @ self.tracer.w_freq)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(coma.ncell)
        return correction[inverse]

    def __repr__(self) -> str:
        return (f"{self.name}(n_mu={self.n_mu}, "
                f"background_temperature={self.background_temperature})")


__all__ = ["LocalEscapeProbabilitySolver"]
