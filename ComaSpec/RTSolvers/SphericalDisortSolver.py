"""`SphericalDisortSolver` — DISORT as an independent integrator, for cross-validation only.

**Non-scattering only. Not a production solver, and not a scattering solver.**

This solver computes exactly the quantity `SphericalLambdaSolver` computes, on
exactly the same rays, directions and frequency nodes (`ShellRays.py`), but
hands the integration along each ray to DISORT instead of doing it
analytically. Agreement between the two cross-validates the analytic
integrator against an independent, widely used code.

**How a ray becomes a DISORT column.** For receiving cell ``i``, each ray at
each Gauss–Hermite frequency node is one column. Its layers are the ray's
chords through the shells, ordered from the cell (top) to the far end of the
ray (bottom); each chord's optical depth is the exact path-averaged profile
integral used by `SphericalLambdaSolver`, summed over the chord's pieces.
Every layer has single-scattering albedo **zero**, so DISORT reduces to the
one-dimensional formal solution, and the upward radiance at ``mu = 1`` at the
top is the intensity arriving at the cell along that ray. The line source
function is given to DISORT through its Planck source, as the Planck-equivalent
temperature of ``S = E/K`` in each shell. DISORT varies the Planck function
linearly in optical depth between level temperatures, so each chord carries its
own temperature at both of its levels and consecutive chords are joined by a
layer of zero optical depth: the source is then exactly piecewise constant, as
in `SphericalLambdaSolver`. The bottom boundary is a black surface at the
Planck-equivalent temperature of whatever enters the ray there — the background
field, or the nucleus surface intensity (`Core/Nucleus.py`).

**Why no scattering.** A DISORT column is an infinite plane-parallel slab: a
photon scattered in it would stay among that column's layers, whereas in a
sphere it leaves the ray for another chord through other shells, and one point
in space would receive a different scattered field in every column. Setting
the albedo to zero is therefore not a simplification but the condition under
which this construction is correct. Line "scattering" (absorption followed by
re-emission) is non-coherent and enters through the populations; dust or ice
scattering in a coma needs source-function iteration or Monte Carlo on the
spherical geometry.

**Other restrictions.** A DISORT layer cannot emit without opacity, so cells
with inverted populations — which the other solvers treat as emitting but not
absorbing — are refused. No `lambda_star` is returned, so the non-LTE controller
runs this solver under plain Λ-iteration. DISORT evaluates the Planck function
with its own constants, which differ from CODATA by a few 1e-5; that sets the
agreement with `SphericalLambdaSolver`.

`pydisort` and `torch` are optional (``pip install comaspec[disort]``); they are
imported when the solver is constructed.
"""

from __future__ import annotations

import numpy as np

from ..Results.MeanRadiationField import MeanRadiationField
from ..Utils.Constants import c
from ..Utils.Validation import ValidationError
from .RTSolver import T_CMB, RTSolver, radiation_temperature
from .ShellRays import NucleusBoundary, ShellRayTracer, SortedGrid

#: Speed of light in cm/s: DISORT radiances are per wavenumber (cm^-1).
_C_CM = c * 100.0
#: Lowest temperature handed to DISORT [K]; B_nu is negligible there at any line frequency.
_T_FLOOR = 1.0e-2


class SphericalDisortSolver(RTSolver):
    """Cross-validation of `SphericalLambdaSolver` with DISORT as the ray integrator.

    Non-scattering only: every DISORT layer has single-scattering albedo zero.
    `n_mu`, `n_mu_nucleus`, `n_freq` and `n_sub` have the meaning they have in
    `SphericalLambdaSolver` and should be set equal to its values when the two
    are compared; `n_streams` is DISORT's stream count, which does not affect
    a non-scattering result.
    """

    #: DISORT columns return no `lambda_star`: plain Λ-iteration only.
    provides_lambda_star = False

    #: This solver never scatters; see the module documentation.
    scattering = False

    def __init__(self, *, n_mu=16, n_mu_nucleus=8, n_freq=12, n_sub=3, n_streams=4,
                 background_temperature=T_CMB):
        super().__init__(background_temperature=background_temperature)
        try:
            import pydisort
            import torch
        except ImportError as exc:
            raise ImportError(
                "SphericalDisortSolver needs the optional packages 'pydisort' and 'torch' "
                "(pip install comaspec[disort])"
            ) from exc
        self._pydisort, self._torch = pydisort, torch
        n_streams = int(n_streams)
        if n_streams < 2 or n_streams % 2:
            raise ValidationError("n_streams must be an even number of at least 2")
        self.n_streams = n_streams
        self.tracer = ShellRayTracer(n_mu=n_mu, n_mu_nucleus=n_mu_nucleus,
                                     n_freq=n_freq, n_sub=n_sub)

    n_mu = property(lambda self: self.tracer.n_mu)
    n_mu_nucleus = property(lambda self: self.tracer.n_mu_nucleus)
    n_freq = property(lambda self: self.tracer.n_freq)
    n_sub = property(lambda self: self.tracer.n_sub)

    def solve(self, coma, molecule):
        self.check_inputs(coma, molecule)
        ncell, ntrans = coma.ncell, molecule.ntransition
        order = coma.inner_to_outer_indices()
        grid = SortedGrid(coma, order)
        tracer = self.tracer

        states = [self.line_state(coma, molecule, line) for line in molecule.transitions]
        inverted = np.stack([s.inverted for s in states], axis=-1)
        if np.any(inverted):
            cells = np.flatnonzero(np.any(inverted, axis=1))
            raise ValidationError(
                f"{self.name}: populations are inverted in cells {cells[:8].tolist()}"
                f"{' ...' if cells.size > 8 else ''}; a DISORT layer cannot emit without "
                "opacity, so this cross-check does not support inversions"
            )
        sigma = states[0].sigma_v[order]
        K = np.stack([s.K[order] for s in states], axis=-1)
        E = np.stack([s.E[order] for s in states], axis=-1)
        J_ext = np.array([s.J_ext for s in states])
        nu = np.array([line.nu_ul for line in molecule.transitions])
        # Planck-equivalent temperature of the line source function in every shell.
        with np.errstate(divide="ignore", invalid="ignore"):
            S = np.where(K > 0.0, E / np.where(K > 0.0, K, 1.0), 0.0)
        T_source = np.maximum(radiation_temperature(nu[None, :], S), _T_FLOOR)
        nucleus = NucleusBoundary.from_coma(coma, molecule, tracer, grid, sigma, K, E)

        jBar = np.zeros((ncell, ntrans))
        transmission = np.zeros((ncell, ntrans))
        hit = tracer.nucleus_rays
        for k in range(ncell):
            rays = tracer.rays(grid, k)
            y = tracer.receiving_nodes(grid, sigma, rays, k)              # (nray, nfreq)
            D, shell = tracer.profile_path(grid, sigma, rays, y)         # (nray, npiece, nfreq)
            nray, npiece, nfreq = D.shape
            nchord = npiece // tracer.n_sub
            D_chord = D.reshape(nray, nchord, tracer.n_sub, nfreq).sum(axis=2)
            shell_chord = shell[:, ::tracer.n_sub]
            weight = rays["weight"][:, None] * tracer.w_freq[None, :]    # (nray, nfreq)
            for t in range(ntrans):
                tau = K[shell_chord, t][..., None] * D_chord              # (nray, nchord, nfreq)
                T_chord = np.broadcast_to(T_source[shell_chord, t][..., None], tau.shape)
                I_end = np.full((nray, nfreq), J_ext[t])
                if nucleus is not None:
                    external, reflected, _ = nucleus.intensity(y[hit], t, J_ext[t])
                    I_end[hit] = external + reflected
                T_end = np.maximum(radiation_temperature(nu[t], I_end), _T_FLOOR)
                I = self._columns(tau, T_chord, T_end, nu[t])             # (nray, nfreq)
                jBar[k, t] = np.sum(weight * I)
                transmission[k, t] = np.sum(weight * np.exp(-tau.sum(axis=1)))

        inverse = np.empty_like(order)
        inverse[order] = np.arange(ncell)
        jBar, transmission = jBar[inverse], transmission[inverse]
        return MeanRadiationField(
            jBar,
            jBar_external=np.broadcast_to(J_ext, (ncell, ntrans)),
            escape_probability=transmission,
            inverted=inverted[inverse],
            metadata={"solver": self.name, "scattering": False, "n_mu": self.n_mu,
                      "n_mu_nucleus": self.n_mu_nucleus, "n_freq": self.n_freq,
                      "n_sub": self.n_sub, "n_streams": self.n_streams,
                      "background_temperature": self.background_temperature},
        )

    def _columns(self, tau, T_chord, T_end, nu):
        """Upward radiance at the top of every (ray, frequency) column [W m^-2 sr^-1 Hz^-1].

        `tau`, `T_chord` are `(nray, nchord, nfreq)`; `T_end` is `(nray, nfreq)`.
        Chords become layers top-down, separated by zero-thickness layers so the
        Planck source is constant within each chord.
        """

        torch, pydisort = self._torch, self._pydisort
        nray, nchord, nfreq = tau.shape
        ncol, nlyr = nray * nfreq, 2 * nchord - 1
        # columns ordered (ray, frequency); layers alternate chord, joint, chord, ...
        tau_cols = np.moveaxis(tau, 2, 1).reshape(ncol, nchord)
        T_cols = np.moveaxis(T_chord, 2, 1).reshape(ncol, nchord)
        layer_tau = np.zeros((ncol, nlyr))
        layer_tau[:, 0::2] = tau_cols
        level_T = np.repeat(T_cols, 2, axis=1)                              # (ncol, nlyr + 1)

        wavenumber = nu / _C_CM
        options = (pydisort.DisortOptions().flags("lamber,planck,usrang,quiet")
                   .nwave(1).ncol(ncol))
        options.wave_lower(np.array([wavenumber]))
        options.wave_upper(np.array([wavenumber]))
        options.user_mu(np.array([1.0]))
        options.user_phi(np.array([0.0]))
        options.accur(0.0)
        options.ds().nlyr = nlyr
        options.ds().nstr = self.n_streams
        options.ds().nmom = self.n_streams
        options.ds().nphase = 1
        disort = pydisort.Disort(options)

        properties = torch.zeros((1, ncol, nlyr, 2 + self.n_streams), dtype=torch.float64)
        properties[0, :, :, 0] = torch.from_numpy(layer_tau)
        properties[0, :, :, 1] = 0.0                     # single-scattering albedo: always zero
        properties[0, :, :, 2:] = pydisort.scattering_moments(self.n_streams, "isotropic")
        zeros = torch.zeros(ncol, dtype=torch.float64)
        zeros_wave = torch.zeros((1, ncol), dtype=torch.float64)
        disort.forward(
            properties,
            temf=torch.from_numpy(np.ascontiguousarray(level_T)),
            umu0=torch.ones(ncol, dtype=torch.float64), phi0=zeros,
            fbeam=zeros_wave, albedo=zeros_wave, fluor=zeros_wave, fisot=zeros_wave,
            temis=zeros_wave, ttemp=zeros,
            btemp=torch.from_numpy(np.ascontiguousarray(T_end.reshape(ncol))),
        )
        radiance = disort.gather_rad().detach().cpu().numpy()[0, :, 0, 0, 0] / _C_CM
        return radiance.reshape(nray, nfreq)

    def __repr__(self) -> str:
        return (f"{self.name}(n_mu={self.n_mu}, n_mu_nucleus={self.n_mu_nucleus}, "
                f"n_freq={self.n_freq}, n_sub={self.n_sub}, n_streams={self.n_streams}, "
                f"background_temperature={self.background_temperature})")


__all__ = ["SphericalDisortSolver"]
