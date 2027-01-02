"""The Λ operator of `SphericalLambdaSolver`, cell by cell (kernels in `Kernels/ShellRays.py`).

The rays that arrive at a cell and the line profile along them depend on the grid, the velocity
and the Doppler widths, not on the level populations. A `CellPaths` keeps them while the
populations iterate, and makes them again if one of their inputs changed, as `NucleusPaths` does
for the nucleus term of Local EP.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import ShellRays as kernels
from ..Utils.Backend import NUMPY
from .NucleusPaths import NucleusPaths, _slices
from .ShellRays import crossed_shells

#: Array elements handled at once: lines are taken together up to this number, 2 MB per array.
LINE_ELEMENTS = 2**18


class CellPaths(NucleusPaths):
    """Profile paths along the rays to every cell, kept up to `memory_limit` bytes.

    The cells that do not fit are made again at every call, by the same functions.
    """

    def field(self, tracer, grid, sigma, states, nucleus, molecule):
        """`(jBar, boundary, escape, Λ)` of `SphericalLambdaSolver`, in the coma's storage order.

        `nucleus` is the radiative nucleus or `None`; `grid` and `sigma` are inside out.
        """

        albedo = 0.0 if nucleus is None else nucleus.reflectance
        self._update(tracer, grid, sigma, albedo > 0.0)
        order = grid.order
        K, E, J_ext = states.K[order], states.E[order], states.J_ext
        ncell, nline = K.shape
        jBar, boundary, escape = (np.empty((ncell, nline)) for _ in range(3))
        lam = np.empty((ncell, ncell, nline))

        thermal = surface = None
        if nucleus is not None:
            thermal = np.array([nucleus.thermal_intensity(line.nu_ul) for line in molecule.transitions])
        if albedo > 0.0:
            surface = (*self._surface_field(K, E), self._surface_coupling(K))

        for k in range(ncell):
            paths = self._kept(self._cells, slice(k, k + 1),
                               lambda _: self._make_cell(tracer, grid, sigma, k))
            i = order[k]                                            # where the cell is stored
            for lines in _line_slices(nline, paths[0].size):
                part = None if surface is None else [table[..., lines] for table in surface]
                jBar[i, lines], boundary[i, lines], escape[i, lines], row = self._cell_field(
                    paths, K[:, lines], E[:, lines], J_ext[lines],
                    None if thermal is None else thermal[lines], part, albedo)
                lam[i, order, lines] = row
        return jBar, boundary, escape, lam

    def _cell_field(self, paths, K, E, J_ext, thermal, surface, albedo):
        D, shell, weight, table, slot, ray_weight, index, fraction = paths
        w_freq = self._inputs["w_freq"]
        hit = slice(0, self._inputs["nodes"].size)                  # the nucleus-bound rays come first
        from_gas, row, transmitted = kernels.lambda_row(
            D, K[shell], E[shell], weight, shell, table, slot, w_freq, K.shape[0], NUMPY)

        # The intensity that enters each ray at its far end: the background, or the nucleus
        # surface. `external` is the part not made by the gas.
        external = np.empty(transmitted.shape)
        external[:] = J_ext[:, None]
        if thermal is not None:
            external[hit] = thermal[:, None]
        reflected = 0.0
        if surface is not None:
            gas, background, coupling = surface
            read = lambda values: kernels.interpolate(values, index, fraction, NUMPY).swapaxes(1, 2)
            external[hit] += albedo * read(background) * J_ext[:, None]
            reflected = kernels.ray_average(albedo * read(gas) * transmitted[hit],
                                            ray_weight[hit], w_freq, NUMPY)
            # Gas radiation reflected off the nucleus: an indirect Λ path.
            reach = ray_weight[hit][:, None, None] * transmitted[hit] * w_freq
            row = row + albedo * kernels.reflected_coupling(reach, index, fraction, coupling, NUMPY)
        boundary = kernels.ray_average(external * transmitted, ray_weight, w_freq, NUMPY)
        return (from_gas + reflected + boundary, boundary,
                kernels.ray_average(transmitted, ray_weight, w_freq, NUMPY), row)

    # --- making and keeping the paths ------------------------------------------------

    def _gather(self, tracer, grid, sigma, reflecting):
        inputs = super()._gather(tracer, grid, sigma, reflecting)
        inputs["mu_nodes"], inputs["mu_weights"] = tracer._legendre
        return inputs

    def _update(self, tracer, grid, sigma, reflecting):
        builds = self.builds
        super()._update(tracer, grid, sigma, reflecting)
        if self.builds != builds:
            self._held = 0

    def _kept(self, store, blocks, make):
        """`make(blocks)`, from `store` if it is there; stored if it still fits the limit."""

        key = (blocks.start, blocks.stop)
        if key in store:
            return store[key]
        made = make(blocks)
        size = sum(array.nbytes for array in made if array is not None)
        if self._held + size <= self.memory_limit:
            store[key] = made
            self._held += size
        return made

    def _make_cell(self, tracer, grid, sigma, k):
        """What `lambda_row` needs of the rays to cell `k`, and where they meet the surface table."""

        rays = tracer.rays(grid, k)
        ray, shell, s_a, s_b, table = crossed_shells(grid.rb, rays)
        y = -grid.v[k] * rays["eta"][:, None] + sigma[k] * self._inputs["x_freq"]      # (nray, ny)
        n_sub = int(self._inputs["n_sub"])
        s = s_a[:, None] + (s_b - s_a)[:, None] * (np.arange(n_sub + 1) / n_sub)
        u = kernels.projected_velocity(s - rays["s_c"][ray, None], rays["b2"][ray, None],
                                       grid.r, grid.v, NUMPY)
        D = kernels.piece_profile(u, np.diff(s, axis=1), y[ray][:, None], sigma[shell], NUMPY).sum(axis=1)
        slot = np.flatnonzero(table.ravel() < ray.size)
        index = fraction = None
        if "surface_nodes" in self._inputs:
            index, fraction = self._surface_position(y[rays["hits"]])
        return D, shell, rays["weight"][ray], table, slot, rays["weight"], index, fraction

    def _surface_coupling(self, K):
        """Share of each shell in what reaches the nucleus surface, `(npoint, ncell, nline)`."""

        given = self._inputs
        ncell, nline = K.shape
        out = np.empty((self._y.size, ncell, nline))
        for points in _slices(self._y.size, given["surface_nodes"].size * ncell * int(given["n_sub"])):
            weight, D = self._kept(self._surface, points, self._make_surface)
            for lines in _slices(nline, D.size):
                out[points, :, lines] = kernels.surface_coupling(D, K[:, lines], weight, NUMPY)
        return out


def _line_slices(nline, elements_each):
    step = max(1, LINE_ELEMENTS // max(1, elements_each))
    return [slice(start, min(start + step, nline)) for start in range(0, nline, step)]


__all__ = ["CellPaths", "LINE_ELEMENTS"]
