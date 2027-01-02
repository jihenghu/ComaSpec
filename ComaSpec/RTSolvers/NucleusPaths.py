"""The nucleus term of `LocalEscapeProbabilitySolver`, for all cells at once (kernels in
`Kernels/ShellRays.py`).

The rays from the cells to the nucleus and the line profile along them depend on the grid, the
velocity and the Doppler widths, not on the level populations. They are the expensive part, so
a `NucleusPaths` keeps them while the populations iterate. It compares the *values* of
everything they were made from at every call and makes them again if something changed, so a
coma that is edited between two calls never meets old paths.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import ShellRays as kernels
from ..Utils.Backend import NUMPY

#: Array elements handled at once: 2^20 numbers are 8 MB, and a step needs about ten such arrays.
BLOCK_ELEMENTS = 2**20


def _slices(size, elements_each):
    """Consecutive slices of `range(size)` with at most `BLOCK_ELEMENTS` elements, at least one item."""

    step = max(1, BLOCK_ELEMENTS // max(1, elements_each))
    return [slice(start, min(start + step, size)) for start in range(0, size, step)]


class NucleusPaths:
    """Profile paths between the nucleus and the cells, kept up to `memory_limit` bytes.

    Above the limit they are made again at every call, by the same functions, block by block.
    """

    def __init__(self, memory_limit):
        self.memory_limit = memory_limit
        self._inputs = None
        self._cells = self._surface = None
        self.builds = 0     #: how often the paths were made, for tests and timing

    def correction(self, tracer, grid, sigma, states, nucleus, molecule):
        """``ΔjBar (ncell, ntransition)``; `grid`, `sigma` and the rows of `states` inside out."""

        self._update(tracer, grid, sigma, nucleus.reflectance > 0.0)
        thermal = np.array([nucleus.thermal_intensity(line.nu_ul) for line in molecule.transitions])
        excess = thermal - states.J_ext
        K, E = states.K[grid.order], states.E[grid.order]
        albedo = nucleus.reflectance
        reflected = None
        if albedo > 0.0:
            from_gas, from_background = self._surface_field(K, E)
            reflected = albedo * (from_gas + from_background * states.J_ext)

        out = np.empty(K.shape)
        for cells in _slices(grid.ncell, self._elements_per_cell(grid.ncell, K.shape[1])):
            D, weight, index, fraction = self._cell_block(cells)
            total = excess
            if reflected is not None:
                total = excess + kernels.interpolate(reflected, index, fraction, NUMPY)
            out[cells] = kernels.nucleus_correction(
                D, K[: cells.stop], total, weight, self._inputs["w_freq"], NUMPY)
        result = np.empty_like(out)
        result[grid.order] = out
        return result

    # --- making and keeping the paths ------------------------------------------------

    def _gather(self, tracer, grid, sigma, reflecting):
        """Everything the paths are made from, by name."""

        nodes, weights = tracer._legendre_nucleus
        inputs = {"r": grid.r, "v": grid.v, "rb": grid.rb, "sigma": sigma, "nodes": nodes,
                  "weights": weights, "x_freq": tracer.x_freq, "w_freq": tracer.w_freq,
                  "n_sub": tracer.n_sub}
        if reflecting:
            inputs["surface_nodes"], inputs["surface_weights"] = tracer._legendre
        return inputs

    def _update(self, tracer, grid, sigma, reflecting):
        inputs = self._gather(tracer, grid, sigma, reflecting)
        old = self._inputs
        if old is not None and old.keys() == inputs.keys() and all(
                np.array_equal(old[name], inputs[name]) for name in inputs):
            return
        self._inputs = {name: np.array(value) for name, value in inputs.items()}
        self._cells, self._surface = {}, {}
        self._set_surface_grid()
        self.builds += 1

    def _kept(self, store, blocks, make):
        """`make(blocks)`, from `store` if it was made before and everything fits the limit."""

        key = (blocks.start, blocks.stop)
        if key in store:
            return store[key]
        made = make(blocks)
        if self._nbytes() <= self.memory_limit:
            store[key] = made
        return made

    def _nbytes(self):
        """Estimate of the memory of all paths together, from the full size of the profile paths.

        About twice what is kept for many cells, where the shells outside each block are not
        stored. Slightly too low for few cells, a few percent with a reflecting nucleus, because
        the ray weights and the positions in the surface table are not counted.
        """

        given = self._inputs
        ncell = given["r"].size
        size = ncell**2 * given["nodes"].size * given["x_freq"].size
        if "surface_nodes" in given:
            size += given["surface_nodes"].size * self._y.size * ncell
        return 8 * size

    def _elements_per_cell(self, ncell, nline):
        given = self._inputs
        return given["nodes"].size * given["x_freq"].size * max(ncell * int(given["n_sub"]), nline)

    def _fractions(self):
        n_sub = int(self._inputs["n_sub"])
        return np.arange(n_sub) / n_sub

    def _cell_block(self, cells):
        return self._kept(self._cells, cells, self._make_cells)

    def _make_cells(self, cells):
        given = self._inputs
        # no ray from these cells goes beyond their outermost shell
        shells = slice(0, cells.stop)
        r, rb = given["r"][cells], given["rb"][: cells.stop + 1]
        eta, weight = kernels.nucleus_directions(r, rb[0], given["nodes"], given["weights"], NUMPY)
        y = (-given["v"][cells, None] * eta)[..., None] + given["sigma"][cells, None, None] * given["x_freq"]
        s_a, s_b = kernels.inward_pieces(r, eta, rb, self._fractions(), NUMPY)
        D = kernels.shell_profile(s_a, s_b, np.broadcast_to(r[:, None], eta.shape), eta, y,
                                  given["r"], given["v"], given["sigma"][shells], NUMPY)
        index = fraction = None
        if "surface_nodes" in given:
            index, fraction = self._surface_position(y)
        return D, weight, index, fraction

    # --- a reflecting nucleus: what reaches its surface ---------------------------------

    def _set_surface_grid(self):
        """Velocities of the surface table. The number of points is part of the numerical result:
        it is the rule of `ShellRayTracer.surface_incidence`, which must not differ."""

        given = self._inputs
        if "surface_nodes" in given:
            span = np.max(np.abs(given["v"])) + 6.0 * np.max(given["sigma"])
            step = 0.25 * np.min(given["sigma"])
            self._y = np.linspace(-span, span, int(np.ceil(2.0 * span / step)) + 1)

    def _surface_position(self, y):
        """Index and fraction of the velocities `y` in the surface table, for `interpolate`."""

        position = (y - self._y[0]) / (self._y[1] - self._y[0])
        index = np.clip(np.floor(position).astype(int), 0, self._y.size - 2)
        return index, np.clip(position - index, 0.0, 1.0)

    def _make_surface(self, points):
        given = self._inputs
        theta = 0.25 * np.pi * (given["surface_nodes"] + 1.0)
        eta = np.cos(theta)
        weight = 2.0 * eta * np.sin(theta) * 0.25 * np.pi * given["surface_weights"]   # 2 eta d eta
        R_N = given["rb"][0]
        s_a, s_b = kernels.outward_pieces(R_N, eta, given["rb"], self._fractions(), NUMPY)
        y = np.broadcast_to(self._y[points], (eta.size, self._y[points].size))
        return weight, kernels.shell_profile(s_a, s_b, np.full(eta.shape, R_N), eta, y, given["r"],
                                             given["v"], given["sigma"], NUMPY)

    def _surface_field(self, K, E):
        given = self._inputs
        nray, ncell = given["surface_nodes"].size, given["r"].size
        from_gas = np.empty((self._y.size, K.shape[1]))
        from_background = np.empty_like(from_gas)
        for points in _slices(self._y.size, nray * ncell * int(given["n_sub"])):
            weight, D = self._kept(self._surface, points, self._make_surface)
            for lines in _slices(K.shape[1], D.size):
                from_gas[points, lines], from_background[points, lines] = kernels.surface_field(
                    D, K[:, lines], E[:, lines], weight, NUMPY)
        return from_gas, from_background


__all__ = ["BLOCK_ELEMENTS", "NucleusPaths"]
