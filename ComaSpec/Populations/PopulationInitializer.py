"""Level-population initializers.

Each initializer sets `coma.frac` and then materializes `coma.population` via
`coma.fraction_to_population()`. `GroundStateInitializer` needs no molecule;
`LTEInitializer` reads level energies/degeneracies from the molecule and the
per-cell temperature from the coma. `PreviousSolutionInitializer` reuses an
existing normalized fraction or population field with the current coma density.
"""

from __future__ import annotations

import numpy as np

from ..Kernels import Rates as kernels
from ..Utils.Backend import NUMPY


class GroundStateInitializer:
    """All population in a single ground level."""

    def __init__(self, ground_level=0):
        self.ground_level = int(ground_level)

    def apply(self, coma, molecule=None):
        if self.ground_level < 0 or self.ground_level >= coma.nlevel:
            raise ValueError("ground_level is out of bounds")
        coma.frac[:] = 0.0
        coma.frac[:, self.ground_level] = 1.0
        coma.fraction_to_population()


class LTEInitializer:
    """Boltzmann populations at each cell's kinetic temperature.

        x_i(r) = g_i exp(-(E_i - E_min) / (k_B T(r))) / Z(T(r))
    """

    def apply(self, coma, molecule):
        if molecule is None:
            raise ValueError("LTEInitializer requires a molecule (energies, degeneracies)")
        if molecule.nlevel != coma.nlevel:
            raise ValueError("molecule.nlevel must match coma.nlevel")
        coma.frac[:] = kernels.boltzmann(coma.gas_temperature, molecule.degeneracies,
                                         molecule.energies, NUMPY)
        coma.fraction_to_population()


class PreviousSolutionInitializer:
    """Initialize fractions from a previous coma, fraction field, or populations."""

    def __init__(self, previous=None, *, frac=None, population=None):
        sources = [previous is not None, frac is not None, population is not None]
        if sum(sources) != 1:
            raise ValueError("provide exactly one of previous, frac, or population")
        self.previous = previous
        self.frac = frac
        self.population = population

    def apply(self, coma, molecule=None):
        if self.previous is not None:
            if hasattr(self.previous, "frac"):
                frac = self.previous.frac
                population = None
            elif hasattr(self.previous, "population"):
                frac = None
                population = self.previous.population
            else:
                raise ValueError("previous must expose frac or population")
        else:
            frac = self.frac
            population = self.population

        if frac is not None:
            new_frac = self._validate_frac(frac, coma)
        else:
            new_frac = self._fraction_from_population(population, coma)
        coma.frac[:] = new_frac
        coma.fraction_to_population()

    @staticmethod
    def _validate_frac(frac, coma):
        values = np.asarray(frac, dtype=np.float64)
        if values.shape != (coma.ncell, coma.nlevel):
            raise ValueError("previous fractions must match coma shape")
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("previous fractions must be finite and non-negative")
        if not np.allclose(values.sum(axis=1), 1.0, rtol=1.0e-12, atol=1.0e-12):
            raise ValueError("previous fraction rows must sum to one")
        return np.ascontiguousarray(values, dtype=np.float64)

    @staticmethod
    def _fraction_from_population(population, coma):
        values = np.asarray(population, dtype=np.float64)
        if values.shape != (coma.ncell, coma.nlevel):
            raise ValueError("previous populations must match coma shape")
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("previous populations must be finite and non-negative")
        totals = values.sum(axis=1, keepdims=True)
        if np.any(totals <= 0.0):
            raise ValueError("previous populations must be positive in every cell")
        return np.ascontiguousarray(values / totals, dtype=np.float64)


__all__ = [
    "GroundStateInitializer",
    "LTEInitializer",
    "PreviousSolutionInitializer",
]
