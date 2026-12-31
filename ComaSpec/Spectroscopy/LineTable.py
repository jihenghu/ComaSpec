"""The constants of many lines as arrays, for calculations over all lines at once."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LineTable:
    """`MolecularLine` constants, one entry per line; the names are those of `MolecularLine`.

    Made from the line objects whenever it is needed (well below 2 ms for 2000 lines) and not kept,
    so a line that is changed between two solves is never read from an old copy.
    """

    nu_ul: np.ndarray
    A_ul: np.ndarray
    B_ul: np.ndarray
    B_lu: np.ndarray
    g_lower: np.ndarray
    g_upper: np.ndarray
    E_lower: np.ndarray
    E_upper: np.ndarray
    sigma_ul: np.ndarray
    level_lower: np.ndarray   #: integer
    level_upper: np.ndarray   #: integer

    @classmethod
    def from_lines(cls, lines):
        """Collect the constants of `lines`, a sequence of `MolecularLine`."""

        lines = list(lines)
        columns = {}
        for name in cls.__dataclass_fields__:
            dtype = np.intp if name.startswith("level_") else np.float64
            columns[name] = np.array([getattr(line, name) for line in lines], dtype=dtype)
        return cls(**columns)


__all__ = ["LineTable"]
