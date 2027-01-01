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


def only_single_line_method_replaced(obj, single, many):
    """Whether `obj` brings its own method `single` (one line) but not its own `many` (all lines).

    Calculations use the method for all lines. A user class that replaces only the one for a
    single line is then asked line by line, so that its version is never skipped silently.
    """

    if single in vars(obj) or many in vars(obj):
        return many not in vars(obj)
    for cls in type(obj).__mro__:
        if many in vars(cls):
            return False
        if single in vars(cls):
            return True
    return False


def method_replaced(obj, name, base):
    """Whether `obj` uses another method `name` than `base`, a class or a record of its methods."""

    return name in vars(obj) or getattr(type(obj), name) is not getattr(base, name)


__all__ = ["LineTable", "method_replaced", "only_single_line_method_replaced"]
