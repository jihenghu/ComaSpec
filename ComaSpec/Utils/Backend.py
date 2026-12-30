"""Array backends: the functions a kernel may call, from NumPy and SciPy or from another library.

A kernel (`ComaSpec/Kernels/`) is a pure function of arrays that holds one piece of
physics. It never imports an array library. It receives a `Backend` as its last
argument, `xp`, and calls every array function through it::

    def escape_beta(tau, xp):
        return ... xp.expm1(-tau) ...

    escape_beta(tau, NUMPY)

so the same formula runs on NumPy and, in v2, on JAX. There is no global "current
backend": the caller chooses, and both can be used in one program. In v1.x the objects of
ComaSpec always pass `NUMPY`. Forgetting `xp` is a `TypeError`.

Rules for kernels
-----------------

1. No in-place writes (``a[i] = x``, ``a += x`` on an argument, ``out=``): use `where`,
   concatenation and whole-array expressions.
2. No loops, branches or array shapes that depend on data values, and no boolean-mask
   indexing. Ragged data are padded by the caller.
3. No exceptions. A kernel whose input can be invalid also returns a boolean `valid`, and the
   caller decides: an object raises the `ValidationError`, compiled code turns it into a status.
4. Array functions only through `xp`, constants from `Utils.Constants`.
5. A masked expression must not form 0/0 or inf in the branch it drops: first replace the
   input there by a safe value, then select with `where`. A plain `where` gives the right
   value but a NaN derivative in JAX. Such a kernel raises no floating-point warnings either.
6. Arrays and numbers in, arrays out: no `Coma`, `Molecule` or line objects. A kernel is written
   for one set of parameters; JAX adds the batch axis with `vmap`, so `valid` is one per set.

`Tests/Unit/test_kernels.py` checks rules 1, 3 and 4 in the source of every kernel, as far as
the syntax shows them; rules 2, 5 and 6 are for the review. Arguments are `float64` arrays or
scalars: the caller converts them.
"""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
from scipy import special

#: Every name a backend provides. Add one here, and to each backend, when a kernel needs it.
NAMES = (
    # constants
    "pi",
    # elementwise
    "abs", "exp", "expm1", "isfinite", "log", "log1p", "maximum", "minimum", "sqrt", "where",
    # reductions, scans and products
    "all", "any", "cumsum", "einsum", "sum",
    # building and gathering
    "concatenate", "gradient", "stack", "take", "take_along_axis",
    # linear algebra: the right-hand side of `solve` is always (..., n, k); NumPy 1 and 2 read
    # (..., n) differently
    "solve",
    # special functions
    "erf", "i0e", "k0e", "ndtr",
)


class Backend:
    """The functions of `NAMES`, as read-only attributes, from one array library."""

    __slots__ = ("name", "_functions")

    def __init__(self, name, functions):
        missing = sorted(set(NAMES) - set(functions))
        unknown = sorted(set(functions) - set(NAMES))
        if missing or unknown:
            raise ValueError(f"backend {name!r}: missing {missing}, unknown {unknown}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "_functions", MappingProxyType(dict(functions)))

    def __getattr__(self, attribute):
        # only called for names that are not slots
        if attribute in NAMES:
            return self._functions[attribute]
        raise AttributeError(f"{attribute!r} is not a backend function; see NAMES in "
                             "ComaSpec/Utils/Backend.py")

    def __setattr__(self, attribute, value):
        raise AttributeError("a Backend is read-only")

    def __reduce__(self):
        # copied and pickled by reference, as the module constant of the same name (`NUMPY`)
        return self.name.upper()

    def __repr__(self) -> str:
        return f"Backend({self.name!r})"


_SCIPY = {"solve": np.linalg.solve, "erf": special.erf, "i0e": special.i0e,
          "k0e": special.k0e, "ndtr": special.ndtr}

#: NumPy and SciPy, the backend of every ComaSpec object.
NUMPY = Backend("numpy", {name: _SCIPY[name] if name in _SCIPY else getattr(np, name)
                          for name in NAMES})


__all__ = ["Backend", "NAMES", "NUMPY"]
