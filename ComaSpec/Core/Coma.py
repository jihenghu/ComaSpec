"""Core `Coma` state container."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from ..Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL, NPROPS
from ..Utils.Numerics import safe_divide
from ..Utils.Validation import (
    ValidationError,
    as_float64_c,
    require_nonnegative,
    require_positive,
    validate_array,
)

#: The largest number of cells of a coma.
MAX_NCELL = 1000


class Coma:
    """Owns the radial grid, gas profiles (`props`), and populations.

    Arrays are `float64`, C-contiguous. `props` is property-major
    `(nprops, ncell)`; `frac` and `population` are `(ncell, nlevel)`.

    `props[IDEN]` is the density of the *modelled molecule*. Collision partners
    have their own densities, `collider_density (ncollider, ncell)` [m^-3] with
    one row per name in `collider_names` (e.g. ``("H2O",)``, the total water of
    the `background` gas; design D18). A coma built without colliders keeps the
    legacy self-collision rule: `collider("H2O")` is `props[IDEN]`, valid only
    when the modelled molecule is all of the water.

    A coma has at most `MAX_NCELL` cells. Time and memory of the radiative transfer grow with the
    square of the number of cells or faster, and from about 1200 cells the local escape-probability
    solver no longer keeps the paths to the nucleus between iterations.
    """

    def __init__(
        self,
        *,
        xcell,
        xbound,
        props,
        nlevel,
        frac=None,
        population=None,
        heliocentric_distance=None,
        production_rate=None,
        nucleus=None,
        collider_density=None,
        collider_names=(),
        background=None,
        metadata=None,
    ):
        self.xcell = as_float64_c(xcell, name="xcell", ndim=1)
        self.xbound = as_float64_c(xbound, name="xbound", ndim=1)
        self.props = as_float64_c(props, name="props", ndim=2)
        if self.props.shape[0] != NPROPS:
            raise ValidationError(f"props must have shape ({NPROPS}, ncell)")

        self.ncell = int(self.props.shape[1])
        if self.ncell < 1:
            raise ValidationError("ncell must be at least 1")
        self._validate_max_ncell(self.ncell)
        if self.xcell.shape != (self.ncell,):
            raise ValidationError(
                f"xcell must have shape ({self.ncell},), got {self.xcell.shape}"
            )
        if self.xbound.shape != (self.ncell + 1,):
            raise ValidationError(
                f"xbound must have shape ({self.ncell + 1},), got {self.xbound.shape}"
            )

        self.nprops = NPROPS
        self.nlevel = self._validate_nlevel(nlevel)
        state_shape = (self.ncell, self.nlevel)
        self.frac = (
            np.zeros(state_shape, dtype=np.float64, order="C")
            if frac is None
            else as_float64_c(frac, name="frac", shape=state_shape)
        )
        self.population = (
            np.zeros(state_shape, dtype=np.float64, order="C")
            if population is None
            else as_float64_c(population, name="population", shape=state_shape)
        )
        self.heliocentric_distance = heliocentric_distance
        self.production_rate = production_rate
        self.nucleus = nucleus
        self._validate_nucleus()
        self.collider_names = tuple(str(name) for name in collider_names)
        if len(set(self.collider_names)) != len(self.collider_names):
            raise ValidationError(f"collider_names must be unique, got {self.collider_names}")
        self.collider_density = as_float64_c(
            np.zeros((0, self.ncell)) if collider_density is None else collider_density,
            name="collider_density", shape=(len(self.collider_names), self.ncell))
        self.background = background
        self.metadata = {} if metadata is None else dict(metadata)

    @staticmethod
    def _validate_max_ncell(ncell):
        if ncell > MAX_NCELL:
            raise ValidationError(f"ncell must be at most {MAX_NCELL}, got {ncell}")

    @staticmethod
    def _validate_nlevel(nlevel):
        if isinstance(nlevel, (bool, np.bool_)) or not isinstance(nlevel, Integral):
            raise ValidationError("nlevel must be an integer >= 2")
        nlevel_int = int(nlevel)
        if nlevel_int != nlevel or nlevel_int < 2:
            raise ValidationError("nlevel must be an integer >= 2")
        return nlevel_int

    def _validate_nucleus(self):
        """The nucleus, when given, must be the grid's inner boundary."""

        if self.nucleus is None:
            return
        inner = float(np.min(self.xbound))
        if not np.isclose(self.nucleus.radius, inner, rtol=1.0e-9, atol=0.0):
            raise ValidationError(
                f"nucleus.radius ({self.nucleus.radius:g} m) must equal the inner "
                f"grid boundary min(xbound) ({inner:g} m)"
            )

    def validate(self):
        """Validate the complete stored coma state and physical invariants."""

        if isinstance(self.ncell, (bool, np.bool_)) or not isinstance(
            self.ncell, Integral
        ):
            raise ValidationError("ncell must be an integer >= 1")
        ncell = int(self.ncell)
        if ncell != self.ncell or ncell < 1:
            raise ValidationError("ncell must be an integer >= 1")
        self._validate_max_ncell(ncell)
        if self.nprops != NPROPS:
            raise ValidationError(f"nprops must be {NPROPS}")
        nlevel = self._validate_nlevel(self.nlevel)

        validate_array(self.xcell, name="xcell", shape=(ncell,))
        validate_array(self.xbound, name="xbound", shape=(ncell + 1,))
        validate_array(self.props, name="props", shape=(NPROPS, ncell))
        validate_array(self.frac, name="frac", shape=(ncell, nlevel))
        validate_array(self.population, name="population", shape=(ncell, nlevel))
        validate_array(self.collider_density, name="collider_density",
                       shape=(len(self.collider_names), ncell))

        require_positive(self.props[ITEMP], name="gas_temperature")
        require_positive(self.props[ITEL], name="electron_temperature")
        require_nonnegative(self.props[IDEN], name="total_density")
        require_nonnegative(self.props[IELE], name="electron_density")
        require_nonnegative(self.collider_density, name="collider_density")
        require_nonnegative(self.frac, name="frac")
        require_nonnegative(self.population, name="population")

        widths = np.diff(self.xbound)
        if not (np.all(widths > 0.0) or np.all(widths < 0.0)):
            raise ValidationError("xbound must be strictly monotonic")
        lower = np.minimum(self.xbound[:-1], self.xbound[1:])
        upper = np.maximum(self.xbound[:-1], self.xbound[1:])
        if not np.all((self.xcell > lower) & (self.xcell < upper)):
            raise ValidationError("xcell values must lie inside their boundaries")

        self._validate_nucleus()

        row_sums = self.frac.sum(axis=1)
        positive_density = self.population_solve_mask
        if np.any(positive_density) and not np.allclose(
            row_sums[positive_density], 1.0, rtol=1.0e-12, atol=1.0e-12
        ):
            raise ValidationError("frac rows must sum to one for positive density cells")
        if np.any(~positive_density) and not np.allclose(
            self.frac[~positive_density], 0.0, rtol=0.0, atol=1.0e-12
        ):
            raise ValidationError("frac rows must be zero for zero density cells")
        return self

    # --- read-only property views (not copies) ------------------------------
    @property
    def gas_temperature(self):
        return self.props[ITEMP]

    @property
    def total_density(self):
        return self.props[IDEN]

    @property
    def radial_velocity(self):
        return self.props[IVEL]

    @property
    def electron_density(self):
        return self.props[IELE]

    @property
    def electron_temperature(self):
        return self.props[ITEL]

    def collider(self, name):
        """Density [m^-3] of collision partner `name`, a `(ncell,)` view.

        Without stored colliders, ``"H2O"`` falls back to `props[IDEN]`
        (self-collision of a coma of water only).
        """

        if name in self.collider_names:
            return self.collider_density[self.collider_names.index(name)]
        if not self.collider_names and name == "H2O":
            return self.props[IDEN]
        raise KeyError(f"no collider {name!r} in the coma (have {self.collider_names})")

    @property
    def population_solve_mask(self):
        return self.props[IDEN] > 0.0

    # --- traversal helpers ---------------------------------------------------
    def inner_to_outer_indices(self):
        """Return cell indices ordered from smallest to largest radius."""
        return np.ascontiguousarray(np.argsort(self.xcell), dtype=np.intp)

    def outer_to_inner_indices(self):
        """Return cell indices ordered from largest to smallest radius."""
        return np.ascontiguousarray(self.inner_to_outer_indices()[::-1], dtype=np.intp)

    def observer_to_back_indices(self, cell_indices=None, *, reverse=False):
        """Return validated ray segment cell indices in observer-to-back order.

        Ray tracing owns the geometry; this helper preserves whatever segment
        order that layer supplies and optionally flips it for reverse traversal.
        """

        if cell_indices is None:
            indices = np.arange(self.ncell, dtype=np.intp)
        else:
            indices = np.asarray(cell_indices)
            if indices.ndim != 1:
                raise ValidationError("cell_indices must be one-dimensional")
            if not np.issubdtype(indices.dtype, np.integer):
                raise ValidationError("cell_indices must contain integer indices")
            indices = indices.astype(np.intp, copy=True)
            if np.any((indices < 0) | (indices >= self.ncell)):
                raise ValidationError("cell_indices are out of bounds")
        if reverse:
            indices = indices[::-1]
        return np.ascontiguousarray(indices, dtype=np.intp)

    # --- frac <-> population conversions ------------------------------------
    def fraction_to_population(self):
        """`n_i = x_i * n_tot`."""
        self.population[:] = self.frac * self.props[IDEN][:, None]

    def population_to_fraction(self):
        self.props[IDEN] = self.population.sum(axis=1)
        density = self.props[IDEN][:, None]
        self.frac[:] = safe_divide(
            self.population, density, fill=0.0, where=density > 0.0
        )


__all__ = ["Coma", "MAX_NCELL"]
