"""Unit tests for the Core/Coma state container."""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import ComaRecipe
from ComaSpec.Core import make_coma as build_coma
from ComaSpec.Core.Coma import MAX_NCELL, Coma
from ComaSpec.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL, NPROPS
from ComaSpec.Utils.Validation import ValidationError


def make_state(ncell=3, nlevel=4):
    xbound = np.linspace(1.0, 4.0, ncell + 1)
    xcell = 0.5 * (xbound[:-1] + xbound[1:])
    props = np.empty((NPROPS, ncell), dtype=np.float64)
    props[ITEMP] = np.linspace(50.0, 70.0, ncell)
    props[IDEN] = np.linspace(10.0, 30.0, ncell)
    props[IVEL] = np.linspace(100.0, 300.0, ncell)
    props[IELE] = np.linspace(1.0, 3.0, ncell)
    props[ITEL] = np.linspace(100.0, 120.0, ncell)
    props = np.asfortranarray(props)
    frac = np.asfortranarray(np.full((ncell, nlevel), 1.0 / nlevel))
    population = np.asfortranarray(frac * props[IDEN][:, None])
    return xcell, xbound, props, frac, population


def make_coma(ncell=3, nlevel=4, *, reverse=False, zero_density_index=None):
    xcell, xbound, props, frac, population = make_state(ncell=ncell, nlevel=nlevel)
    if zero_density_index is not None:
        props[IDEN, zero_density_index] = 0.0
        frac[zero_density_index] = 0.0
        population[zero_density_index] = 0.0
    if reverse:
        xcell = xcell[::-1]
        xbound = xbound[::-1]
        props = props[:, ::-1]
        frac = frac[::-1]
        population = population[::-1]
    return Coma(
        xcell=xcell,
        xbound=xbound,
        props=props,
        nlevel=nlevel,
        frac=frac,
        population=population,
    )


def assert_float64_c(array, shape):
    assert array.shape == shape
    assert array.dtype == np.float64
    assert array.flags["C_CONTIGUOUS"]
    assert array.flags["OWNDATA"]


def test_constructor_materializes_documented_state_arrays():
    xcell, xbound, props, frac, population = make_state()
    coma = Coma(
        xcell=xcell,
        xbound=xbound,
        props=props,
        nlevel=4,
        frac=frac,
        population=population,
    )

    assert coma.ncell == 3
    assert coma.nprops == NPROPS
    assert coma.nlevel == 4
    assert_float64_c(coma.xcell, (3,))
    assert_float64_c(coma.xbound, (4,))
    assert_float64_c(coma.props, (NPROPS, 3))
    assert_float64_c(coma.frac, (3, 4))
    assert_float64_c(coma.population, (3, 4))


def test_constructor_owns_fresh_c_contiguous_copies():
    xcell, xbound, props, frac, population = make_state()
    coma = Coma(
        xcell=xcell,
        xbound=xbound,
        props=props,
        nlevel=4,
        frac=frac,
        population=population,
    )

    original_xcell = coma.xcell.copy()
    original_xbound = coma.xbound.copy()
    original_props = coma.props.copy()
    original_frac = coma.frac.copy()
    original_population = coma.population.copy()

    xcell[:] = -1.0
    xbound[:] = -1.0
    props[:] = -1.0
    frac[:] = -1.0
    population[:] = -1.0

    assert np.array_equal(coma.xcell, original_xcell)
    assert np.array_equal(coma.xbound, original_xbound)
    assert np.array_equal(coma.props, original_props)
    assert np.array_equal(coma.frac, original_frac)
    assert np.array_equal(coma.population, original_population)


def test_constructor_defaults_population_storage_to_zero():
    xcell, xbound, props, _, _ = make_state(nlevel=2)
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=2)

    assert_float64_c(coma.frac, (3, 2))
    assert_float64_c(coma.population, (3, 2))
    assert np.all(coma.frac == 0.0)
    assert np.all(coma.population == 0.0)


@pytest.mark.parametrize("nlevel", [1, 0, -3, 2.5, True, "2"])
def test_constructor_rejects_invalid_nlevel(nlevel):
    xcell, xbound, props, _, _ = make_state()
    with pytest.raises(ValidationError, match="nlevel"):
        Coma(xcell=xcell, xbound=xbound, props=props, nlevel=nlevel)


def test_constructor_rejects_wrong_xcell_shape():
    xcell, xbound, props, _, _ = make_state()
    with pytest.raises(ValidationError, match="xcell"):
        Coma(xcell=xcell[:-1], xbound=xbound, props=props, nlevel=2)


def test_constructor_rejects_wrong_xbound_shape():
    xcell, xbound, props, _, _ = make_state()
    with pytest.raises(ValidationError, match="xbound"):
        Coma(xcell=xcell, xbound=xbound[:-1], props=props, nlevel=2)


def test_constructor_rejects_wrong_props_shape():
    xcell, xbound, props, _, _ = make_state()
    with pytest.raises(ValidationError, match="props"):
        Coma(xcell=xcell, xbound=xbound, props=props[:-1], nlevel=2)


def test_constructor_rejects_wrong_population_shapes():
    xcell, xbound, props, frac, population = make_state()
    with pytest.raises(ValidationError, match="frac"):
        Coma(xcell=xcell, xbound=xbound, props=props, nlevel=4, frac=frac[:, :-1])
    with pytest.raises(ValidationError, match="population"):
        Coma(
            xcell=xcell,
            xbound=xbound,
            props=props,
            nlevel=4,
            population=population[:, :-1],
        )


def test_validate_accepts_valid_state_and_returns_self():
    coma = make_coma()
    decreasing = make_coma(reverse=True)

    assert coma.validate() is coma
    assert decreasing.validate() is decreasing


def test_validate_rejects_state_shape_drift():
    coma = make_coma()
    coma.xcell = coma.xcell[:-1].copy()

    with pytest.raises(ValidationError, match="xcell.*shape"):
        coma.validate()


def test_validate_rejects_state_dtype_drift():
    coma = make_coma()
    coma.props = coma.props.astype(np.float32)

    with pytest.raises(ValidationError, match="props.*dtype"):
        coma.validate()


def test_validate_rejects_state_contiguity_drift():
    coma = make_coma()
    coma.props = np.asfortranarray(coma.props)

    with pytest.raises(ValidationError, match="props.*C-contiguous"):
        coma.validate()


def test_validate_rejects_nonfinite_state_values():
    coma = make_coma()
    coma.frac[0, 0] = np.nan

    with pytest.raises(ValidationError, match="frac.*finite"):
        coma.validate()


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c.props.__setitem__((ITEMP, 0), 0.0), "gas_temperature"),
        (lambda c: c.props.__setitem__((ITEL, 0), 0.0), "electron_temperature"),
        (lambda c: c.props.__setitem__((IDEN, 0), -1.0), "total_density"),
        (lambda c: c.props.__setitem__((IELE, 0), -1.0), "electron_density"),
        (lambda c: c.frac.__setitem__((0, 0), -1.0e-6), "frac.*non-negative"),
        (
            lambda c: c.population.__setitem__((0, 0), -1.0e-6),
            "population.*non-negative",
        ),
    ],
)
def test_validate_rejects_nonphysical_profiles(mutate, match):
    coma = make_coma()
    mutate(coma)

    with pytest.raises(ValidationError, match=match):
        coma.validate()


@pytest.mark.parametrize(
    ("xbound", "xcell", "match"),
    [
        ([1.0, 2.0, 2.0, 4.0], [1.5, 2.0, 3.0], "monotonic"),
        ([1.0, 3.0, 2.0, 4.0], [2.0, 2.5, 3.0], "monotonic"),
        ([1.0, 2.0, 3.0, 4.0], [1.0, 2.5, 3.5], "inside"),
    ],
)
def test_validate_rejects_invalid_grid_geometry(xbound, xcell, match):
    _, _, props, frac, population = make_state()
    coma = Coma(
        xcell=xcell,
        xbound=xbound,
        props=props,
        nlevel=4,
        frac=frac,
        population=population,
    )

    with pytest.raises(ValidationError, match=match):
        coma.validate()


def test_validate_rejects_fraction_rows_not_summing_to_one():
    coma = make_coma()
    coma.frac[0, 0] += 0.1

    with pytest.raises(ValidationError, match="frac rows must sum to one"):
        coma.validate()


def test_validate_accepts_zero_density_rows_with_zero_fractions():
    coma = make_coma(zero_density_index=1)

    assert np.array_equal(coma.population_solve_mask, np.array([True, False, True]))
    assert coma.validate() is coma


def test_validate_rejects_nonzero_fraction_rows_for_zero_density_cells():
    coma = make_coma(zero_density_index=1)
    coma.frac[1, 0] = 1.0

    with pytest.raises(ValidationError, match="zero density"):
        coma.validate()


def test_property_accessors_return_symbolic_props_rows():
    xcell, xbound, props, _, _ = make_state()
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=2)

    accessors = [
        (coma.gas_temperature, ITEMP),
        (coma.total_density, IDEN),
        (coma.radial_velocity, IVEL),
        (coma.electron_density, IELE),
        (coma.electron_temperature, ITEL),
    ]
    for accessor, row_index in accessors:
        assert np.shares_memory(accessor, coma.props)
        assert accessor.base is coma.props
        assert np.array_equal(accessor, coma.props[row_index])


def test_property_accessors_are_properties_returning_live_views():
    xcell, xbound, props, _, _ = make_state()
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=2)

    with pytest.raises(AttributeError):
        coma.gas_temperature = np.zeros(coma.ncell, dtype=np.float64)

    coma.gas_temperature[:] = 123.0
    coma.electron_density[1] = 456.0

    assert np.all(coma.props[ITEMP] == 123.0)
    assert coma.props[IELE, 1] == 456.0


def test_fraction_to_population_materializes_level_densities():
    xcell, xbound, props, _, _ = make_state(nlevel=3)
    frac = np.array(
        [
            [0.2, 0.3, 0.5],
            [1.0, 0.0, 0.0],
            [0.25, 0.25, 0.5],
        ],
        dtype=np.float64,
    )
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=3, frac=frac)

    coma.fraction_to_population()

    assert np.allclose(coma.population, frac * props[IDEN][:, None])
    assert np.allclose(coma.population.sum(axis=1), coma.total_density)


def test_population_to_fraction_round_trip_preserves_normalized_fractions():
    xcell, xbound, props, _, _ = make_state(nlevel=3)
    frac = np.array(
        [
            [0.2, 0.3, 0.5],
            [1.0, 0.0, 0.0],
            [0.25, 0.25, 0.5],
        ],
        dtype=np.float64,
    )
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=3, frac=frac)

    coma.fraction_to_population()
    coma.population_to_fraction()

    assert np.allclose(coma.frac, frac)
    assert np.allclose(coma.frac.sum(axis=1), 1.0)
    assert np.allclose(coma.total_density, coma.population.sum(axis=1))
    assert coma.validate() is coma


def test_population_to_fraction_zero_density_sets_fraction_to_zero_and_excludes_cell():
    xcell, xbound, props, _, _ = make_state(nlevel=3)
    population = np.array(
        [
            [2.0, 3.0, 5.0],
            [0.0, 0.0, 0.0],
            [4.0, 4.0, 8.0],
        ],
        dtype=np.float64,
    )
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=3, population=population)

    coma.population_to_fraction()

    assert np.allclose(coma.total_density, [10.0, 0.0, 16.0])
    assert np.allclose(coma.frac[0], [0.2, 0.3, 0.5])
    assert np.allclose(coma.frac[1], [0.0, 0.0, 0.0])
    assert np.allclose(coma.frac[2], [0.25, 0.25, 0.5])
    assert np.all(np.isfinite(coma.frac))
    assert np.array_equal(coma.population_solve_mask, np.array([True, False, True]))
    assert coma.validate() is coma


def test_source_context_and_metadata_are_owned_by_coma():
    xcell, xbound, props, _, _ = make_state()
    metadata = {"nucleus_radius": 1.2e3, "provenance": "unit-test"}
    coma = Coma(
        xcell=xcell,
        xbound=xbound,
        props=props,
        nlevel=2,
        heliocentric_distance=1.5,
        production_rate=1.0e28,
        metadata=metadata,
    )

    assert coma.heliocentric_distance == 1.5
    assert coma.production_rate == 1.0e28
    assert coma.metadata == metadata
    assert coma.metadata is not metadata

    metadata["provenance"] = "mutated"
    assert coma.metadata["provenance"] == "unit-test"


def test_radial_traversal_helpers_are_physical_order_not_stored_order():
    xcell, xbound, props, _, _ = make_state()
    increasing = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=2)
    assert np.array_equal(increasing.inner_to_outer_indices(), np.array([0, 1, 2]))
    assert np.array_equal(increasing.outer_to_inner_indices(), np.array([2, 1, 0]))

    reversed_props = props[:, ::-1]
    decreasing = Coma(
        xcell=xcell[::-1],
        xbound=xbound[::-1],
        props=reversed_props,
        nlevel=2,
    )
    assert np.array_equal(decreasing.inner_to_outer_indices(), np.array([2, 1, 0]))
    assert np.array_equal(decreasing.outer_to_inner_indices(), np.array([0, 1, 2]))
    assert np.array_equal(
        increasing.xcell[increasing.inner_to_outer_indices()],
        decreasing.xcell[decreasing.inner_to_outer_indices()],
    )


def test_observer_to_back_indices_preserves_explicit_ray_segment_order():
    xcell, xbound, props, _, _ = make_state()
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=2)
    ray_order = np.array([2, 1, 0, 1], dtype=np.int64)

    indices = coma.observer_to_back_indices(ray_order)
    reverse = coma.observer_to_back_indices(ray_order, reverse=True)

    assert indices.dtype == np.intp
    assert indices.flags["C_CONTIGUOUS"]
    assert np.array_equal(indices, ray_order)
    assert np.array_equal(reverse, ray_order[::-1])


def test_observer_to_back_indices_validates_ray_segment_indices():
    xcell, xbound, props, _, _ = make_state()
    coma = Coma(xcell=xcell, xbound=xbound, props=props, nlevel=2)

    with pytest.raises(ValidationError, match="one-dimensional"):
        coma.observer_to_back_indices(np.array([[0, 1]]))
    with pytest.raises(ValidationError, match="integer"):
        coma.observer_to_back_indices(np.array([0.0, 1.0]))
    with pytest.raises(ValidationError, match="out of bounds"):
        coma.observer_to_back_indices(np.array([0, coma.ncell]))


# --- the largest number of cells -----------------------------------------------------


def test_a_coma_has_at_most_1000_cells():
    assert MAX_NCELL == 1000
    coma = make_coma(ncell=MAX_NCELL)
    coma.validate()
    with pytest.raises(ValidationError, match="ncell must be at most 1000, got 1001"):
        make_coma(ncell=MAX_NCELL + 1)
    coma.ncell = MAX_NCELL + 1
    with pytest.raises(ValidationError, match="ncell must be at most 1000, got 1001"):
        coma.validate()


@pytest.mark.parametrize("build", [build_coma, lambda **settings: ComaRecipe(**settings).build()],
                         ids=["make_coma", "ComaRecipe"])
def test_the_builders_refuse_more_than_1000_cells(build):
    settings = dict(r_nucleus=2.0e3, r_outer=1.0e9, heliocentric_distance=1.0, nlevel=2,
                    production_rate=1.0e28)
    assert build(ncell=1000, **settings).ncell == 1000
    with pytest.raises(ValidationError, match="ncell must be at most 1000, got 1001"):
        build(ncell=1001, **settings)
