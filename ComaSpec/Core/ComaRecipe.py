"""The settings of a coma, before anything is computed.

A built `Coma` holds arrays. It no longer knows the outflow speed or the temperature law they
came from, so it cannot be rebuilt with another value. A `ComaRecipe` keeps the arguments of
`make_coma`, and builds the coma when asked::

    recipe = ComaRecipe(ncell=100, ..., production_rate=1.5e27)
    coma = recipe.build()                                    # as make_coma(...)
    other = recipe.replace(production_rate=3.0e27).build()   # `recipe` is unchanged

An argument that was left out stays left out (`None`) and is resolved by `build()`. So the
production rate of ortho- or para-H2O, if not given, is always its share of the *present*
`background`. To vary the amount of water, replace the background and leave
`production_rate` out: an explicit value changes neither the colliders nor the electrons.
"""

from __future__ import annotations

import copy
import dataclasses

from .ComaFactory import ComaFactory, warn_default_photodissociation


@dataclasses.dataclass(init=False, frozen=True, eq=False)
class ComaRecipe:
    """The arguments of `make_coma`, not evaluated. Read-only: use `replace` to change one.

    The profiles, background, nucleus and initializer are copied when the recipe is made and
    again by `build()`, so changing them elsewhere, or solving one coma, does not affect the
    next. The molecule is shared, not copied: changing it in place changes every recipe that
    holds it. A recipe can be pickled if the objects in it can.
    """

    ncell: int
    r_nucleus: float
    r_outer: float
    heliocentric_distance: float
    nlevel: int
    production_rate: object
    molecule: object
    background: object
    initializer: object
    velocity_profile: object
    temperature_profile: object
    density_profile: object
    electron_profile: object
    nucleus: object

    def __init__(self, *, ncell, r_nucleus, r_outer, heliocentric_distance, nlevel,
                 production_rate=None, molecule=None, background=None, initializer=None,
                 velocity_profile=None, temperature_profile=None, density_profile=None,
                 electron_profile=None, nucleus=None):
        self._store(dict(
            ncell=ncell, r_nucleus=r_nucleus, r_outer=r_outer,
            heliocentric_distance=heliocentric_distance, nlevel=nlevel,
            production_rate=production_rate, molecule=molecule, background=background,
            initializer=initializer, velocity_profile=velocity_profile,
            temperature_profile=temperature_profile, density_profile=density_profile,
            electron_profile=electron_profile, nucleus=nucleus))
        warn_default_photodissociation(molecule, density_profile, stacklevel=2)

    def _store(self, settings):
        for name, value in _copied(settings).items():
            object.__setattr__(self, name, value)

    def _settings(self):
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}

    def replace(self, **changes):
        """A new recipe with some arguments changed; `None` leaves an argument out again."""

        settings = self._settings()
        unknown = sorted(set(changes) - set(settings))
        if unknown:
            raise TypeError(f"unknown argument {', '.join(map(repr, unknown))}; "
                            f"a coma is made from {', '.join(settings)}")
        settings.update(changes)
        new = object.__new__(type(self))
        new._store(settings)
        if {"molecule", "density_profile"} & set(changes):
            warn_default_photodissociation(new.molecule, new.density_profile, stacklevel=2)
        return new

    def build(self):
        """The `Coma`, the same as from `make_coma` with these arguments."""

        settings = _copied(self._settings())
        factory = ComaFactory(**{name: settings.pop(name) for name in (
            "velocity_profile", "temperature_profile", "density_profile", "electron_profile",
            "initializer")})
        return factory.build(**settings)


def _copied(settings):
    copies = {}
    for name, value in settings.items():
        try:
            copies[name] = value if name == "molecule" else copy.deepcopy(value)
        except Exception as error:
            raise TypeError(f"a ComaRecipe copies its arguments, and {name} ({type(value).__name__}) "
                            f"cannot be copied: {error}") from error
    return copies


__all__ = ["ComaRecipe"]
