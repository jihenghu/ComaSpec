"""Build a `Coma` by orchestrating the profile models in the standard sequence.

Sequence (v2 design spec section 5.1):
    boundaries -> centers -> velocity -> temperature -> density
    -> [background colliders] -> electrons -> assemble props -> Coma
    -> (optional) initialize populations

With a `BackgroundGas` (design D18) the modelled molecule and the bulk gas are
built separately on the same grid: `props[IDEN]` from the molecule's own
production rate (for an ortho/para-H2O molecule, its share of the background's
total water by default), `collider_density` from the background's total
production rate and outflow, and the electrons from the background too — the
ionosphere is made by the bulk gas, not by a trace species. Without one, the
molecule is taken to be the whole coma gas (legacy behaviour).

The factory keeps the physics in the swappable `Profiles/` objects; `Coma`
remains a validated state container. The order of the steps is in `coma_state`.
"""

from __future__ import annotations

import inspect
import re
import warnings
from typing import NamedTuple

import numpy as np

from ..Profiles.DensityProfile import DensityProfile
from ..Profiles.ElectronProfile import ElectronProfile
from ..Profiles.TemperatureProfile import TemperatureProfile
from ..Profiles.VelocityProfile import VelocityProfile
from ..Populations.PopulationInitializer import GroundStateInitializer
from ..Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL, NPROPS
from .Coma import Coma


class ComaState(NamedTuple):
    """The radial fields of a coma, one value per cell; `collider_density` may be `None`."""

    velocity: object
    temperature: object
    density: object
    collider_density: object
    electron_density: object
    electron_temperature: object


def coma_state(xcell, *, velocity, temperature, density, electrons, colliders=None):
    """Compute the fields of a coma in the standard order, from one function per profile.

    ``velocity(r)``, ``temperature(r)``, ``density(r, v)``, ``colliders(r, v)`` giving the
    density and the velocity of the background gas, and ``electrons(r, v, T)`` giving
    ``(n_e, T_e)``, where `v` is the velocity of the gas that makes the electrons: the
    background, or the molecule without one.

    This holds only the order, and calls no array library. `ComaFactory` passes the methods of
    the profile objects, which check values and work with NumPy only. Kernels
    (`Kernels/Profiles.py`) can be passed instead, and then it can be compiled by JAX.
    """

    v = velocity(xcell)
    T = temperature(xcell)
    n = density(xcell, v)
    n_collider, v_ionized = (None, v) if colliders is None else colliders(xcell, v)
    n_e, T_e = electrons(xcell, v_ionized, T)
    return ComaState(v, T, n, n_collider, n_e, T_e)


class ComaFactory:
    def __init__(
        self,
        velocity_profile=None,
        temperature_profile=None,
        density_profile=None,
        electron_profile=None,
        initializer=None,
    ):
        self.velocity_profile = velocity_profile or VelocityProfile()
        self.temperature_profile = temperature_profile or TemperatureProfile()
        self.density_profile = density_profile or DensityProfile()
        self.electron_profile = electron_profile or ElectronProfile()
        self.initializer = initializer if initializer is not None else GroundStateInitializer()

    def build(
        self,
        *,
        ncell,
        r_nucleus,
        r_outer,
        heliocentric_distance,
        nlevel,
        production_rate=None,
        molecule=None,
        nucleus=None,
        background=None,
    ):
        if ncell < 1:
            raise ValueError("ncell must be >= 1")
        if not np.isfinite(r_nucleus) or not np.isfinite(r_outer):
            raise ValueError("r_nucleus and r_outer must be finite")
        if not (0.0 < r_nucleus < r_outer):
            raise ValueError("require 0 < r_nucleus < r_outer")
        if not np.isfinite(heliocentric_distance) or heliocentric_distance <= 0.0:
            raise ValueError("heliocentric_distance must be finite and positive")

        # logarithmic shells; cell centers are the geometric means
        xbound = np.geomspace(r_nucleus, r_outer, ncell + 1)
        xcell = np.sqrt(xbound[:-1] * xbound[1:])

        if production_rate is None:
            if background is None:
                raise ValueError("production_rate is required without a background gas")
            production_rate = background.production_rate_of(molecule)

        def density(r, v):
            return self.density_profile.evaluate(
                r, v,
                production_rate=production_rate,
                heliocentric_distance=heliocentric_distance,
                r_nucleus=r_nucleus,
            )

        def colliders(r, v):
            v_bg = v if background.velocity_profile is None else background.velocity_profile.evaluate(r)
            n_bg = background.density_profile.evaluate(
                r, v_bg,
                production_rate=background.production_rate,
                heliocentric_distance=heliocentric_distance,
                r_nucleus=r_nucleus,
            )
            return n_bg, v_bg

        ionizing_rate = production_rate if background is None else background.production_rate
        # cell boundaries let ElectronProfile cell-average its T_e ramp (issue #20);
        # a user-supplied electron model without an `xbound` argument still works
        extra = {"xbound": xbound} if _accepts_xbound(self.electron_profile.evaluate) else {}

        def electrons(r, v, T):
            return self.electron_profile.evaluate(
                xcell=r,
                **extra,
                velocity=v,
                temperature=T,
                production_rate=ionizing_rate,
                heliocentric_distance=heliocentric_distance,
            )

        state = coma_state(
            xcell,
            velocity=self.velocity_profile.evaluate,
            temperature=self.temperature_profile.evaluate,
            density=density,
            electrons=electrons,
            colliders=None if background is None else colliders,
        )

        props = np.zeros((NPROPS, ncell), dtype=np.float64, order="C")
        props[ITEMP] = state.temperature
        props[IDEN] = state.density
        props[IVEL] = state.velocity
        props[IELE] = state.electron_density
        props[ITEL] = state.electron_temperature

        coma = Coma(
            xcell=xcell,
            xbound=xbound,
            props=props,
            nlevel=nlevel,
            heliocentric_distance=heliocentric_distance,
            production_rate=production_rate,
            nucleus=nucleus,
            collider_density=(None if background is None
                              else np.asarray(state.collider_density)[None, :]),
            collider_names=() if background is None else (background.name,),
            background=background,
        )
        self.initializer.apply(coma, molecule=molecule)
        return coma.validate()


def _accepts_xbound(evaluate):
    try:
        params = inspect.signature(evaluate).parameters
    except (TypeError, ValueError):
        return False
    return "xbound" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


#: Names of water: "H2O", "water", "o-H2O", "para-H2O", "oh2o", with anything after a separator,
#: but not CH2O, H2O2 or H2O+.
_WATER_NAME = re.compile(r"((ortho|para|o|p)[- ]?)?(h2o|water)(?![a-z0-9+])", re.IGNORECASE)


def warn_default_photodissociation(molecule, density_profile, *, stacklevel):
    """Warn if a molecule other than water is about to get the photodissociation rate of water."""

    if density_profile is not None or molecule is None:
        return
    name = str(getattr(molecule, "name", ""))
    if getattr(molecule, "parent", None) == "H2O" or _WATER_NAME.match(name):
        return
    beta = DensityProfile().beta
    warnings.warn(
        f"no density_profile given for {name!r}: its density uses the photodissociation rate of "
        f"water, {beta:g} s^-1 at 1 AU. Pass density_profile=DensityProfile(beta=...) or "
        "DensityProfile.from_photorates(...) to set the rate",
        UserWarning, stacklevel=stacklevel + 1)


def make_coma(
    *,
    ncell,
    r_nucleus,
    r_outer,
    heliocentric_distance,
    nlevel,
    production_rate=None,
    molecule=None,
    background=None,
    initializer=None,
    velocity_profile=None,
    temperature_profile=None,
    density_profile=None,
    electron_profile=None,
    nucleus=None,
):
    """Convenience one-call builder using default profiles unless overridden.

    `ncell` is at most 1000 (`Coma`).

    `nucleus` (a `Nucleus` with `radius == r_nucleus`) is attached as
    `coma.nucleus`, the inner radiative boundary the RT solvers read.
    `background` (a `BackgroundGas`) supplies the collider density and the
    electrons; `production_rate` may then be omitted for an ortho/para-H2O
    `molecule`, which takes its share of the background water.

    `ComaRecipe` takes the same arguments and keeps them, to build variants of a coma.
    """
    warn_default_photodissociation(molecule, density_profile, stacklevel=2)
    factory = ComaFactory(
        velocity_profile=velocity_profile,
        temperature_profile=temperature_profile,
        density_profile=density_profile,
        electron_profile=electron_profile,
        initializer=initializer,
    )
    return factory.build(
        ncell=ncell,
        r_nucleus=r_nucleus,
        r_outer=r_outer,
        production_rate=production_rate,
        heliocentric_distance=heliocentric_distance,
        nlevel=nlevel,
        molecule=molecule,
        nucleus=nucleus,
        background=background,
    )
