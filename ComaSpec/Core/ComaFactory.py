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
remains a validated state container.
"""

from __future__ import annotations

import inspect

import numpy as np

from ..Profiles.DensityProfile import DensityProfile
from ..Profiles.ElectronProfile import ElectronProfile
from ..Profiles.TemperatureProfile import TemperatureProfile
from ..Profiles.VelocityProfile import VelocityProfile
from ..Populations.PopulationInitializer import GroundStateInitializer
from ..Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL, NPROPS
from .Coma import Coma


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

        velocity = self.velocity_profile.evaluate(xcell)
        temperature = self.temperature_profile.evaluate(xcell)
        density = self.density_profile.evaluate(
            xcell, velocity,
            production_rate=production_rate,
            heliocentric_distance=heliocentric_distance,
            r_nucleus=r_nucleus,
        )

        collider_names, collider_density = (), None
        ionizing_rate, ionizing_velocity = production_rate, velocity
        if background is not None:
            background_velocity = (velocity if background.velocity_profile is None
                                   else background.velocity_profile.evaluate(xcell))
            collider_names = (background.name,)
            collider_density = background.density_profile.evaluate(
                xcell, background_velocity,
                production_rate=background.production_rate,
                heliocentric_distance=heliocentric_distance,
                r_nucleus=r_nucleus,
            )[None, :]
            ionizing_rate, ionizing_velocity = background.production_rate, background_velocity

        # cell boundaries let ElectronProfile cell-average its T_e ramp (issue #20);
        # a user-supplied electron model without an `xbound` argument still works
        extra = {"xbound": xbound} if _accepts_xbound(self.electron_profile.evaluate) else {}
        electron_density, electron_temperature = self.electron_profile.evaluate(
            xcell=xcell,
            **extra,
            velocity=ionizing_velocity,
            temperature=temperature,
            production_rate=ionizing_rate,
            heliocentric_distance=heliocentric_distance,
        )

        props = np.zeros((NPROPS, ncell), dtype=np.float64, order="C")
        props[ITEMP] = temperature
        props[IDEN] = density
        props[IVEL] = velocity
        props[IELE] = electron_density
        props[ITEL] = electron_temperature

        coma = Coma(
            xcell=xcell,
            xbound=xbound,
            props=props,
            nlevel=nlevel,
            heliocentric_distance=heliocentric_distance,
            production_rate=production_rate,
            nucleus=nucleus,
            collider_density=collider_density,
            collider_names=collider_names,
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

    `nucleus` (a `Nucleus` with `radius == r_nucleus`) is attached as
    `coma.nucleus`, the inner radiative boundary the RT solvers read.
    `background` (a `BackgroundGas`) supplies the collider density and the
    electrons; `production_rate` may then be omitted for an ortho/para-H2O
    `molecule`, which takes its share of the background water.
    """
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
