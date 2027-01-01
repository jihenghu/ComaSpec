"""Excitation mechanisms and rate-matrix assembly.

Each process is one class with a zero-argument constructor; the active model is
the plain list handed to the non-LTE solver::

    mechanisms = [
        SpontaneousEmission(),
        StimulatedEmission(),
        RadiativeAbsorption(),
        MolecularCollision(),         # state-to-state rates (an error if there are none), or ...
        # ThermalizingCollision(),    # ... n_H2O sigma <v> to Boltzmann (HDO, CH3OH)
        ElectronCollision(),
        SolarPumping(),
        # PhotochemicalRates(),   # off by default
    ]
"""

from .PhotochemicalRates import PhotochemicalRates
from .RadiativeAbsorption import RadiativeAbsorption
from .RateMatrixBuilder import RateMatrixBuilder, RateSystem
from .SolarPumping import SolarPumping
from .SpontaneousEmission import SpontaneousEmission
from .StimulatedEmission import StimulatedEmission
from .ThermalizingCollision import ThermalizingCollision
from .TransitionMechanism import TransitionMechanism
from .ElectronCollision import ElectronCollision
from .MolecularCollision import MolecularCollision

__all__ = [
    "PhotochemicalRates",
    "RadiativeAbsorption",
    "RateMatrixBuilder",
    "RateSystem",
    "SolarPumping",
    "SpontaneousEmission",
    "StimulatedEmission",
    "ThermalizingCollision",
    "TransitionMechanism",
    "ElectronCollision",
    "MolecularCollision",
]
