"""End to end: HDO 241.56 GHz in 3I/ATLAS through the ALMA Band 6 instrument.

Salazar Manzano et al. (2026) best fit (Extended Data Table 2): T_kin = 70.4 K,
Q(H2O) = 1.6e29 s^-1, Q(HDO) = 1.5e27 s^-1, v_exp = 423.5 m/s, Δv = 80.4 m/s,
x_ne = 0.2, thermalizing collisions with sigma = 5e-14 cm^2, PSG pumping; beam
5.94" x 4.65" at Δ = 2.24 AU, flux recovery 0.62. Their SUBLIME best-fit model
spectrum (`examples/ALMA_3IATLAS/almadata/yinsi_hdob6.txt`) integrates to
122.0 mJy/beam km/s over ±2 km/s.
"""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core import BackgroundGas, make_coma
from ComaSpec.Instruments import ALMAInstrument, GaussianBeam, SpectralWindow
from ComaSpec.Populations.NonLTESolver import NonLTESolver
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.ElectronProfile import ElectronProfile
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.Rates import (ElectronCollision, RadiativeAbsorption, SolarPumping, SpontaneousEmission,
                           StimulatedEmission, ThermalizingCollision)
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, SphericalFormalSolver
from ComaSpec.Spectroscopy import Lamda, Psg
from ComaSpec.Utils.Units import AU

pytestmark = pytest.mark.integration

NU_HDO = 241.561550e9
SUBLIME_AREA = 122.0          # mJy/beam km/s, yinsi_hdob6.txt over |v| < 2 km/s


def band6():
    window = SpectralWindow(frequency=NU_HDO + 244166.0 * np.arange(-12, 13), nu_ref=NU_HDO,
                            channel_average=2, rms=0.021, name="HDO")
    return ALMAInstrument(distance=2.24 * AU, beam=GaussianBeam.from_arcsec(5.94, 4.65, 76.6),
                          spectral_windows=window, flux_recovery=0.62)


def hdo_coma(mechanisms):
    """The coma with solved populations, LTE if `mechanisms` is `None`, and the molecule."""

    hdo = Lamda.read_molecule("hdo.dat", collision_cross_section=5e-18,
                              solar_pumping=Psg.read_pumping("hdo.txt"))
    coma = make_coma(ncell=100, r_nucleus=2.0e3, r_outer=1.0e9, heliocentric_distance=1.37,
                     nlevel=hdo.nlevel, molecule=hdo, production_rate=1.5e27,
                     velocity_profile=VelocityProfile(v_terminal=423.5, scale=1e-3),
                     temperature_profile=TemperatureProfile(t0=70.4, a=0.0, b=1.0),
                     density_profile=DensityProfile(beta=1.3e-5),
                     electron_profile=ElectronProfile(x_ne=0.2, k_rec300=3.0e-13),
                     background=BackgroundGas(production_rate=1.6e29), initializer=LTEInitializer())
    if mechanisms is not None:
        solution = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(), mechanisms=mechanisms,
                                tolerance=1e-6, max_iter=60).solve(coma, hdo)
        assert solution.converged
    return coma, hdo


def hdo_spectrum(mechanisms):
    coma, hdo = hdo_coma(mechanisms)
    return SphericalFormalSolver(velocity_offset=80.4).solve(coma, hdo, band6())


def test_collisions_keep_hdo_in_lte_near_the_nucleus_only():
    # innermost cell: 2e-9 from LTE; with electrons but no collisions with water it is 1e-4
    coma, hdo = hdo_coma([SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
                          ThermalizingCollision(), ElectronCollision(), SolarPumping()])
    lte = ThermalizingCollision.boltzmann(hdo, temperature=coma.gas_temperature)
    order = coma.inner_to_outer_indices()
    departure = np.abs(coma.frac - lte).max(axis=1)[order]
    assert departure[0] < 1e-6 and departure[-1] > 0.1


def test_hdo_non_lte_spectrum_is_close_to_the_paper_model():
    full = [SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
            ThermalizingCollision(), ElectronCollision(), SolarPumping()]
    lte = hdo_spectrum(None).integrated_flux(v_min=-2000, v_max=2000)
    nonlte = hdo_spectrum(full)
    area = nonlte.integrated_flux(v_min=-2000, v_max=2000)
    # Non-LTE is well below LTE at T_kin, and within ~10 % of SUBLIME (steady state vs CVODE,
    # CMB pumping, which SUBLIME leaves out, and the PSG-to-LAMDA mapping account for the rest)
    assert area < 0.85 * lte
    assert 0.95 < area / SUBLIME_AREA < 1.15
    S, v = nonlte.flux_density, nonlte.velocity
    assert np.isclose((S * v).sum() / S.sum(), 80.4, atol=20)
