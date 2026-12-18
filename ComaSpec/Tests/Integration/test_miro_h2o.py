"""End to end: ortho-H2O 557 GHz in 67P through MIRO, against Lee et al. (2011).

Lee et al. (2011, Icarus 215, 721), Figs. 7 and 8: the total antenna temperature
of 1_10-1_01 for an observer 10 to 10^5 km from the nucleus and for beams on the
nucleus and off its limb. The comae are those of `examples/papers/Lee2011_67P`,
on a coarser grid, with the ortho share of the water set to 3/4.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from ComaSpec.Instruments import MIROInstrument, miro_window
from ComaSpec.Instruments.MIROInstrument import MIRO_BEAM_FWHM
from ComaSpec.Populations.NonLTESolver import NonLTESolver
from ComaSpec.Rates import (ElectronCollision, MolecularCollision, RadiativeAbsorption, SolarPumping,
                            SpontaneousEmission, StimulatedEmission)
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, SphericalFormalSolver
from ComaSpec.RTSolvers.RTSolver import line_state
from ComaSpec.RTSolvers.ShellRays import ShellRayTracer, SortedGrid

pytestmark = pytest.mark.integration

LEE_SETUP = Path(__file__).resolve().parents[3] / "examples" / "papers" / "Lee2011_67P"
KM = 1.0e3


def lee2011():
    """The shared setup of the Lee et al. (2011) notebooks."""

    sys.path.insert(0, str(LEE_SETUP))
    try:
        import lee2011 as module
    finally:
        sys.path.remove(str(LEE_SETUP))
    return module


@lru_cache(maxsize=None)
def water():
    return lee2011().seven_level_water()


@lru_cache(maxsize=None)
def coma_at(r_h):
    """The converged coma at `r_h` [AU]."""

    setup = lee2011()
    ncell, setup.NCELL = setup.NCELL, 60
    try:
        coma = setup.build_coma(r_h, water(), ortho_para_ratio=3.0)
    finally:
        setup.NCELL = ncell
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(), tolerance=1e-4, max_iter=200,
                          mechanisms=[SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
                                      MolecularCollision(), ElectronCollision(), SolarPumping()])
    assert solver.solve(coma, water()).converged
    return coma


@lru_cache(maxsize=None)
def profile(r_h, distance, offset=0.0):
    """``(velocity, total antenna temperature, continuum level)`` within ±2 km/s."""

    line = water().transitions[0]
    window = miro_window("H2_16O", nu_ref=line.nu_ul)
    half = 2.0e3 / 2.998e8 * line.nu_ul
    window = window.subwindow(line.nu_ul - half, line.nu_ul + half)
    miro = MIROInstrument(distance=distance, pointing_offset=offset, spectral_windows=window)
    spectrum = SphericalFormalSolver(n_ray=16).solve(coma_at(r_h), water(), miro, lines=[line])
    assert spectrum.ta.shape == window.frequency.shape
    return spectrum.velocity, spectrum.ta + spectrum.ta_continuum, spectrum.ta_continuum.mean()


@pytest.mark.parametrize("r_h, distance, level", [
    (3.5, 10 * KM, 153), (2.5, 10 * KM, 188), (1.3, 10 * KM, 281),
    (3.5, 1000 * KM, 124), (2.5, 1000 * KM, 153), (1.3, 1000 * KM, 228)])
def test_continuum_of_figure_7(r_h, distance, level):
    assert profile(r_h, distance)[2] == pytest.approx(level, rel=0.01)


def test_saturated_absorption_at_10_km():
    v, T, continuum = profile(2.5, 10 * KM)
    assert T.min() == pytest.approx(26.0, abs=3.0)                  # T_ex = 38 K through Eq. (8)
    assert -900 < v[np.argmin(T)] < -500
    assert np.isclose(T[0], continuum, rtol=1e-3) and np.isclose(T[-1], continuum, rtol=1e-3)


def test_optical_depth_at_10_km_and_3_5_au():
    coma, molecule = coma_at(3.5), water()
    order = coma.inner_to_outer_indices()
    grid = SortedGrid(coma, order)
    state = line_state(coma, molecule, molecule.transitions[0], background_temperature=2.725)
    rays = ShellRayTracer.observer_rays(grid, np.array([0.0]), 10 * KM)
    path, shell = ShellRayTracer(n_sub=4).profile_path(grid, state.sigma_v[order], rays,
                                                       np.linspace(0.0, 1000.0, 201)[None, :])
    tau = (state.K[order][shell][..., None] * path).sum(axis=1).max()
    assert tau == pytest.approx(1.1, rel=0.25)                      # 1.3 here; 1.7 if all water is ortho


@pytest.mark.parametrize("r_h, peak", [(3.5, 16), (2.5, 49), (1.3, 74)])
def test_emission_peak_is_highest_at_3000_km(r_h, peak):
    height = {d: profile(r_h, d * KM)[1].max() - profile(r_h, d * KM)[2] for d in (1000, 3000, 10000)}
    assert max(height, key=height.get) == 3000
    assert height[3000] == pytest.approx(peak, rel=0.15)            # read from Fig. 7
    v, T, _ = profile(r_h, 3000 * KM)
    assert v[np.argmax(T)] > 0


@pytest.mark.parametrize("r_h, tangential_peak", [(3.5, 93), (2.5, 152), (1.3, 228)])
def test_emission_grows_relative_to_the_continuum_off_the_limb(r_h, tangential_peak):
    limb = np.arcsin(1.7 * KM / (100 * KM))
    views = [profile(r_h, 100 * KM, limb + k * MIRO_BEAM_FWHM) for k in (0.0, 0.5, 1.0)]
    height = [T.max() - continuum for _, T, continuum in views]
    assert height[0] < height[1] < height[2]
    assert views[0][1].max() == pytest.approx(tangential_peak, rel=0.05)      # read from Fig. 8
    assert views[0][2] == pytest.approx(0.5 * profile(r_h, 10 * KM)[2], rel=0.03)
