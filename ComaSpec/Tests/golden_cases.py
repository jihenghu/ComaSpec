"""Golden cases: fixed models whose results must not change when the code is refactored.

Each case is a function without arguments that runs one model and returns its
arrays by name. `make_golden.py` stores them in ``data/golden/<case>.npz`` and
`Integration/test_golden.py` runs the case again and compares. The names say
where a difference arises:

* ``input_*``: the coma and line data the solvers start from;
* ``state_*``: what the solvers compute on the way (`jBar`, rates, ...);
* ``result_*``: populations, excitation temperature and spectra.

A golden result says that the code still gives the same numbers, not that they
are right: that is for the analytic tests. See ``data/golden/README.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ComaSpec.Core import BackgroundGas, Nucleus, make_coma
from ComaSpec.Instruments import (ALMAInstrument, GaussianBeam, MIROInstrument, SpectralWindow,
                                  miro_window)
from ComaSpec.Populations.NonLTESolver import NonLTESolver
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.ElectronProfile import ElectronProfile
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.Rates import (ElectronCollision, MolecularCollision, RadiativeAbsorption, SolarPumping,
                            SpontaneousEmission, StimulatedEmission)
from ComaSpec.RTSolvers import (LocalEscapeProbabilitySolver, SphericalFormalSolver,
                                SphericalLambdaSolver)
from ComaSpec.RTSolvers.RTSolver import line_state
from ComaSpec.Spectroscopy import Lamda
from ComaSpec.Utils.Constants import h, k_B
from ComaSpec.Utils.Units import AU

GOLDEN_DIR = Path(__file__).resolve().parent / "data" / "golden"
LEE_SETUP = Path(__file__).resolve().parents[2] / "examples" / "papers" / "Lee2011_67P"

#: Convergence of the non-LTE iteration, far below the comparison tolerance.
ITERATION_TOLERANCE = 1.0e-12
#: Largest accepted difference: relative per entry, or relative to the peak for spectra
#: and, for `jBar`, relative to the peak of each line.
RTOL = 1.0e-10
#: Largest accepted relative difference of a single `jBar` entry. Far from the nucleus
#: `jBar` falls to 1e-11 of its peak, where round-off depends on the NumPy version and the CPU.
JBAR_ENTRY_RTOL = 1.0e-6
#: Arrays that cross or approach zero, compared relative to their largest entry.
RELATIVE_TO_PEAK = frozenset({"result_ta", "result_flux_density"})


def lee2011():
    """The shared setup of the Lee et al. (2011) notebooks."""

    sys.path.insert(0, str(LEE_SETUP))
    try:
        import lee2011 as module
    finally:
        sys.path.remove(str(LEE_SETUP))
    return module


# --- what a case stores --------------------------------------------------------


def coma_inputs(coma):
    return {"input_xcell": coma.xcell, "input_xbound": coma.xbound, "input_props": coma.props,
            "input_collider_density": coma.collider_density}


def line_inputs(lines):
    return {"input_nu_ul": np.array([line.nu_ul for line in lines]),
            "input_A_ul": np.array([line.A_ul for line in lines])}


def excitation_temperature(coma, line):
    """`T_ex` [K] of one line in every cell."""

    n_lower, n_upper = coma.population[:, line.level_lower], coma.population[:, line.level_upper]
    return h * line.nu_ul / k_B / np.log(n_lower * line.g_upper / (n_upper * line.g_lower))


# --- cases -----------------------------------------------------------------------


def reflecting_nucleus(rt_solver):
    """Seven-level ortho-H2O of Lee et al. (2011) at 3.5 AU over a nucleus of emissivity 0.9.

    In the population solve the nucleus reflects a tenth of what reaches it, coma
    emission included (`ShellRayTracer.surface_incidence`), which the published cases,
    with a black nucleus, never use. The formal solver reflects only the background.
    The low production rate keeps the coma transparent enough for the nucleus to
    matter. The spectrum is MIRO's 557 GHz line from 100 km, beam on the nucleus.
    """

    setup = lee2011()
    molecule = setup.seven_level_water()
    coma = setup.build_coma(3.5, molecule, ncell=100)
    coma.nucleus = Nucleus(radius=setup.R_NUCLEUS, emissivity=0.9,
                           brightness_temperature=setup.CASES[3.5]["T_surf"])
    solver = NonLTESolver(
        rt_solver=rt_solver, tolerance=ITERATION_TOLERANCE, max_iter=60,
        mechanisms=[SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
                    MolecularCollision(), ElectronCollision(), SolarPumping()])
    solution = solver.solve(coma, molecule).raise_if_not_converged()
    field = solution.radiation_field

    line = molecule.transitions[0]
    miro = MIROInstrument(distance=100.0e3,
                          spectral_windows=miro_window("H2_16O", nu_ref=line.nu_ul))
    spectrum = SphericalFormalSolver().solve(coma, molecule, miro, lines=[line])
    return {
        **coma_inputs(coma), **line_inputs(molecule.transitions),
        "state_jBar": field.jBar,
        "state_lambda_star": field.lambda_star,
        "state_escape_probability": field.escape_probability,
        "state_pair_rates": solver.se_solver.build(coma, molecule, field).pair_rates,
        "result_frac": coma.frac,
        "result_T_ex_557": excitation_temperature(coma, line),
        "result_ta": spectrum.ta,
        "result_ta_continuum": spectrum.ta_continuum,
    }


def reflecting_nucleus_local_ep():
    return reflecting_nucleus(LocalEscapeProbabilitySolver())


def reflecting_nucleus_spherical():
    return reflecting_nucleus(SphericalLambdaSolver())


def overlapping_methanol():
    """A-CH3OH near 241.8 GHz in LTE: overlapping lines transferred jointly.

    Two of the three lines in the window are 1 kHz apart, far less than their
    width. The coma is loosely that of 3I/ATLAS (temperature, distances, beam). The
    outflow speed is that of HDO, and the production rate is raised to 1e29 s^-1,
    far above the observed one, to make the pair optically thick, so that adding the
    spectra of the single lines would give a different answer. The populations are LTE.
    """

    molecule = Lamda.read_molecule("a-ch3oh.dat")
    coma = make_coma(
        ncell=100, r_nucleus=2.0e3, r_outer=1.0e9, heliocentric_distance=1.37,
        nlevel=molecule.nlevel, molecule=molecule, production_rate=1.0e29,
        velocity_profile=VelocityProfile(v_terminal=423.5, scale=1e-3),
        temperature_profile=TemperatureProfile(t0=70.4, a=0.0, b=1.0),
        density_profile=DensityProfile(beta=1.3e-5),
        electron_profile=ElectronProfile(x_ne=0.2, k_rec300=3.0e-13),
        background=BackgroundGas(production_rate=1.6e29), initializer=LTEInitializer())
    centre = 241.80e9
    window = SpectralWindow(frequency=centre + 244166.0 * np.arange(-60, 61), nu_ref=centre,
                            channel_average=2)
    alma = ALMAInstrument(distance=2.24 * AU, beam=GaussianBeam.from_arcsec(5.94, 4.65, 76.6),
                          spectral_windows=window)
    lines = [line for line in molecule.transitions
             if window.frequency.min() < line.nu_ul < window.frequency.max()]
    spectrum = SphericalFormalSolver().solve(coma, molecule, alma, lines=lines)
    states = [line_state(coma, molecule, line) for line in lines]
    return {
        **coma_inputs(coma), **line_inputs(lines),
        "state_K": np.stack([s.K for s in states], axis=-1),
        "state_E": np.stack([s.E for s in states], axis=-1),
        "result_flux_density": spectrum.flux_density,
    }


CASES = {
    "reflecting_nucleus_local_ep": reflecting_nucleus_local_ep,
    "reflecting_nucleus_spherical": reflecting_nucleus_spherical,
    "overlapping_methanol": overlapping_methanol,
}


# --- comparison ------------------------------------------------------------------


def difference(name, value, golden):
    """Largest difference of `value` from `golden`, to be compared with `RTOL`.

    Relative to each entry, or to the peak for `RELATIVE_TO_PEAK`. `state_jBar`
    `(ncell, nline)` is measured against the peak of each line, and each entry is
    also held to `JBAR_ENTRY_RTOL`, scaled here so that its limit is `RTOL` too.
    """

    value, golden = np.asarray(value), np.asarray(golden)
    if value.shape != golden.shape:
        raise AssertionError(f"{name}: shape {value.shape}, golden {golden.shape}")
    if value.dtype != golden.dtype:
        raise AssertionError(f"{name}: dtype {value.dtype}, golden {golden.dtype}")
    if not (np.all(np.isfinite(value)) and np.all(np.isfinite(golden))):
        raise AssertionError(f"{name}: non-finite values")
    change = np.abs(value - golden)
    if not change.any():
        return 0.0
    scale = np.abs(golden)
    if name == "state_jBar":
        per_line = relative_change(change, np.broadcast_to(scale.max(axis=0), scale.shape))
        per_entry = relative_change(change, scale)
        return max(per_line, per_entry * (RTOL / JBAR_ENTRY_RTOL))
    if name in RELATIVE_TO_PEAK:
        scale = np.full_like(scale, scale.max())
    return relative_change(change, scale)


def relative_change(change, scale):
    """Largest ``change / scale``; a change where `scale` is exactly zero counts as infinite."""

    relative = np.where(change > 0.0, np.inf, 0.0)
    return float(np.divide(change, scale, out=relative, where=scale > 0.0).max())
