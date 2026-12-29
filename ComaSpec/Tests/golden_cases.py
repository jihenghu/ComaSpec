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
from ComaSpec.Instruments.MIROInstrument import MIRO_BEAM_FWHM
from ComaSpec.Populations.NonLTESolver import NonLTESolver
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.ElectronProfile import ElectronProfile
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.Rates import (ElectronCollision, MolecularCollision, RadiativeAbsorption, SolarPumping,
                            SpontaneousEmission, StimulatedEmission, ThermalizingCollision)
from ComaSpec.RTSolvers import (LocalEscapeProbabilitySolver, SphericalFormalSolver,
                                SphericalLambdaSolver)
from ComaSpec.RTSolvers.RTSolver import line_state
from ComaSpec.Spectroscopy import Lamda, Psg
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Utils.Constants import h, k_B
from ComaSpec.Utils.Units import AU

GOLDEN_DIR = Path(__file__).resolve().parent / "data" / "golden"
LEE_SETUP = Path(__file__).resolve().parents[2] / "examples" / "papers" / "Lee2011_67P"

#: Convergence of the non-LTE iteration, far below the comparison tolerance.
ITERATION_TOLERANCE = 1.0e-12
#: Largest accepted difference: relative per entry, or relative to the peak for spectra
#: and, for `PER_LINE`, relative to the peak of each line.
RTOL = 1.0e-10
#: Arrays `(ncell, nline)` compared relative to the peak of each line, because round-off,
#: which depends on the NumPy version and the CPU, is large in their smallest entries: `jBar`
#: falls to 1e-11 of its peak far from the nucleus, and `Λ*` in Local EP depends on `dv/dr`,
#: which is only round-off where the outflow has reached its terminal speed; it also goes
#: through zero where a line becomes inverted.
PER_LINE = frozenset({"state_jBar", "state_lambda_star"})
#: Largest accepted relative difference of a single entry of the `PER_LINE` arrays.
PER_LINE_ENTRY_RTOL = 1.0e-6
#: Arrays that cross or approach zero, compared relative to the peak of each spectrum (last axis).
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


def solve_populations(coma, molecule, rt_solver, collision):
    """Iterate `coma` to convergence; the `state_*` arrays at the solution."""

    solver = NonLTESolver(
        rt_solver=rt_solver, tolerance=ITERATION_TOLERANCE, max_iter=60,
        mechanisms=[SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
                    collision, ElectronCollision(), SolarPumping()])
    solution = solver.solve(coma, molecule).raise_if_not_converged()
    field = solution.radiation_field
    return {"state_jBar": field.jBar,
            "state_lambda_star": field.lambda_star,
            "state_escape_probability": field.escape_probability,
            "state_pair_rates": solver.se_solver.build(coma, molecule, field).pair_rates}


def miro_557(coma, molecule, views):
    """MIRO's 557 GHz line for each ``(distance [m], pointing offset [rad])``: `(nview, nchannel)`."""

    line = molecule.transitions[0]
    window = miro_window("H2_16O", nu_ref=line.nu_ul)
    spectra = [SphericalFormalSolver().solve(
        coma, molecule,
        MIROInstrument(distance=distance, pointing_offset=offset, spectral_windows=window),
        lines=[line]) for distance, offset in views]
    return {"result_ta": np.stack([s.ta for s in spectra]),
            "result_ta_continuum": np.stack([s.ta_continuum for s in spectra])}


# --- cases -----------------------------------------------------------------------


def two_level_water(rt_solver=None):
    """Two-level ortho-H2O (`Water`) in the 3.5 AU coma of Lee et al. (2011).

    With the default H2O-H2O rates of `Water` (constant below 100 K), not those of the
    seven-level cases. LTE without `rt_solver`. MIRO's 557 GHz line from 100 km, beam on
    the nucleus.
    """

    molecule = Water()
    coma = lee2011().build_coma(3.5, molecule, ncell=100)
    state = {} if rt_solver is None else solve_populations(coma, molecule, rt_solver,
                                                           MolecularCollision())
    return {
        **coma_inputs(coma), **line_inputs(molecule.transitions), **state,
        "result_frac": coma.frac,
        "result_T_ex_557": excitation_temperature(coma, molecule.transitions[0]),
        **miro_557(coma, molecule, [(100.0e3, 0.0)]),
    }


def two_level_water_lte():
    return two_level_water()


def two_level_water_local_ep():
    return two_level_water(LocalEscapeProbabilitySolver())


def lee2011_water(r_h, rt_solver, ncell):
    """Seven-level ortho-H2O of Lee et al. (2011) at `r_h` [AU], black nucleus.

    MIRO's 557 GHz line from 10, 100 and 1000 km: first with the beam on the nucleus,
    then with its centre one beam width (FWHM) off the limb.
    """

    setup = lee2011()
    molecule = setup.seven_level_water()
    coma = setup.build_coma(r_h, molecule, ncell=ncell)
    state = solve_populations(coma, molecule, rt_solver, MolecularCollision())
    distances = [10.0e3, 100.0e3, 1000.0e3]
    nadir = [(d, 0.0) for d in distances]
    off_limb = [(d, np.arcsin(setup.R_NUCLEUS / d) + MIRO_BEAM_FWHM) for d in distances]
    return {
        **coma_inputs(coma), **line_inputs(molecule.transitions), **state,
        "result_frac": coma.frac,
        "result_T_ex_557": excitation_temperature(coma, molecule.transitions[0]),
        **miro_557(coma, molecule, nadir + off_limb),
    }


def lee2011_3p5au_local_ep():
    return lee2011_water(3.5, LocalEscapeProbabilitySolver(), ncell=200)


def lee2011_2p5au_local_ep():
    return lee2011_water(2.5, LocalEscapeProbabilitySolver(), ncell=200)


def lee2011_1p3au_local_ep():
    return lee2011_water(1.3, LocalEscapeProbabilitySolver(), ncell=200)


def lee2011_3p5au_spherical():
    return lee2011_water(3.5, SphericalLambdaSolver(), ncell=100)


def atlas_hdo(rt_solver=None):
    """HDO 241.56 GHz in 3I/ATLAS through ALMA Band 6, as in `Integration/test_alma_hdo.py`.

    The best-fit temperature, production rates, outflow and line shift of Salazar Manzano
    et al. (2026), but photodissociation rates of 1.3e-5 (HDO) and 1.042e-5 s^-1 (water) at
    1 AU instead of their active-Sun values. Thermalizing collisions and PSG pumping; no
    radiating nucleus. LTE without `rt_solver`.
    """

    molecule = Lamda.read_molecule("hdo.dat", collision_cross_section=5e-18,
                                   solar_pumping=Psg.read_pumping("hdo.txt"))
    coma = make_coma(
        ncell=100, r_nucleus=2.0e3, r_outer=1.0e9, heliocentric_distance=1.37,
        nlevel=molecule.nlevel, molecule=molecule, production_rate=1.5e27,
        velocity_profile=VelocityProfile(v_terminal=423.5, scale=1e-3),
        temperature_profile=TemperatureProfile(t0=70.4, a=0.0, b=1.0),
        density_profile=DensityProfile(beta=1.3e-5),
        electron_profile=ElectronProfile(x_ne=0.2, k_rec300=3.0e-13),
        background=BackgroundGas(production_rate=1.6e29), initializer=LTEInitializer())
    state = {} if rt_solver is None else solve_populations(coma, molecule, rt_solver,
                                                           ThermalizingCollision())
    nu = 241.561550e9
    window = SpectralWindow(frequency=nu + 244166.0 * np.arange(-12, 13), nu_ref=nu,
                            channel_average=2)
    alma = ALMAInstrument(distance=2.24 * AU, beam=GaussianBeam.from_arcsec(5.94, 4.65, 76.6),
                          spectral_windows=window, flux_recovery=0.62)
    spectrum = SphericalFormalSolver(velocity_offset=80.4).solve(coma, molecule, alma)
    return {
        **coma_inputs(coma), **line_inputs(molecule.transitions), **state,
        "result_frac": coma.frac,
        "result_flux_density": spectrum.flux_density,
    }


def atlas_hdo_lte():
    return atlas_hdo()


def atlas_hdo_local_ep():
    """Local EP with 16 directions instead of the default 48.

    The outflow has its terminal speed, so `dv/dr` is only round-off, and the most radial
    of 48 directions depends on it enough to change the rates by more than `RTOL` from one
    NumPy version or CPU to another. With 16 directions `jBar` differs by up to 9 % of the
    peak of a line from the default, and the spectrum by 1.1e-4 of its peak. The largest
    `jBar` differences are in inverted lines, where `jBar` does not converge with the number
    of directions (issue #39), so the default is not more accurate there.
    """

    return atlas_hdo(LocalEscapeProbabilitySolver(n_mu=16))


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
    state = solve_populations(coma, molecule, rt_solver, MolecularCollision())

    line = molecule.transitions[0]
    miro = MIROInstrument(distance=100.0e3,
                          spectral_windows=miro_window("H2_16O", nu_ref=line.nu_ul))
    spectrum = SphericalFormalSolver().solve(coma, molecule, miro, lines=[line])
    return {
        **coma_inputs(coma), **line_inputs(molecule.transitions),
        **state,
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
    "two_level_water_lte": two_level_water_lte,
    "two_level_water_local_ep": two_level_water_local_ep,
    "lee2011_3p5au_local_ep": lee2011_3p5au_local_ep,
    "lee2011_2p5au_local_ep": lee2011_2p5au_local_ep,
    "lee2011_1p3au_local_ep": lee2011_1p3au_local_ep,
    "lee2011_3p5au_spherical": lee2011_3p5au_spherical,
    "atlas_hdo_lte": atlas_hdo_lte,
    "atlas_hdo_local_ep": atlas_hdo_local_ep,
    "reflecting_nucleus_local_ep": reflecting_nucleus_local_ep,
    "reflecting_nucleus_spherical": reflecting_nucleus_spherical,
    "overlapping_methanol": overlapping_methanol,
}


# --- comparison ------------------------------------------------------------------


def difference(name, value, golden):
    """Largest difference of `value` from `golden`, to be compared with `RTOL`.

    Relative to each entry, or to the peak of each spectrum for `RELATIVE_TO_PEAK`. The
    `PER_LINE` arrays are measured against the peak of each line, and each entry is also
    held to `PER_LINE_ENTRY_RTOL`, scaled here so that its limit is `RTOL` too.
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
    if name in PER_LINE:
        per_line = relative_change(change, np.broadcast_to(scale.max(axis=0), scale.shape))
        per_entry = relative_change(change, scale)
        return max(per_line, per_entry * (RTOL / PER_LINE_ENTRY_RTOL))
    if name in RELATIVE_TO_PEAK:
        scale = np.broadcast_to(scale.max(axis=-1, keepdims=True), scale.shape)
    return relative_change(change, scale)


def relative_change(change, scale):
    """Largest ``change / scale``; a change where `scale` is exactly zero counts as infinite."""

    relative = np.where(change > 0.0, np.inf, 0.0)
    return float(np.divide(change, scale, out=relative, where=scale > 0.0).max())
