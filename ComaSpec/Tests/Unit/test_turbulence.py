"""`sigma_v_turb` must be the same for every line of a molecule (issue #48)."""

from __future__ import annotations

import copy
import functools
from dataclasses import replace

import numpy as np
import pytest

from ComaSpec.Core.Nucleus import Nucleus
from ComaSpec.RTSolvers import (
    LocalEscapeProbabilitySolver,
    SphericalDisortSolver,
    SphericalFormalSolver,
    SphericalLambdaSolver,
)
from ComaSpec.RTSolvers.RTSolver import line_states
from ComaSpec.Spectroscopy.GaussianLineProfile import GaussianLineProfile
from ComaSpec.Utils.Constants import c as C_LIGHT
from ComaSpec.Utils.Validation import ValidationError

from .test_rt_solvers import outflow_coma, three_level_molecule


def local_ep(coma, molecule):
    return LocalEscapeProbabilitySolver().solve(coma, molecule).jBar


def spherical_lambda(coma, molecule):
    return SphericalLambdaSolver(n_mu=4, n_mu_nucleus=4, n_freq=4).solve(coma, molecule).jBar


def disort(coma, molecule):
    pytest.importorskip("pydisort")
    return SphericalDisortSolver(n_mu=4, n_mu_nucleus=4, n_freq=4).solve(coma, molecule).jBar


def formal(coma, molecule):
    nu = molecule.transitions[1].nu_ul * (1.0 + np.linspace(-2e-6, 2e-6, 5))
    return SphericalFormalSolver().intensity(
        coma, molecule, molecule.transitions, np.array([3.0e3, 1.0e5]), nu)[0]


SOLVE = [local_ep, spherical_lambda, disort, formal]


def setup(*turbulence):
    molecule = three_level_molecule()
    for line, value in zip(molecule.transitions, turbulence):
        line.line_profile = GaussianLineProfile(sigma_v_turb=value)
    coma = outflow_coma(molecule, ncell=8)
    coma.nucleus = Nucleus(radius=1.6e3, brightness_temperature=180.0)
    return coma, molecule


@pytest.mark.parametrize("solve", SOLVE)
def test_different_turbulence_is_an_error_that_names_the_lines(solve):
    coma, molecule = setup(0.0, 100.0)
    with pytest.raises(ValidationError, match="same sigma_v_turb") as error:
        solve(coma, molecule)
    for line, value in zip(molecule.transitions, ("0.0", "100.0")):
        assert line.name in str(error.value) and f"sigma_v_turb = {value}" in str(error.value)


@pytest.mark.parametrize("solve", SOLVE)
def test_equal_turbulence_is_used(solve):
    still, turbulent = solve(*setup(0.0, 0.0)), solve(*setup(100.0, 100.0))
    assert np.all(np.isfinite(turbulent))
    assert not np.allclose(turbulent, still, rtol=1e-6, atol=0.0)


def test_widths_of_a_replaced_line_state_are_checked_too():
    class Own(LocalEscapeProbabilitySolver):
        factor = 1.5

        def line_state(self, coma, molecule, line):
            state = super().line_state(coma, molecule, line)
            wider = line is molecule.transitions[1]
            return replace(state, sigma_v=state.sigma_v * (self.factor if wider else 1.0))

    coma, molecule = setup(0.0, 0.0)
    with pytest.raises(ValidationError, match="same for all lines"):
        Own().solve(coma, molecule)
    Own.factor = 1.0 + 1e-14                        # round-off is not a difference
    Own().solve(coma, molecule)


def test_line_states_itself_accepts_different_widths():
    coma, molecule = setup(0.0, 100.0)
    sigma = line_states(coma, molecule, molecule.transitions).sigma_v
    assert np.all(sigma[:, 1] > sigma[:, 0])


def test_a_turbulent_line_is_not_cut_off():
    """The formal solver follows the wings to six widths, turbulence included."""

    coma, molecule = setup(300.0, 300.0)
    coma.gas_temperature[:] = 10.0                   # cold: nearly all of the width is turbulence
    line, solver = molecule.transitions[1], SphericalFormalSolver()
    sigma = line_states(coma, molecule, [line]).sigma_v.max()
    assert solver.velocity_reach(coma, molecule) >= np.max(coma.radial_velocity) + 6.0 * sigma
    y = np.linspace(-3.0e3, 3.0e3, 601)
    I, I_end = solver.intensity(coma, molecule, [line], np.array([3.0e3]),
                                line.nu_ul * (1.0 + y / C_LIGHT))
    signal = np.abs(I - I_end)[0]
    jump = np.max(np.abs(np.diff(signal)))
    assert signal[0] == 0.0 and np.any(signal)
    assert jump < 0.1 * np.max(signal)               # a cut line would fall to zero in one step
    # a frequency that only the turbulent wing reaches still selects the line
    far = line.nu_ul * (1.0 + (np.max(coma.radial_velocity) + 5.0 * sigma) / C_LIGHT)
    assert line in solver.select_lines(coma, molecule, np.array([far]))


def test_lines_that_are_not_the_molecules_own_count_for_the_reach():
    coma, molecule = setup(0.0, 0.0)
    coma.gas_temperature[:] = 10.0
    _, turbulent = setup(300.0, 300.0)
    line, own = turbulent.transitions[1], molecule.transitions[1]
    nu = own.nu_ul * (1.0 + np.linspace(-3.0e3, 3.0e3, 301) / C_LIGHT)
    b = np.array([3.0e3])
    given, _ = SphericalFormalSolver().intensity(coma, molecule, [line], b, nu)
    expected, _ = SphericalFormalSolver().intensity(coma, turbulent, [line], b, nu)
    assert np.array_equal(given, expected)

    class Own(SphericalFormalSolver):
        """A reach with the signature of v1.1."""

        def velocity_reach(self, coma, molecule):
            return super().velocity_reach(coma, molecule)

    class Keywords(SphericalFormalSolver):
        def velocity_reach(self, coma, molecule, **options):
            return super().velocity_reach(coma, molecule, **options)

    replaced = SphericalFormalSolver()
    replaced.velocity_reach = lambda coma, molecule: 2.0e3
    thermal = SphericalFormalSolver().intensity(coma, molecule, [own], b, nu)[0]
    wrapped = SphericalFormalSolver()
    original = wrapped.velocity_reach

    @functools.wraps(original)                   # shows the signature of the original
    def reach(coma, molecule):
        return original(coma, molecule)

    wrapped.velocity_reach = reach
    for solver in (Own(), replaced, wrapped):
        for mine in (own, copy.deepcopy(own)):
            assert np.allclose(solver.intensity(coma, molecule, [mine], b, nu)[0], thermal,
                               rtol=1e-6, atol=1e-9 * thermal.max())
        solver.intensity(coma, molecule, [line], b, nu)          # its own reach, no error
    assert np.array_equal(Keywords().intensity(coma, molecule, [line], b, nu)[0], expected)
