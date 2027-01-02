"""The array backend, the rules every kernel follows, and the first kernels."""

from __future__ import annotations

import ast
import copy
import dataclasses
import pickle
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ComaSpec.Core import make_coma
from ComaSpec.Kernels import Equilibrium, LineOptics, Radiation, Rates
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Rates import ElectronCollision, MolecularCollision, SpontaneousEmission
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, SphericalLambdaSolver
from ComaSpec.RTSolvers.RTSolver import line_state, line_states, planck
from ComaSpec.Spectroscopy import LineTable
from ComaSpec.Spectroscopy.Lamda import Lamda
from ComaSpec.Utils.Backend import NAMES, NUMPY, Backend
from ComaSpec.Utils.Constants import h, k_B
from ComaSpec.Utils.Validation import ValidationError

KERNELS = Path(Radiation.__file__).parent
ARRAY_LIBRARIES = {"numpy", "scipy", "jax", "cupy", "torch"}


# --- backend ---------------------------------------------------------------------


def test_numpy_backend_provides_every_name():
    assert all(getattr(NUMPY, name) is not None for name in NAMES)
    assert NUMPY.exp is np.exp and NUMPY.solve is np.linalg.solve
    assert repr(NUMPY) == "Backend('numpy')"


def test_backend_is_complete_and_read_only():
    functions = {name: getattr(NUMPY, name) for name in NAMES}
    with pytest.raises(ValueError, match="missing .*'exp'"):
        Backend("partial", {k: v for k, v in functions.items() if k != "exp"})
    with pytest.raises(ValueError, match="unknown .*'sinh'"):
        Backend("larger", {**functions, "sinh": np.sinh})
    with pytest.raises(AttributeError, match="not a backend function"):
        NUMPY.sinh
    with pytest.raises(AttributeError, match="read-only"):
        NUMPY.exp = np.sinh


def test_backend_is_copied_and_pickled_by_reference():
    assert copy.deepcopy({"xp": NUMPY})["xp"] is NUMPY
    assert pickle.loads(pickle.dumps(NUMPY)) is NUMPY


def test_importing_comaspec_loads_no_other_array_library():
    code = ("import sys, ComaSpec.Populations, ComaSpec.RTSolvers, ComaSpec.Instruments; "
            "print([m for m in ('jax', 'cupy', 'torch') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=Path(__file__).resolve().parents[3])
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize("package", sorted(
    path.parent.name for path in KERNELS.parent.glob("*/__init__.py") if path.parent.name != "Tests"))
def test_each_package_can_be_imported_first(package):
    # in a new process: an import cycle shows only when nothing else was imported before
    subprocess.run([sys.executable, "-c", f"import ComaSpec.{package}"], check=True,
                   cwd=Path(__file__).resolve().parents[3])


# --- rules for the source of a kernel ----------------------------------------------


def violations(source):
    """What the source of a kernel module does against the rules in `Utils/Backend.py`."""

    found = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Raise, ast.Assert)):
            found.append(f"line {node.lineno}: raises")
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            written = [t for target in targets for t in ast.walk(target)]
            if isinstance(node, ast.AugAssign) or any(isinstance(t, ast.Subscript) for t in written):
                found.append(f"line {node.lineno}: writes in place")
        elif isinstance(node, ast.keyword) and node.arg == "out":
            found.append(f"line {node.value.lineno}: writes in place")
        elif isinstance(node, ast.Import):
            names = {alias.name.split(".")[0] for alias in node.names}
            if names & ARRAY_LIBRARIES:
                found.append(f"line {node.lineno}: imports an array library")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in ARRAY_LIBRARIES:
                found.append(f"line {node.lineno}: imports an array library")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = node.args
            if not args.args or args.args[-1].arg != "xp" or args.defaults or args.kwonlyargs:
                found.append(f"line {node.lineno}: {node.name} must take xp last, without defaults")
    return found


@pytest.mark.parametrize("path", sorted(KERNELS.glob("*.py")), ids=lambda path: path.stem)
def test_kernels_follow_the_rules(path):
    assert violations(path.read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("body, problem", [
    ("def f(a, xp):\n    a[0] = 1.0\n    return a", "writes in place"),
    ("def f(a, xp):\n    a += 1.0\n    return a", "writes in place"),
    ("def f(a, xp):\n    a[0], b = 1.0, 2.0\n    return b", "writes in place"),
    ("def f(a, xp):\n    return xp.exp(a, out=a)", "writes in place"),
    ("def f(a, xp):\n    raise ValueError", "raises"),
    ("def f(a, xp):\n    assert a\n    return a", "raises"),
    ("import numpy as np", "imports an array library"),
    ("from scipy.special import erf", "imports an array library"),
    ("def f(a):\n    return a", "must take xp last"),
    ("def f(a, xp=None):\n    return a", "must take xp last"),
])
def test_the_rule_check_finds_violations(body, problem):
    assert any(problem in line for line in violations(body))


# --- kernels -----------------------------------------------------------------------


def test_source_function_is_zero_where_it_is_not_defined():
    K = np.array([2.0, 0.0, 4.0, -1.0])
    E = np.array([6.0, 1.0, 1.0, 1.0])
    with np.errstate(all="raise"):
        S, defined = Radiation.source_function(K, E, np.array([False, False, True, False]), NUMPY)
    assert S.tolist() == [3.0, 0.0, 0.0, 0.0]
    assert defined.tolist() == [True, False, False, False]


def test_escape_kernels_and_planck_form_no_invalid_values():
    tau = np.array([0.0, 1.0e-300, 1.0e-4, 1.0e-2, 1.0, 1.0e3])
    with np.errstate(all="raise", under="ignore"):
        beta, trapped = Radiation.escape_beta(tau, NUMPY), Radiation.trapped_per_tau(tau, NUMPY)
        B = Radiation.planck(5.57e11, np.array([0.0, 1.0e-3, 50.0]), NUMPY)
        # h nu / k_B T = 599 and 601, either side of the cut
        edge = Radiation.planck(5.57e11, h * 5.57e11 / k_B / np.array([599.0, 601.0]), NUMPY)
    assert beta[0] == 1.0 and trapped[0] == 0.5
    assert np.allclose(1.0 - beta, trapped * tau, rtol=1.0e-12, atol=1.0e-15)
    assert B[0] == 0.0 and B[1] == 0.0 and B[2] > 0.0
    assert 0.0 < edge[0] < 1.0e-260 and edge[1] == 0.0


def test_the_public_planck_keeps_scalars():
    assert type(planck(5.57e11, 50.0)) is np.float64
    assert planck(5.57e11, np.array([50.0])).shape == (1,)


def test_planck_keeps_a_nan_frequency_and_is_silent_for_an_infinite_temperature():
    B = Radiation.planck(np.array([np.nan, 5.57e11]), np.array([50.0, 50.0]), NUMPY)
    assert np.isnan(B[0]) and B[1] > 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert planck(5.57e11, np.inf) == np.inf


@pytest.mark.parametrize("T, valid", [(50.0, True), (0.0, False), (-1.0, False),
                                      (np.nan, False), (np.inf, False)])
def test_detailed_balance_flags_the_temperature_and_the_object_raises(T, valid):
    temperature = np.array([20.0, T])
    with np.errstate(all="raise"):
        k_lu, flag = Rates.detailed_balance(2.0, 3.0, 20.0 * k_B, temperature, NUMPY)
    assert flag.tolist() == [True, valid]   # one value per temperature, not one for all
    assert k_lu[0] == pytest.approx(6.0 * np.exp(-1.0), rel=1.0e-14)
    line = SimpleNamespace(g_upper=3.0, g_lower=1.0, E_upper=20.0 * k_B, E_lower=0.0)
    mechanism = SpontaneousEmission()
    if valid:
        result = mechanism.detailed_balance(2.0, line=line, temperature=temperature)
        assert np.array_equal(result, k_lu)
    else:
        with pytest.raises(ValidationError, match="SpontaneousEmission: collider temperature must "
                                                  "be finite and positive"):
            mechanism.detailed_balance(2.0, line=line, temperature=temperature)


@pytest.mark.parametrize("delta_E", [2.0e-20, -2.0e-19])
def test_an_invalid_temperature_raises_only_the_validation_error(delta_E):
    # at 1 K these exponentials would underflow and overflow
    line = SimpleNamespace(g_upper=3.0, g_lower=1.0, E_upper=delta_E, E_lower=0.0)
    with np.errstate(all="raise"), pytest.raises(ValidationError, match="collider temperature"):
        SpontaneousEmission().detailed_balance(2.0, line=line, temperature=np.array([200.0, 0.0]))


# --- many lines at once ------------------------------------------------------------


@pytest.fixture(scope="module")
def hdo():
    molecule = Lamda.read_molecule("hdo.dat", collision_cross_section=5.0e-18)
    coma = make_coma(ncell=6, r_nucleus=2.0e3, r_outer=1.0e8, heliocentric_distance=1.4,
                     nlevel=molecule.nlevel, molecule=molecule, production_rate=1.0e27,
                     initializer=LTEInitializer())
    return coma, molecule


def test_add_at_adds_lines_that_share_a_pair_of_levels():
    values = np.array([[1.0, 2.0, 4.0], [10.0, 20.0, 40.0]])
    assert NUMPY.add_at(values, np.array([1, 3, 1]), 4).tolist() == [[0, 5, 0, 2], [0, 50, 0, 20]]
    P = Rates.pair_matrix(values, np.array([0, 1, 0]), np.array([1, 0, 1]), 2, NUMPY)
    assert P.tolist() == [[[0, 5], [2, 0]], [[0, 50], [20, 0]]]


def test_line_table_has_the_constants_of_the_lines(hdo):
    lines = hdo[1].transitions
    table = LineTable.from_lines(lines)
    for name in LineTable.__dataclass_fields__:
        assert getattr(table, name).tolist() == [getattr(line, name) for line in lines]


def test_line_states_are_the_states_of_the_single_lines(hdo):
    coma, molecule = hdo
    states = line_states(coma, molecule, molecule.transitions)
    assert states.K.shape == (coma.ncell, molecule.ntransition)
    for t, line in enumerate(molecule.transitions):
        single = line_state(coma, molecule, line)
        for name in ("K", "E", "sigma_v", "inverted"):
            assert np.array_equal(getattr(states, name)[:, t], getattr(single, name))
        assert states.J_ext[t] == single.J_ext


def test_line_states_take_the_turbulence_of_each_line():
    T = np.array([10.0, 40.0])
    lines = [SimpleNamespace(nu_ul=5.0e11, A_ul=1.0, B_ul=1.0, B_lu=1.0, g_lower=1.0, g_upper=1.0,
                             E_lower=0.0, E_upper=1.0, sigma_ul=0.0, level_lower=0, level_upper=1,
                             line_profile=SimpleNamespace(sigma_v_turb=turbulence))
             for turbulence in (None, 50.0)]
    coma = SimpleNamespace(ncell=2, nlevel=2, population=np.ones((2, 2)), gas_temperature=T)
    sigma = line_states(coma, SimpleNamespace(mass=3.0e-26), lines).sigma_v
    thermal = k_B * T / 3.0e-26
    expected = np.sqrt(np.stack([thermal, thermal + 50.0**2], axis=-1))
    assert np.allclose(sigma, expected, rtol=1.0e-15)


def test_an_inverted_line_has_no_opacity_but_emits():
    K, E, inverted = LineOptics.opacity_and_emission(
        np.array([[1.0, 1.0]]), np.array([[0.5, 2.0]]), 1.0, 1.0, 1.0, NUMPY)
    assert inverted.tolist() == [[False, True]]
    assert K[0, 0] > 0.0 and K[0, 1] == 0.0 and np.all(E > 0.0)


@pytest.mark.parametrize("cls", [ElectronCollision, MolecularCollision])
def test_a_mechanism_that_replaces_the_coefficient_of_one_line_is_used(cls, hdo):
    class Doubled(cls):
        def deexcitation_coefficient(self, molecule, line, *, temperature):
            return 2.0 * super().deexcitation_coefficient(molecule, line, temperature=temperature)

    coma, molecule = hdo
    molecule = copy.deepcopy(molecule)
    for line in molecule.transitions:               # HDO itself has no rates with H2O
        line.sigma_ul = 1.0e-19
    rates = [m.evaluate(coma=coma, molecule=molecule, radiation_field=None)
             for m in (cls(), Doubled())]
    assert rates[0].any() and np.allclose(rates[1], 2.0 * rates[0], rtol=1.0e-14)


def test_boltzmann_is_finite_in_a_cold_cell_and_ignores_the_energy_zero():
    T, g, E = np.array([1.0e-3, 50.0]), np.array([1.0, 3.0]), np.array([0.0, 20.0 * k_B])
    with np.errstate(all="raise", under="ignore"):
        x = Rates.boltzmann(T, g, E, NUMPY)
        shifted = Rates.boltzmann(T, g, E + 1.0e-20, NUMPY)
    assert x[0].tolist() == [1.0, 0.0]
    assert np.allclose(x, shifted, rtol=1.0e-12)
    assert np.allclose(x.sum(axis=1), 1.0, rtol=1.0e-15)


def test_clean_populations_flags_the_cell_and_keeps_empty_cells_at_zero():
    n = np.array([[11.0, -1.0e-12], [11.0, -1.0], [0.0, 0.0]])
    with np.errstate(all="raise"):
        cleaned, valid = Equilibrium.clean_populations(
            n, np.array([10.0, 10.0, 0.0]), 1.0e-10, NUMPY)
    assert valid.tolist() == [True, False, True]
    assert cleaned[0].tolist() == [10.0, 0.0] and cleaned[2].tolist() == [0.0, 0.0]


def test_clean_populations_flags_a_cell_with_nothing_left_to_normalize():
    _, valid = Equilibrium.clean_populations(
        np.array([[-1.0e-12, 0.0]]), np.array([1.0]), 1.0e-10, NUMPY)
    assert valid.tolist() == [False]


def test_a_replaced_method_of_an_instance_is_used(hdo):
    coma, molecule = hdo
    mechanism = MolecularCollision()
    mechanism.deexcitation_coefficient = (
        lambda molecule, line, *, temperature: np.full(temperature.shape, 1.0e-15))
    rates = mechanism.evaluate(coma=coma, molecule=molecule, radiation_field=None)
    line = molecule.transitions[0]
    assert np.allclose(rates[:, line.level_upper, line.level_lower],
                       1.0e-15 * coma.collider("H2O"), rtol=1.0e-14)


@pytest.mark.parametrize("cls, density", [
    (MolecularCollision, lambda coma: coma.collider("H2O")),
    (ElectronCollision, lambda coma: coma.electron_density)])
def test_a_mechanism_that_brings_its_own_tables_is_used(cls, density, hdo):
    class OwnTable(cls):
        def collision_dataset(self, molecule, line, *, partner):
            return SimpleNamespace(deexcitation_rate=lambda T: np.full(T.shape, 1.0e-15))

    coma, molecule = hdo
    rates = OwnTable().evaluate(coma=coma, molecule=molecule, radiation_field=None)
    line = molecule.transitions[0]
    assert np.allclose(rates[:, line.level_upper, line.level_lower],
                       1.0e-15 * density(coma), rtol=1.0e-14, atol=0.0)


@pytest.mark.parametrize("cls", [LocalEscapeProbabilitySolver, SphericalLambdaSolver])
def test_a_solver_that_replaces_the_state_of_one_line_is_used(cls, hdo):
    def double(states):
        return dataclasses.replace(states, K=2.0 * states.K, E=2.0 * states.E)

    class OneLine(cls):
        def line_state(self, coma, molecule, line):
            return double(super().line_state(coma, molecule, line))

    class AllLines(cls):
        def line_states(self, coma, molecule):
            return double(super().line_states(coma, molecule))

    plain, one, every = (solver().solve(*hdo).jBar for solver in (cls, OneLine, AllLines))
    assert np.array_equal(one, every) and not np.array_equal(one, plain)


def test_a_level_out_of_range_raises_instead_of_filling_a_wrong_pair(hdo):
    coma, molecule = hdo
    lines = dataclasses.replace(LineTable.from_lines(molecule.transitions),
                                level_upper=np.full(molecule.ntransition, molecule.nlevel))
    with pytest.raises(ValidationError, match="has a level outside"):
        SpontaneousEmission().upward(np.ones((coma.ncell, molecule.ntransition)), lines, molecule)


def test_line_state_names_what_is_missing(hdo):
    coma, molecule = hdo
    with pytest.raises(ValidationError, match="line is required"):
        line_state(coma, molecule, None)
    with pytest.raises(ValidationError, match="coma is required"):
        line_state(None, molecule, molecule.transitions[0])
    with pytest.raises(ValidationError, match="line is missing required field.*A_ul"):
        line_state(coma, molecule, SimpleNamespace(nu_ul=1.0))


def test_the_field_of_a_single_cell_can_be_written():
    molecule = Lamda.read_molecule("hdo.dat")
    coma = make_coma(ncell=1, r_nucleus=2.0e3, r_outer=1.0e8, heliocentric_distance=1.4,
                     nlevel=molecule.nlevel, molecule=molecule, production_rate=1.0e27,
                     initializer=LTEInitializer())
    assert LocalEscapeProbabilitySolver().solve(coma, molecule).jBar_external.flags.writeable


def rates_of(cls, hdo):
    coma, molecule = hdo
    return cls().evaluate(coma=coma, molecule=molecule, radiation_field=None)


def test_a_replaced_born_dipole_coefficient_gets_one_line(hdo):
    chosen = hdo[1].transitions[3]

    class OneLineDoubled(ElectronCollision):
        def born_dipole_coefficient(self, line, *, temperature):
            k_ul = super().born_dipole_coefficient(line, temperature=temperature)
            return 2.0 * k_ul if line is chosen else k_ul

    ratio = np.ones((hdo[1].nlevel, hdo[1].nlevel))
    ratio[chosen.level_lower, chosen.level_upper] = 2.0
    ratio[chosen.level_upper, chosen.level_lower] = 2.0
    assert np.allclose(rates_of(OneLineDoubled, hdo),
                       ratio * rates_of(ElectronCollision, hdo), rtol=1.0e-14)


def test_a_replaced_detailed_balance_gets_one_line(hdo):
    chosen = hdo[1].transitions[3]

    class NoExcitation(ElectronCollision):
        def detailed_balance(self, rate_ul, *, line, temperature):
            k_lu = super().detailed_balance(rate_ul, line=line, temperature=temperature)
            return 0.0 * k_lu if line.name == chosen.name else k_lu

    expected = rates_of(ElectronCollision, hdo)
    assert np.all(expected[:, chosen.level_lower, chosen.level_upper] > 0.0)
    expected[:, chosen.level_lower, chosen.level_upper] = 0.0
    assert np.allclose(rates_of(NoExcitation, hdo), expected, rtol=1.0e-14)


def test_a_built_in_mechanism_with_a_replaced_add_pair_raises(hdo):
    class Doubled(SpontaneousEmission):
        def add_pair(self, rates, line, *, rate_lu=0.0, rate_ul=0.0):
            return super().add_pair(rates, line, rate_lu=2.0 * rate_lu, rate_ul=2.0 * rate_ul)

    with pytest.raises(ValidationError, match="Doubled: add_pair is replaced but not used"):
        rates_of(Doubled, hdo)


def test_a_line_state_with_another_incident_field_in_each_cell_raises(hdo):
    coma, molecule = hdo

    class PerCell(LocalEscapeProbabilitySolver):
        def line_state(self, coma, molecule, line):
            state = super().line_state(coma, molecule, line)
            return dataclasses.replace(state, J_ext=np.full(coma.ncell, state.J_ext))

    with pytest.raises(ValidationError, match="PerCell: line_state must return one number"):
        PerCell().solve(coma, molecule)


def test_a_replaced_nucleus_correction_is_called_with_coma_and_molecule(hdo):
    class Shifted(LocalEscapeProbabilitySolver):
        def nucleus_correction(self, coma, molecule):
            return np.full((coma.ncell, molecule.ntransition), 1.0e-15)

    plain, shifted = (cls().solve(*hdo).jBar for cls in (LocalEscapeProbabilitySolver, Shifted))
    assert np.allclose(shifted, plain + 1.0e-15, rtol=1.0e-12, atol=0.0)


def test_disort_uses_a_replaced_line_state(hdo):
    pytest.importorskip("pydisort")
    from ComaSpec.RTSolvers import SphericalDisortSolver

    class Doubled(SphericalDisortSolver):
        def line_state(self, coma, molecule, line):
            state = super().line_state(coma, molecule, line)
            return dataclasses.replace(state, K=2.0 * state.K, E=2.0 * state.E)

    assert not np.allclose(Doubled().solve(*hdo).jBar, SphericalDisortSolver().solve(*hdo).jBar,
                           rtol=1.0e-6, atol=0.0)


def test_rates_without_lines_are_floating_point_zeros():
    none = np.zeros(0, dtype=int)
    P = Rates.pair_matrix(np.zeros((2, 0)), none, none, 3, NUMPY)
    assert P.dtype == np.float64 and P.shape == (2, 3, 3) and not np.any(P)
