"""Tests for the observer rays, the shared transfer kernel and `SphericalFormalSolver`."""

from __future__ import annotations

import sys
from decimal import Decimal, localcontext

import numpy as np
import pytest

from ComaSpec.Core import BackgroundGas, Coma, Molecule, Nucleus, make_coma
from ComaSpec.Instruments import ALMAInstrument, GaussianBeam, SpectralWindow
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.TemperatureProfile import TemperatureProfile
from ComaSpec.Profiles.VelocityProfile import VelocityProfile
from ComaSpec.RTSolvers import FormalRTSolver, SphericalFormalSolver
from ComaSpec.RTSolvers.RTSolver import line_state, planck
from ComaSpec.RTSolvers.ShellRays import NucleusBoundary, ShellRayTracer, SortedGrid
from ComaSpec.RTSolvers.SphericalFormalSolver import crossed_shells
from ComaSpec.Spectroscopy import EnergyLevel, Lamda, MolecularLine
from ComaSpec.Utils.Backend import NUMPY
from ComaSpec.Utils.Constants import c, h, k_B
from ComaSpec.Utils.Units import AU
from ComaSpec.Utils.Validation import ValidationError

formal_module = sys.modules[SphericalFormalSolver.__module__]

NU_HDO = 241.561550e9
V = 423.5
DELTA = 2.24 * AU


def coma_for(molecule, *, q=1.5e27, ncell=120, r_nucleus=2.0e3, r_outer=1.0e9, T=70.4,
             v=V, beta=0.0, nucleus=None, background=True):
    return make_coma(ncell=ncell, r_nucleus=r_nucleus, r_outer=r_outer, heliocentric_distance=1.37,
                     nlevel=molecule.nlevel, molecule=molecule, production_rate=q,
                     velocity_profile=VelocityProfile(v_terminal=v, scale=1e-3),
                     temperature_profile=TemperatureProfile(t0=T, a=0.0, b=1.0),
                     density_profile=DensityProfile(beta=beta), nucleus=nucleus,
                     background=BackgroundGas(production_rate=1.6e29) if background else None,
                     initializer=LTEInitializer())


def alma(nu0=NU_HDO, half_width=3.0e6, beam=5.26):
    window = SpectralWindow(frequency=np.arange(nu0 - half_width, nu0 + half_width, 244140.625),
                            nu_ref=nu0, channel_average=2, name="w")
    return ALMAInstrument(distance=DELTA, beam=GaussianBeam.from_arcsec(beam),
                          spectral_windows=window, flux_recovery=1.0)


def hdo():
    return Lamda.read_molecule("hdo.dat")


# --- observer rays -------------------------------------------------------------------

def test_observer_rays_chords_and_nucleus():
    coma = coma_for(hdo(), ncell=40, r_nucleus=5.0e3, r_outer=1.0e7)
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    b = np.array([0.0, 2.0e3, 5.0e4, 9.0e6])
    rays = ShellRayTracer.observer_rays(grid, b)
    R, R_N = 1.0e7, 5.0e3
    expected = np.where(b < R_N, np.sqrt(R**2 - b**2) - np.sqrt(np.maximum(R_N**2 - b**2, 0)),
                        2 * np.sqrt(R**2 - b**2))
    assert np.allclose(rays["s_end"], expected) and list(rays["hits"]) == [True, True, False, False]
    # the profile path integrates to the chord length over velocity
    sigma = np.full(coma.ncell, 200.0)
    y = np.linspace(-3000.0, 3000.0, 6001)
    D, _ = ShellRayTracer(n_sub=3).profile_path(grid, sigma, rays, np.broadcast_to(y, (4, y.size)))
    assert np.allclose(D.sum(axis=(1, 2)) * (y[1] - y[0]), expected, rtol=1e-6)
    with pytest.raises(ValidationError):
        ShellRayTracer.observer_rays(grid, np.array([R]))


def test_gas_near_the_observer_approaches_it():
    coma = coma_for(hdo(), ncell=40, r_outer=1.0e7)
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    rays = ShellRayTracer.observer_rays(grid, np.array([1.0e4]))
    y = np.array([[+V, -V]])                      # blue-shifted, red-shifted
    D, _ = ShellRayTracer(n_sub=3).profile_path(grid, np.full(coma.ncell, 50.0), rays, y)
    near, far = D[0, :5], D[0, -5:]               # first pieces: observer side
    assert near[:, 0].sum() > 0 and near[:, 1].sum() == pytest.approx(0, abs=1e-30)
    assert far[:, 1].sum() > 0 and far[:, 0].sum() == pytest.approx(0, abs=1e-30)


# --- transfer kernel -----------------------------------------------------------------

def test_transfer_matches_a_uniform_slab():
    dtau = np.full((1, 50, 1), 0.06)              # tau = 3 in 50 pieces
    S, I_end = 2.0, 0.5
    I, _, transmitted = ShellRayTracer.transfer(dtau, S * dtau, I_end)
    assert np.isclose(I[0, 0], I_end * np.exp(-3.0) + S * (1 - np.exp(-3.0)), rtol=1e-12)
    assert np.isclose(transmitted[0, 0], np.exp(-3.0))


def test_static_uniform_sphere_through_the_centre():
    molecule = hdo()
    coma = coma_for(molecule, ncell=30, r_nucleus=1.0, r_outer=1.0e5, v=1e-3, q=1.0)
    coma.population[:] = coma.frac * 1.0e15       # uniform density, LTE fractions
    line = next(l for l in molecule.transitions if abs(l.nu_ul - NU_HDO) < 1e6)
    solver = SphericalFormalSolver(background_temperature=2.725)
    b = np.array([10.0])
    nu = np.array([line.nu_ul])
    I, I_end = solver.intensity(coma, molecule, [line], b, nu)
    state = line_state(coma, molecule, line, background_temperature=2.725)
    phi0 = 1.0 / (np.sqrt(2 * np.pi) * state.sigma_v[0])
    L = 2 * np.sqrt(1.0e5**2 - 10.0**2)          # b = 10 m misses the 1 m nucleus
    tau = state.K[0] * phi0 * L
    S = state.E[0] / state.K[0]
    assert 0.1 < tau < 50
    assert np.isclose(I[0, 0], I_end[0, 0] * np.exp(-tau) + S * (1 - np.exp(-tau)), rtol=1e-6, atol=0.0)
    # LTE: S = B_nu(T), to the rounding of the level energies in the data file
    assert np.isclose(S, planck(line.nu_ul, 70.4), rtol=1e-5, atol=0.0)


# --- formal solver --------------------------------------------------------------------

def test_no_populations_no_line():
    molecule = hdo()
    coma = coma_for(molecule, ncell=40)
    coma.population[:] = 0.0
    spectrum = SphericalFormalSolver().solve(coma, molecule, alma())
    assert np.array_equal(spectrum.flux_density, np.zeros_like(spectrum.flux_density))


def test_optically_thin_column_of_a_constant_velocity_coma():
    molecule = hdo()
    Q = 1.5e26
    coma = coma_for(molecule, q=Q, ncell=240)
    solver = SphericalFormalSolver(background_temperature=0.0)
    instrument = alma()
    spectrum = solver.solve(coma, molecule, instrument)
    sol = spectrum.metadata["formal_solution"]
    line = next(l for l in molecule.transitions if abs(l.nu_ul - NU_HDO) < 1e6)
    x = coma.frac[0]                                   # LTE, isothermal: same in every cell
    b = sol.impact_parameter
    L = np.sqrt(1.0e9**2 - b**2)
    N = Q / (4 * np.pi * V) * (2 / b) * np.arctan(L / b)        # column density
    expected = h * line.nu_ul / (4 * np.pi) * line.A_ul * x[line.level_upper] * N
    dnu = sol.frequency[1] - sol.frequency[0]
    got = sol.line_intensity.sum(axis=1) * dnu
    outer = b > 2.0e5                                  # where the line is thin
    assert np.allclose(got[outer], expected[outer], rtol=5e-3, atol=0.0)
    # flat-topped emission within the outflow velocity, nothing beyond it
    v = spectrum.velocity
    assert np.all(spectrum.flux_density[np.abs(v) > V + 1500] < 1e-6 * spectrum.flux_density.max())
    assert np.isclose((spectrum.flux_density * v).sum() / spectrum.flux_density.sum(), 0, atol=15)


def test_velocity_offset_shifts_the_line_red():
    molecule = hdo()
    coma = coma_for(molecule, ncell=60)
    spectrum = SphericalFormalSolver(velocity_offset=300.0).solve(coma, molecule, alma())
    S, v = spectrum.flux_density, spectrum.velocity
    assert np.isclose((S * v).sum() / S.sum(), 300.0, atol=15)


def test_absorption_against_a_bright_nucleus():
    molecule = hdo()
    nucleus = Nucleus(radius=2.0e3, brightness_temperature=300.0, emissivity=1.0)
    coma = coma_for(molecule, ncell=60, q=1.5e30, T=20.0, nucleus=nucleus)   # cold, thick inner coma
    sol = SphericalFormalSolver().solve(coma, molecule, alma()).metadata["formal_solution"]
    hits = sol.impact_parameter < 2.0e3
    centre = np.argmin(np.abs(sol.frequency - NU_HDO * (1 + V / c)))       # near-side gas
    assert np.all(sol.boundary[hits, centre] > sol.boundary[~hits, centre].max())
    assert np.all(sol.line_intensity[hits, centre] < 0)


def coincident_line_molecule():
    levels = [EnergyLevel(index=k, label=f"L{k}", energy=k * 1.0e-22, degeneracy=3.0) for k in range(3)]
    nu = NU_HDO
    def line(u, l, label):
        return MolecularLine(species="X", label=label, nu_ul=nu, A_ul=1.0e-5, level_lower=l,
                             level_upper=u, g_lower=3.0, g_upper=3.0,
                             E_lower=levels[l].energy, E_upper=levels[l].energy + h * nu)
    return Molecule(name="X", levels=levels, transitions=[line(1, 0, "a"), line(2, 0, "b")],
                    mass=19 * 1.6605e-27, reduced_mass=9.2 * 1.6605e-27)


@pytest.mark.parametrize("q, thin", [(1.0e24, True), (1.0e31, False)])
def test_coincident_lines_add_when_thin_and_saturate_when_thick(q, thin):
    molecule = coincident_line_molecule()
    coma = coma_for(molecule, q=q, ncell=40, background=False)
    a, b = molecule.transitions
    solver = SphericalFormalSolver(background_temperature=0.0)
    f = lambda lines: solver.solve(coma, molecule, alma(), lines=lines).flux_density
    both, separate = f([a, b]), f([a]) + f([b])
    if thin:
        assert np.allclose(both, separate, rtol=1e-3, atol=1e-6 * separate.max())
    else:
        assert both.max() < 0.95 * separate.max()


def test_reversed_storage_order_gives_the_same_spectrum():
    molecule = hdo()
    coma = coma_for(molecule, ncell=50)
    rev = Coma(xcell=coma.xcell[::-1], xbound=coma.xbound[::-1], props=coma.props[:, ::-1],
               nlevel=coma.nlevel, frac=coma.frac[::-1], population=coma.population[::-1],
               heliocentric_distance=coma.heliocentric_distance,
               collider_density=coma.collider_density[:, ::-1], collider_names=coma.collider_names)
    solver = SphericalFormalSolver()
    assert np.allclose(solver.solve(rev, molecule, alma()).flux_density,
                       solver.solve(coma, molecule, alma()).flux_density, rtol=1e-12, atol=0)


def test_line_selection_and_template_contract():
    molecule = hdo()
    coma = coma_for(molecule, ncell=30)
    lines = SphericalFormalSolver().select_lines(coma, molecule, alma().model_frequencies())
    assert [abs(l.nu_ul - NU_HDO) < 1e6 for l in lines] == [True]
    with pytest.raises(ValidationError, match="no line"):
        SphericalFormalSolver().solve(coma, molecule, alma(nu0=300.0e9))
    with pytest.raises(TypeError):
        FormalRTSolver()                                  # abstract: intensity()
    spectrum = SphericalFormalSolver().solve(coma, molecule, alma())
    assert spectrum.metadata["lines"] == ("hdo:2_1_1-2_1_2",)
    assert spectrum.metadata["formal_solution"].nray == 68


# --- kernels against the tracer's own methods ---------------------------------------------


class RayByRay(ShellRayTracer):
    """The library's rays under another class: the solver then calls its methods, as in v1.1."""


def by_tracer(**options):
    solver = SphericalFormalSolver(**options)
    solver.tracer = RayByRay(n_sub=solver.n_sub)
    return solver


def three_lines(offsets=(0.0, 300.0, 9.0e3)):
    """Lines at `offsets` [m/s]: the first two overlap, the third is alone."""

    levels = [EnergyLevel(index=i, label=str(i), energy=i * h * NU_HDO, degeneracy=g)
              for i, g in enumerate((3.0, 5.0, 7.0, 9.0))]
    return Molecule(name="H2O-like", levels=levels, mass=3.0e-26, reduced_mass=1.5e-26, transitions=[
        MolecularLine(species="H2O-like", label=f"{i + 1}-{i}", nu_ul=NU_HDO * (1.0 - dv / c), A_ul=1.0e-4 * (i + 1),
                      level_upper=i + 1, level_lower=i, g_upper=levels[i + 1].degeneracy,
                      g_lower=levels[i].degeneracy,
                      E_upper=levels[i + 1].energy, E_lower=levels[i].energy) for i, dv in enumerate(offsets)])


def assert_intensity_as_by_tracer(coma, molecule, b, distance=None, **options):
    nu = NU_HDO * (1.0 - np.linspace(-3.0e3, 1.2e4, 400) / c)
    lines = molecule.transitions
    (I, I_end), (reference, end) = (s.intensity(coma, molecule, lines, b, nu, distance=distance)
                                    for s in (SphericalFormalSolver(**options), by_tracer(**options)))
    assert np.array_equal(I_end, end)
    assert np.max(np.abs(I - reference)) <= 1.0e-11 * np.max(np.abs(reference - end))
    assert np.any(reference != end)
    return I


@pytest.mark.parametrize("distance", [None, 2.5e3, 3.0e5])
@pytest.mark.parametrize("Q", [1.0e26, 1.0e30])
@pytest.mark.parametrize("nucleus", [None, Nucleus(radius=2.0e3, brightness_temperature=180.0, emissivity=0.9)])
def test_kernels_agree_with_the_tracer(distance, Q, nucleus):
    molecule = three_lines()
    coma = coma_for(molecule, q=Q, ncell=40, r_outer=1.0e7, nucleus=nucleus)
    top = 1.0e7 if distance is None else distance
    b = np.concatenate([[0.0, 1.0e3, 1.999e3, 2.0e3], np.geomspace(2.001e3, 0.999 * top, 12)])
    assert_intensity_as_by_tracer(coma, molecule, b, distance)


def test_kernels_agree_on_the_shell_boundaries_and_for_any_split():
    molecule = three_lines()
    coma = coma_for(molecule, ncell=20, r_outer=1.0e6)
    edges = np.sort(coma.xbound)
    assert_intensity_as_by_tracer(coma, molecule, edges[:-1])
    assert_intensity_as_by_tracer(coma, molecule, edges[:5], distance=edges[6])
    for n_sub, block in ((1, 64), (3, 7), (6, 1000)):
        assert_intensity_as_by_tracer(coma, molecule, 1.001 * edges[:-1:3], n_sub=n_sub, block=block)


@pytest.mark.parametrize("n_sub", [1, 3, 4])
def test_a_ray_that_touches_a_shell_boundary_stays_outside_it(n_sub):
    """With an odd `n_sub`, `profile_path` may put the middle piece of such a ray one shell too deep."""

    molecule = three_lines()
    coma = coma_for(molecule, ncell=20, r_outer=1.0e6)
    edges = np.sort(coma.xbound)[:-1]
    nu = NU_HDO * (1.0 - np.linspace(-3.0e3, 1.2e4, 400) / c)
    solver = SphericalFormalSolver(n_sub=n_sub)
    (at, end), (beside, _) = (solver.intensity(coma, molecule, molecule.transitions, b, nu)
                              for b in (edges, edges * (1.0 + 1.0e-10)))
    assert np.max(np.abs(at - beside)) <= 1.0e-4 * np.max(np.abs(at - end))


@pytest.mark.parametrize("offset", [-1.0e-6, -1.0e-9, 0.0, 1.0e-9])
def test_rays_near_a_boundary_of_a_very_extended_coma_agree_with_the_tracer(offset):
    """The radius near the nucleus keeps its digits although the boundary is 5e5 times farther out."""

    molecule = three_lines()
    coma = coma_for(molecule, ncell=60)
    assert_intensity_as_by_tracer(coma, molecule, np.sort(coma.xbound)[1:-1:3] * (1.0 + offset))


def test_radius_along_a_ray_keeps_its_digits():
    """Against 50-digit arithmetic; here ``sqrt(r_i^2 + 2 r_i eta s + s^2)`` would be off by about 1e-5."""

    b, r_i, v = 2.1e3, 1.0e9, 400.0
    s_c = np.sqrt((r_i - b) * (r_i + b))
    s = s_c + np.array([-5.0e3, -1.0, 2.0e3, 1.0e6])
    u = formal_module.kernels.projected_velocity(s - s_c, b**2, np.array([b, r_i]), np.array([v, v]), NUMPY)
    with localcontext() as context:
        context.prec = 50
        exact = [-Decimal(v) * x / (Decimal(b) ** 2 + x**2).sqrt() for x in
                 (Decimal(float(a)) - (Decimal(r_i) ** 2 - Decimal(b) ** 2).sqrt() for a in s)]
    assert np.allclose(u, [float(value) for value in exact], rtol=1.0e-9)


def test_one_piece_per_shell_gives_the_sum_over_its_pieces():
    rng = np.random.default_rng(1)
    ncross, npiece, ny = 12, 4, 30
    D, K, E = rng.exponential(size=(ncross, npiece, ny)), rng.exponential(size=(ncross, 1, 1)), rng.random((ncross, 1, 1))
    K[3] = 0.0
    table = np.array([[0, 1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12, 12]])
    I_end = rng.random((2, ny))
    whole = D.sum(axis=1, keepdims=True)
    split, merged = (formal_module.kernels.ray_intensity(K * d, E * d, table, I_end, NUMPY) for d in (D, whole))
    assert np.allclose(merged, split, rtol=1.0e-13)
    # a value that is not finite stays on its own ray
    K[0] = np.nan
    broken = formal_module.kernels.ray_intensity(K * D, E * D, table, I_end, NUMPY)
    assert np.all(np.isnan(broken[0])) and np.array_equal(broken[1], split[1])


@pytest.mark.parametrize("change", [-900.0, -60.0, -1.0e-3, 0.0, 1.0e-3, 60.0, 900.0])
def test_piece_profile_is_the_average_along_the_piece(change):
    """Against a numerical average, for a velocity that falls or rises along the line of sight."""

    sigma, ds, y = 100.0, 7.0, np.linspace(-1500.0, 1500.0, 61)
    u = np.array([[50.0, 50.0 + change, 50.0 - 0.5 * change]])
    with np.errstate(all="raise", under="ignore"):
        D = formal_module.kernels.piece_profile(u, np.full((1, 2), ds), y, np.array([sigma]), NUMPY)
    x, w = np.polynomial.legendre.leggauss(80)
    for piece in range(2):
        along = u[0, piece] + 0.5 * (x[:, None] + 1.0) * (u[0, piece + 1] - u[0, piece])
        mean = 0.5 * w @ (np.exp(-0.5 * ((y - along) / sigma) ** 2) / (np.sqrt(2.0 * np.pi) * sigma))
        assert np.allclose(D[0, piece], ds * mean, rtol=1.0e-8, atol=1.0e-12 * ds / sigma)


def test_crossed_shells_cover_each_ray_once():
    coma = coma_for(hdo(), ncell=30, r_outer=1.0e6)
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    b = np.array([0.0, 1.5e3, 2.0e3, grid.rb[2], 3.0e3, 9.0e5])
    for distance in (None, 5.0e3):
        rays = ShellRayTracer.observer_rays(grid, b if distance is None else b[:-1], distance)
        ray, shell, s_a, s_b, table = crossed_shells(grid.rb, rays)
        for i, row in enumerate(table):
            crossing = row[row < ray.size]
            assert np.array_equal(crossing, np.flatnonzero(ray == i))
            assert s_a[crossing[0]] == 0.0 and np.allclose(s_a[crossing[1:]], s_b[crossing[:-1]], rtol=1e-12)
            assert np.isclose(s_b[crossing[-1]], rays["s_end"][i], rtol=1e-12)
            middle = 0.5 * (s_a[crossing] + s_b[crossing])
            R = np.sqrt(b[i] ** 2 + (middle - rays["s_c"][i]) ** 2)
            assert np.all((grid.rb[shell[crossing]] <= R) & (R <= grid.rb[shell[crossing] + 1]))


@pytest.mark.parametrize("cls, name, change", [
    (ShellRayTracer, "profile_path", lambda out: (2.0 * out[0], out[1])),
    (ShellRayTracer, "transfer", lambda out: (2.0 * out[0], *out[1:])),
    (ShellRayTracer, "observer_rays", lambda rays: {**rays, "s_end": 0.5 * rays["s_end"]}),
    (SortedGrid, "velocity", lambda v: 1.5 * v),
], ids=lambda value: value if isinstance(value, str) else "")
@pytest.mark.parametrize("where", ["class", "subclass", "instance"])
def test_a_replaced_method_of_the_rays_is_used(cls, name, change, where, monkeypatch):
    molecule = three_lines()
    coma = coma_for(molecule, ncell=20, r_outer=1.0e6)
    b, nu = np.array([1.0e3, 5.0e3]), NU_HDO * (1.0 - np.linspace(-600.0, 900.0, 40) / c)
    intensity = lambda solver: solver.intensity(coma, molecule, molecule.transitions, b, nu)[0]
    plain = intensity(SphericalFormalSolver())

    original = getattr(cls, name)
    replacement = lambda *args, **kwargs: change(original(*args, **kwargs))
    static = isinstance(vars(cls)[name], staticmethod)
    method = staticmethod(replacement) if static else replacement
    solver = SphericalFormalSolver()
    if where == "class":
        monkeypatch.setattr(cls, name, method)
    elif cls is SortedGrid:
        pytest.skip("the solver makes its own grid")
    elif where == "subclass":
        solver.tracer = type("Own", (ShellRayTracer,), {name: method})(n_sub=4)
    else:
        setattr(solver.tracer, name, replacement if static else replacement.__get__(solver.tracer))
    changed = intensity(solver)
    assert np.max(np.abs(changed - plain)) > 1.0e-3 * np.max(np.abs(plain))
    if where == "class":
        assert np.array_equal(changed, intensity(by_tracer()))


def test_many_separate_lines_cost_no_pieces_and_change_nothing(monkeypatch):
    """Isolated lines are integrated shell by shell, overlapping ones piece by piece."""

    shapes = []
    original = formal_module.kernels.ray_intensity

    def watched(dtau, *args):
        shapes.append(dtau.shape[1])
        return original(dtau, *args)

    monkeypatch.setattr(formal_module.kernels, "ray_intensity", watched)
    molecule = three_lines()
    assert_intensity_as_by_tracer(coma_for(molecule, ncell=20, r_outer=1.0e6), molecule, np.array([1.0e3, 5.0e3]))
    assert set(shapes) == {1, 4}


# --- radiation reflected by the nucleus -----------------------------------------------

class Surface(SphericalFormalSolver):
    """Records what the nucleus sends out: the far end of the rays that were solved last."""

    def _integrate(self, grid, rays, sigma, K, E, y, reach, boundary, intensity):
        self.calls = getattr(self, "calls", 0) + 1
        self.surface = boundary[0]
        super()._integrate(grid, rays, sigma, K, E, y, reach, boundary, intensity)


def reflecting_coma(molecule, emissivity, *, T_B=180.0, **options):
    nucleus = Nucleus(radius=2.0e3, brightness_temperature=T_B, emissivity=emissivity)
    return coma_for(molecule, ncell=40, r_outer=1.0e7, nucleus=nucleus, **options)


def solve_surface(coma, molecule, nu, lines=None, **options):
    solver = Surface(**options)
    I, continuum = solver.intensity(coma, molecule, lines or molecule.transitions,
                                    np.array([0.0, 1.0e3, 3.0e3]), nu)
    return solver, I, continuum


@pytest.mark.parametrize("emissivity", [0.0, 0.5, 0.9])
def test_surface_under_an_opaque_isothermal_coma_sends_out_planck(emissivity):
    """Kirchhoff: nucleus and gas at one temperature, and nothing of the sky gets through."""

    molecule = three_lines(offsets=(0.0,))
    coma = reflecting_coma(molecule, emissivity, T_B=150.0, T=150.0, q=1.0e33)
    nu = NU_HDO * (1.0 - np.array([0.5 * V, V]) / c)           # seen from the surface the gas recedes
    solver, _, continuum = solve_surface(coma, molecule, nu, molecule.transitions[:1])
    assert np.allclose(solver.surface, planck(nu, 150.0), rtol=1e-4, atol=0.0)
    assert np.all(continuum[0] < (emissivity + 0.02) * planck(nu, 150.0))


def test_reflected_emission_is_part_of_the_line_and_red_shifted():
    molecule = three_lines(offsets=(0.0,))
    v = np.linspace(-1500.0, 1500.0, 301)                              # positive: receding
    nu = NU_HDO * (1.0 - v / c)
    coma = reflecting_coma(molecule, 0.5, q=1.0e26)                   # thin: the gas shows its velocity
    solver, I, continuum = solve_surface(coma, molecule, nu, molecule.transitions[:1])
    background = planck(nu, solver.background_temperature)
    assert np.array_equal(continuum[0], 0.5 * planck(nu, 180.0) + 0.5 * background)
    assert np.array_equal(continuum[2], background)                   # this ray misses the nucleus
    added = solver.surface - continuum[0]
    # from the surface the gas recedes at V cos(theta), between 0 and V
    assert 0.3 * V < np.sum(v * added) / np.sum(added) < V
    assert added[np.argmin(np.abs(v + V))] < 0.05 * added[np.argmin(np.abs(v - V))]

    class Old(SphericalFormalSolver):
        def _albedo(self, coma):
            return 0.0

    without, _ = Old().intensity(coma, molecule, molecule.transitions[:1], np.array([0.0, 1.0e3, 3.0e3]), nu)
    assert np.array_equal(I[2], without[2])
    assert np.all(I[:2] >= without[:2]) and np.max(I[0] - without[0]) > 0.1 * added.max()


@pytest.mark.parametrize("n_sub", [1, 4])
def test_surface_is_that_of_the_population_solve(n_sub):
    molecule = three_lines(offsets=(0.0,))
    line = molecule.transitions[0]
    coma = reflecting_coma(molecule, 0.3, q=1.0e29)
    grid = SortedGrid(coma, coma.inner_to_outer_indices())
    state = line_state(coma, molecule, line)
    order, tracer = grid.order, ShellRayTracer(n_sub=n_sub)
    surface = NucleusBoundary.from_coma(coma, molecule, tracer, grid, state.sigma_v[order],
                                        state.K[order, None], state.E[order, None])
    y = surface.surface.y[5:-5]                                       # nodes of its table: no interpolation
    nu = line.nu_ul * (1.0 + y / c)
    solver, *_ = solve_surface(coma, molecule, nu, [line], n_sub=n_sub)
    external, reflected, _ = surface.intensity(y, 0, planck(line.nu_ul, solver.background_temperature))
    # the population solve takes the Planck functions at the line centre
    thermal = coma.nucleus.thermal_intensity
    expected = external + reflected + thermal(nu) - thermal(line.nu_ul)
    assert np.allclose(solver.surface, expected, rtol=1e-6, atol=0.0)
    assert reflected.max() > 0.01 * thermal(line.nu_ul)


def test_lines_that_coincide_are_reflected_together():
    """Two equal thick lines at one frequency light the surface like one line of twice the strength."""

    molecule = coincident_line_molecule()
    coma = reflecting_coma(molecule, 0.0, q=1.0e33)
    nu = NU_HDO * (1.0 - np.array([0.5 * V]) / c)
    both, first, second = (solve_surface(coma, molecule, nu, lines)[0].surface[0]
                           for lines in (molecule.transitions[:2], molecule.transitions[:1],
                                         molecule.transitions[1:2]))
    assert min(first, second) * 0.99 < both < max(first, second) * 1.01


def test_nothing_is_reflected_without_need():
    molecule = three_lines(offsets=(0.0,))
    nu = NU_HDO * (1.0 - np.linspace(-1.0e3, 1.0e3, 50) / c)
    assert solve_surface(reflecting_coma(molecule, 0.9), molecule, nu)[0].calls == 2
    assert solve_surface(reflecting_coma(molecule, 1.0), molecule, nu)[0].calls == 1       # black
    assert solve_surface(reflecting_coma(molecule, 0.9, T_B=None), molecule, nu)[0].calls == 1
    solver = Surface()
    solver.intensity(reflecting_coma(molecule, 0.9), molecule, molecule.transitions, np.array([3.0e3]), nu)
    assert solver.calls == 1                                                # no ray ends on the nucleus
    far = NU_HDO * (1.0 + np.array([1.0e5, 2.0e5]) / c)                     # no line here
    solver, I, continuum = solve_surface(reflecting_coma(molecule, 0.9), molecule, far)
    assert np.array_equal(I, continuum)


def test_directions_at_the_surface_are_enough(monkeypatch):
    molecule = three_lines(offsets=(0.0,))
    nu = NU_HDO * (1.0 - np.linspace(-1.0e3, 1.0e3, 100) / c)
    coma = reflecting_coma(molecule, 0.0, q=1.0e29)
    used = solve_surface(coma, molecule, nu)[0].surface
    monkeypatch.setattr(formal_module, "N_SURFACE", 64)
    assert np.max(np.abs(solve_surface(coma, molecule, nu)[0].surface - used)) < 1.0e-5 * used.max()


@pytest.mark.parametrize("where", ["class", "subclass", "instance"])
def test_a_replaced_boundary_is_all_that_leaves_the_surface(where, monkeypatch):
    molecule = three_lines(offsets=(0.0,))
    nu = NU_HDO * (1.0 - np.linspace(-1.0e3, 1.0e3, 50) / c)
    coma = reflecting_coma(molecule, 0.5, q=1.0e29)
    given = np.linspace(1.0, 2.0, nu.size) * planck(NU_HDO, 100.0)
    boundary = lambda self, coma, hits, nu: np.broadcast_to(given, (hits.size, nu.size)).copy()
    cls = Surface
    if where == "class":
        monkeypatch.setattr(SphericalFormalSolver, "boundary_intensity", boundary)
    elif where == "subclass":
        cls = type("User", (Surface,), {"boundary_intensity": boundary})
    solver = cls()
    if where == "instance":
        solver.boundary_intensity = lambda *args: boundary(solver, *args)
    solver.intensity(coma, molecule, molecule.transitions, np.array([0.0]), nu)
    assert solver.calls == 1 and np.array_equal(solver.surface, given)
