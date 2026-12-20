"""Shared setup of the Lee et al. (2011) 67P notebooks in this directory.

Lee, von Allmen, Kamp, Gulkis & Davidsson (2011, Icarus 215, 721): the three
comae of their Sec. 3, the seven-level ortho-H2O molecule with its H2O-H2O
collisions, and the values read by eye from their Figs. 5 to 8.

Import it after the repository root is on `sys.path`.
"""

from __future__ import annotations

import numpy as np

from ComaSpec.Core.BackgroundGas import BackgroundGas
from ComaSpec.Core.ComaFactory import make_coma
from ComaSpec.Core.Molecule import Molecule
from ComaSpec.Core.Nucleus import Nucleus
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Profiles.ElectronProfile import ElectronProfile
from ComaSpec.Spectroscopy import WaterCollisionRates as wcr
from ComaSpec.Spectroscopy.BuiltinPumping import ZAKHAROV2007_ORTHO_H2O
from ComaSpec.Spectroscopy.CollisionData import CollisionData
from ComaSpec.Spectroscopy.Lamda import Lamda

R_NUCLEUS = 1.7e3          # m
R_OUTER = 1.0e9            # m (10^6 km)
NCELL = 200                # logarithmic cells
BETA_1AU = 1.042e-5        # s^-1, H2O photodissociation at 1 AU (Eq. 9)

# Ortho-to-para ratio of the water (GitHub issue #3). The paper models ortho-water and
# quotes only the total production rate Q; it does not say how Q is split. With OPR = 3
# the modelled ortho-H2O is 3/4 of Q, and the nadir 557 GHz optical depth at 10 km,
# 3.5 AU is 1.31, against 1.72 when all of Q is ortho; Lee et al. quote ~1.1
# (03_seven_level_line_profiles.ipynb). The collision partner is always the total water.
OPR = 3.0

# Sec. 3.1. Q [s^-1], T_surf, T_inf [K] and v_inf [m/s] are quoted in the text;
# T0 [K], v0 [m/s] and the cooling index q are read by eye from Fig. 1.
CASES = {
    1.3: dict(Q=1.5e28, T_surf=295.0, T0=235.0, T_inf=5.1, q=1.0, v0=250.0, v_inf=970.0),
    2.5: dict(Q=3.7e26, T_surf=201.0, T0=160.0, T_inf=9.0, q=1.0, v0=240.0, v_inf=750.0),
    3.5: dict(Q=1.5e24, T_surf=166.0, T0=110.0, T_inf=22.2, q=1.5, v0=230.0, v_inf=460.0),
}

# Fig. 5, w-w collision rate 1_10 -> 1_01, by eye (a factor ~2): (r [km], C [s^-1]).
LEE_FIG5_WW = {
    3.5: [(1.7, 1.2e-1), (10, 4.5e-3), (100, 7e-5), (1e3, 1.1e-6), (1e4, 1.7e-8)],
    2.5: [(1.7, 3e1), (10, 1.5), (100, 2.5e-2), (300, 3.5e-3), (1e3, 1.7e-4), (1e4, 5e-7)],
    1.3: [(2.0, 1e2), (10, 7), (100, 1.5e-1), (1e3, 3e-3), (1e4, 2e-5)],
}

# Fig. 6, T_ex(1_10-1_01), by eye (about 15%): (r [km], T_ex [K]).
LEE_FIG6 = {
    3.5: [(1.7, 120), (2.5, 62), (3.5, 42), (5, 31), (7, 25), (9.5, 21), (13, 17), (18, 13.5),
          (25, 11), (37, 9), (50, 7.5), (70, 6.5), (100, 5.8), (140, 5.2), (190, 4.9),
          (270, 4.7), (500, 4.5), (1e3, 4.5), (1e4, 4.5), (1e5, 4.5), (1e6, 4.5)],
    2.5: [(1.7, 150), (2.5, 105), (3.5, 80), (5, 62), (7, 47), (9.5, 38), (13, 31), (18, 26),
          (25, 22), (37, 19), (50, 17.5), (70, 17), (100, 16.5), (140, 16.5), (190, 15),
          (270, 13.5), (370, 12), (520, 9.5), (720, 8), (1e3, 7), (1.4e3, 6), (2e3, 5.7),
          (3e3, 5.3), (5e3, 5.1), (1e4, 5.0), (1e5, 5.0), (1e6, 5.0)],
    1.3: [(1.7, 210), (2.5, 150), (3.5, 115), (5, 90), (7, 68), (9.5, 55), (13, 43), (18, 35),
          (25, 27), (37, 21), (50, 17.5), (70, 14), (100, 11), (140, 9), (190, 7), (270, 6.8),
          (370, 18.5), (520, 22.5), (720, 26), (1e3, 28), (1.4e3, 28), (2e3, 25), (2.9e3, 21),
          (4.2e3, 16.5), (6e3, 13.5), (8.5e3, 11), (1.4e4, 9.5), (2e4, 9), (3e4, 8),
          (6e4, 7.2), (1e5, 6.8), (1e6, 6.7)],
}

# Fig. 7, nadir view, total antenna temperature [K] by eye (a few K): observer distance [km] ->
# (continuum, line minimum, line maximum). The maximum is the continuum where there is no
# emission peak.
LEE_FIG7 = {
    3.5: {10: (153, 71, 153), 1e3: (124, 15, 131), 3e3: (28, 8, 44), 1e4: (3, 1, 9)},
    2.5: {10: (188, 26, 188), 1e3: (153, 3, 172), 3e3: (35, 1, 84), 1e4: (4, 0, 29)},
    1.3: {10: (281, 42, 281), 1e3: (228, 3, 257), 3e3: (52, 3, 126), 1e4: (7, 1, 46)},
}

# Fig. 8, observer at 100 km, total antenna temperature [K] by eye: view -> (continuum, maximum).
LEE_FIG8 = {
    3.5: {"tangential": (76, 92), "tangential + HWHM": (40, 63), "tangential + FWHM": (5.5, 37)},
    2.5: {"tangential": (94, 152), "tangential + HWHM": (49, 133), "tangential + FWHM": (7, 119)},
    1.3: {"tangential": (141, 228), "tangential + HWHM": (73, 197), "tangential + FWHM": (10, 171)},
}

# Buffa et al. (2000) Table 1, H2O-H2O de-excitation cross-sections [A^2] of the nine lines
# among the seven lowest ortho levels; NaN = not tabulated.
T_BUFFA = np.array([100., 200., 300., 400., 500., 600., 700., 800.])
SIGMA_BUFFA = {
    "1_1_0-1_0_1": [292.4, 135.2, 91.6, 71.3, 59.5, 51.8, 46.4, 42.3],
    "2_1_2-1_0_1": [324.8, 162.3, 114.3, 90.9, 76.3, 66.1, 58.5, 52.4],
    "2_2_1-1_1_0": [216.2, 151.0, 125.4, 108.8, 96.4, 86.8, 79.0, 72.5],
    "2_2_1-2_1_2": [232.7, 118.6, 83.2, 65.5, 54.3, 46.4, 40.5, 36.0],
    "3_0_3-2_1_2": [262.7, 138.7, 98.9, 79.0, 66.5, 57.6, 50.9, 45.7],
    "3_1_2-2_2_1": [68.4, 43.8, 30.2, 22.7, np.nan, np.nan, np.nan, np.nan],
    "3_1_2-3_0_3": [220.4, 143.2, 102.0, 78.7, 64.1, 54.1, 47.0, 41.7],
    "3_2_1-2_1_2": [65.7, 60.2, 59.0, 56.9, 54.1, 51.1, 48.2, 45.4],
    "3_2_1-3_1_2": [232.3, 161.4, 117.2, 90.9, 74.1, 62.6, 54.2, 47.9],
}


def fit_power_law(T, sigma):
    """``sigma = a T^b`` by linear least squares on ``(ln T, ln sigma)``: ``(a, b)``."""

    ok = np.isfinite(sigma)
    b, ln_a = np.polyfit(np.log(T[ok]), np.log(sigma[ok]), 1)
    return np.exp(ln_a), b


#: Lee's Eq. (2), ``sigma = a T^b`` [A^2], fitted to each line of `SIGMA_BUFFA`.
SIGMA_FIT = {name: fit_power_law(T_BUFFA, np.array(s)) for name, s in SIGMA_BUFFA.items()}


def seven_level_water():
    """The seven lowest ortho-H2O levels of LAMDA `oh2o@daniel` and their nine lines, with
    Zakharov et al. (2007) solar pumping and the `SIGMA_FIT` H2O-H2O collisions, as in
    `01_seven_level.ipynb`."""

    lamda = Lamda.parse("oh2o@daniel.dat").molecule()
    water = Molecule(name="oh2o-7level", levels=lamda.levels[:7],
                     transitions=[line for line in lamda.transitions if line.level_upper < 7],
                     mass=lamda.mass, reduced_mass=lamda.reduced_mass,
                     parent="H2O", spin_isomer="ortho")
    water.attach_solar_pumping(ZAKHAROV2007_ORTHO_H2O)
    T = wcr.POWER_LAW_TEMPERATURES
    datasets = []
    for line in water.transitions:
        a, b = SIGMA_FIT[line.label]
        datasets.append(CollisionData(
            partner="H2O", level_upper=line.level_upper, level_lower=line.level_lower,
            temperatures=T, k_ul=wcr.thermal_speed(T) * a * T**b * 1e-20,
            source="Buffa et al. (2000) Table 1, sigma = a T^b fit"))
    water.collision_datasets = datasets
    return water


class LeeVelocity:
    """Outflow speed: v0 at the surface, rising to the frozen-out v_inf."""

    def __init__(self, v0, v_inf):
        self.v0, self.v_inf = v0, v_inf

    def evaluate(self, r):
        return self.v_inf - (self.v_inf - self.v0) * (R_NUCLEUS / np.asarray(r))


class LeeTemperature:
    """Kinetic temperature: T0 at the surface, cooling to the frozen-out T_inf."""

    def __init__(self, T0, T_inf, q):
        self.T0, self.T_inf, self.q = T0, T_inf, q

    def evaluate(self, r):
        return self.T_inf + (self.T0 - self.T_inf) * (R_NUCLEUS / np.asarray(r)) ** self.q


def build_coma(r_h, molecule, *, ortho_para_ratio=OPR, ncell=NCELL):
    """The coma at `r_h` [AU], with `molecule` in LTE at the kinetic temperature.

    `ncell` is the number of logarithmic cells between `R_NUCLEUS` and `R_OUTER`
    (default `NCELL`); the grid depends on nothing else, so every `r_h` shares it.

    `ortho_para_ratio` sets how much of the water `molecule` is: a number makes
    it one spin isomer of the total water, which stays the collision partner;
    `None` makes it all of the water. The default is `OPR` (3, issue #3).
    """

    case = CASES[r_h]
    if ortho_para_ratio is None:
        water = dict(production_rate=case["Q"])
    else:
        water = dict(background=BackgroundGas(production_rate=case["Q"],
                                              ortho_para_ratio=ortho_para_ratio))
    return make_coma(
        ncell=ncell, r_nucleus=R_NUCLEUS, r_outer=R_OUTER,
        heliocentric_distance=r_h, nlevel=molecule.nlevel, molecule=molecule,
        velocity_profile=LeeVelocity(case["v0"], case["v_inf"]),
        temperature_profile=LeeTemperature(case["T0"], case["T_inf"], case["q"]),
        density_profile=DensityProfile(beta=BETA_1AU),
        electron_profile=ElectronProfile(t_emax=1.0e4),
        nucleus=Nucleus(radius=R_NUCLEUS, brightness_temperature=case["T_surf"]),
        initializer=LTEInitializer(),
        **water,
    )


def electron_surfaces(r_h):
    """Contact and recombination surfaces [km] at `r_h` [AU], Eq. (10)."""

    q29 = CASES[r_h]["Q"] / 1e29
    return 1.125e6 * q29**0.75 / 1e3, 3.2e6 * q29**0.5 / 1e3
