"""H2O-H2O de-excitation coefficients for ortho-H2O.

`water_water_collisions` covers the 1_10 -> 1_01 line of the two-level `Water`;
`seven_level_collisions` covers the nine lines among the seven lowest ortho
levels (see the end of this docstring).

Data source:

    Buffa, G., Tarrini, O., Scappini, F., & Cecchi-Pestellini, C. 2000,
    ApJS, 128, 597, "H2O-H2O Collision Rate Coefficients", Table 1
    (row J'K'aK'c = 1 1 0 -> J"K"aK"c = 1 0 1, nu = 18.577 cm^-1).

Table 1 gives the de-excitation cross-section at 100-800 K (quoted accuracy
10-20%). The rate coefficient is Buffa et al. eqs. (10)-(11),

    ``k_ul(T) = <v> sigma_ul(T)``,  ``<v> = sqrt(8 k_B T / (pi mu))``,

with `mu` the H2O-H2O reduced mass. Three treatments of the same table:

``"buffa2000"`` (default)
    `k_ul` at the eight tabulated temperatures. `CollisionData` interpolates
    linearly between them and holds the end values outside 100-800 K (no
    extrapolation).
``"buffa2000_fit"``
    The power law ``sigma_ul(T) = sigma_0 (T / 100 K)^beta`` fitted to the whole
    table (`scipy.optimize.curve_fit` on the cross-sections in m^2, unweighted;
    beta = -1.003), extrapolated outside 100-800 K.
``"lee2011"``
    The same power law with the same sigma_0, but beta = -0.17: Lee et al.
    (2011, Icarus 215, 721), Eq. (2), ``sigma = a T^b`` with |b| = 0.17-0.89
    depending on the transition. They do not list the exponent per transition,
    so b = -0.17 for 1_10 -> 1_01 is an assumption. Used at all temperatures.
    GitHub issue #4 found that fitting the table with their Eq. (2) gives the
    exponents they used (b = -0.92 for this line, `LEE2011_FITS`); this
    option keeps the -0.17 assumption for the two-level comparison in
    `examples/papers/Lee2011_67P/02_two_level_beta_comparison.ipynb`.

Seven levels: `BUFFA2000_SEVEN_LEVEL_SIGMA` holds Table 1 for the nine lines
among the seven lowest ortho levels. `LEE2011_FITS` is Lee et al. (2011)
Eq. (2), ``sigma = a T^b``, fitted to each line by linear least squares on
``(ln T, ln sigma)`` (`fit_power_law`). This log-log fit gives b = -0.92 for
1_10 -> 1_01, while ``"buffa2000_fit"`` fits the cross-sections themselves
(b = -1.00). `seven_level_collisions` turns the fits into `CollisionData`.
"""

from __future__ import annotations

import numpy as np

from ..Utils.Constants import k_B, m_h2o
from .CollisionData import CollisionData

#: Buffa et al. (2000) Table 1 temperatures [K].
BUFFA2000_TEMPERATURES = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0])
#: Buffa et al. (2000) Table 1, 1_10 -> 1_01 de-excitation cross-section [m^2]
#: (tabulated in A^2; 1 A^2 = 1e-20 m^2).
BUFFA2000_SIGMA_UL = np.array([292.4, 135.2, 91.6, 71.3, 59.5, 51.8, 46.4, 42.3]) * 1.0e-20

#: Power-law fit to `BUFFA2000_SIGMA_UL`: sigma_0 [m^2] at T_ref [K], and beta.
#: Residuals against the table are within -15%..+7% over 100-800 K.
BUFFA2000_FIT_T_REF = 100.0
BUFFA2000_FIT_SIGMA_0 = 2.88902264e-18
BUFFA2000_FIT_BETA = -1.00285515

#: Buffa et al. (2000) Table 1, de-excitation cross-sections [m^2] of the nine
#: lines among the seven lowest ortho-H2O levels, keyed by the LAMDA line label
#: (upper-lower); NaN = not tabulated. Tabulated in A^2 (1 A^2 = 1e-20 m^2).
BUFFA2000_SEVEN_LEVEL_SIGMA = {
    label: np.array(sigma) * 1.0e-20
    for label, sigma in {
        "1_1_0-1_0_1": [292.4, 135.2, 91.6, 71.3, 59.5, 51.8, 46.4, 42.3],
        "2_1_2-1_0_1": [324.8, 162.3, 114.3, 90.9, 76.3, 66.1, 58.5, 52.4],
        "2_2_1-1_1_0": [216.2, 151.0, 125.4, 108.8, 96.4, 86.8, 79.0, 72.5],
        "2_2_1-2_1_2": [232.7, 118.6, 83.2, 65.5, 54.3, 46.4, 40.5, 36.0],
        "3_0_3-2_1_2": [262.7, 138.7, 98.9, 79.0, 66.5, 57.6, 50.9, 45.7],
        "3_1_2-2_2_1": [68.4, 43.8, 30.2, 22.7, np.nan, np.nan, np.nan, np.nan],
        "3_1_2-3_0_3": [220.4, 143.2, 102.0, 78.7, 64.1, 54.1, 47.0, 41.7],
        "3_2_1-2_1_2": [65.7, 60.2, 59.0, 56.9, 54.1, 51.1, 48.2, 45.4],
        "3_2_1-3_1_2": [232.3, 161.4, 117.2, 90.9, 74.1, 62.6, 54.2, 47.9],
    }.items()
}


def fit_power_law(temperature, sigma):
    """Lee et al. (2011) Eq. (2), ``sigma = a T^b``: ``(a, b)`` by linear least
    squares on ``(ln T, ln sigma)``, skipping NaN. `a` has the unit of `sigma`
    at T = 1 K."""

    T = np.asarray(temperature, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    ok = np.isfinite(sigma)
    b, ln_a = np.polyfit(np.log(T[ok]), np.log(sigma[ok]), 1)
    return float(np.exp(ln_a)), float(b)


#: `fit_power_law` of each line of `BUFFA2000_SEVEN_LEVEL_SIGMA`: label -> (a [m^2], b).
LEE2011_FITS = {label: fit_power_law(BUFFA2000_TEMPERATURES, sigma)
                for label, sigma in BUFFA2000_SEVEN_LEVEL_SIGMA.items()}

#: Lee et al. (2011) exponent assumed for 1_10 -> 1_01 (with `BUFFA2000_FIT_SIGMA_0`).
LEE2011_BETA = -0.17

#: Temperatures [K] the power laws are tabulated on: log-spaced and dense enough
#: that linear interpolation follows them to < 0.1%.
POWER_LAW_TEMPERATURES = np.geomspace(1.0, 1000.0, 121)

#: H2O-H2O reduced mass [kg].
H2O_H2O_REDUCED_MASS = m_h2o / 2.0

DEFAULT = "buffa2000"
SOURCES = ("buffa2000", "buffa2000_fit", "lee2011")


def thermal_speed(temperature):
    """Mean relative H2O-H2O speed ``sqrt(8 k_B T / (pi mu))`` [m s^-1]."""

    T = np.asarray(temperature, dtype=np.float64)
    return np.sqrt(8.0 * k_B * T / (np.pi * H2O_H2O_REDUCED_MASS))


def buffa2000_fit_cross_section(temperature):
    """Power-law `sigma_ul(T)` [m^2] fitted to the whole Buffa et al. (2000) table."""

    T = np.asarray(temperature, dtype=np.float64)
    return BUFFA2000_FIT_SIGMA_0 * (T / BUFFA2000_FIT_T_REF) ** BUFFA2000_FIT_BETA


def lee2011_cross_section(temperature):
    """`sigma_ul(T)` [m^2]: the Buffa fit's sigma_0 with Lee et al.'s beta = -0.17."""

    T = np.asarray(temperature, dtype=np.float64)
    return BUFFA2000_FIT_SIGMA_0 * (T / BUFFA2000_FIT_T_REF) ** LEE2011_BETA


def water_water_collisions(source=DEFAULT, *, level_upper, level_lower):
    """`CollisionData` (partner ``"H2O"``) for 1_10 -> 1_01 from `source`."""

    if source == "buffa2000":
        temperatures = BUFFA2000_TEMPERATURES
        sigma = BUFFA2000_SIGMA_UL
        reference = "Buffa et al. (2000), ApJS 128, 597, Table 1; held constant outside 100-800 K"
    elif source == "buffa2000_fit":
        temperatures = POWER_LAW_TEMPERATURES
        sigma = buffa2000_fit_cross_section(temperatures)
        reference = ("power law (beta = -1.003) fitted to Buffa et al. (2000) Table 1; "
                     "extrapolated outside 100-800 K")
    elif source == "lee2011":
        temperatures = POWER_LAW_TEMPERATURES
        sigma = lee2011_cross_section(temperatures)
        reference = ("power law with sigma_0 fitted to Buffa et al. (2000) Table 1 and "
                     "Lee et al. (2011) beta = -0.17")
    else:
        raise ValueError(f"unknown H2O-H2O collision source {source!r}; "
                         f"expected one of {SOURCES}")
    return CollisionData(
        partner="H2O",
        level_upper=level_upper,
        level_lower=level_lower,
        temperatures=temperatures,
        k_ul=thermal_speed(temperatures) * sigma,
        source=reference,
        metadata={"name": source},
    )


def seven_level_collisions(transitions):
    """`CollisionData` (partner ``"H2O"``) for each line in `transitions`, from
    `LEE2011_FITS`, tabulated on `POWER_LAW_TEMPERATURES` and so extrapolated
    outside 100-800 K. Each line's `label` must be a key of `LEE2011_FITS`."""

    T = POWER_LAW_TEMPERATURES
    datasets = []
    for line in transitions:
        if line.label not in LEE2011_FITS:
            raise ValueError(f"no Buffa et al. (2000) cross-section for line {line.label!r}; "
                             f"expected one of {tuple(LEE2011_FITS)}")
        a, b = LEE2011_FITS[line.label]
        datasets.append(CollisionData(
            partner="H2O",
            level_upper=line.level_upper,
            level_lower=line.level_lower,
            temperatures=T,
            k_ul=thermal_speed(T) * a * T**b,
            source="Buffa et al. (2000) Table 1, sigma = a T^b fit (Lee et al. 2011 Eq. 2)",
            metadata={"name": "lee2011_fit"},
        ))
    return datasets


__all__ = [
    "BUFFA2000_FIT_BETA",
    "BUFFA2000_FIT_SIGMA_0",
    "BUFFA2000_FIT_T_REF",
    "BUFFA2000_SEVEN_LEVEL_SIGMA",
    "BUFFA2000_SIGMA_UL",
    "BUFFA2000_TEMPERATURES",
    "DEFAULT",
    "H2O_H2O_REDUCED_MASS",
    "LEE2011_BETA",
    "LEE2011_FITS",
    "POWER_LAW_TEMPERATURES",
    "SOURCES",
    "buffa2000_fit_cross_section",
    "fit_power_law",
    "lee2011_cross_section",
    "seven_level_collisions",
    "thermal_speed",
    "water_water_collisions",
]
