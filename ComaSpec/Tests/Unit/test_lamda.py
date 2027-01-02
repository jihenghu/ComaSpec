"""Unit tests for the LAMDA reader (`Spectroscopy/Lamda.py`).

Pinned here: every bundled file parses with the counts the file declares, units
are converted on the way in (cm^-1 -> J, GHz -> Hz, amu -> kg, cm^3 s^-1 ->
m^3 s^-1), the lines used by Salazar Manzano et al. (2026) carry the catalogue
values, collision tables attach only when asked for, a malformed file fails
with the row named, and a LAMDA molecule runs through the N-level
statistical-equilibrium solver.
"""

from __future__ import annotations

import numpy as np
import pytest

from ComaSpec.Core.Coma import Coma
from ComaSpec.Core.Molecule import Molecule
from ComaSpec.Populations.StatisticalEquilibriumSolver import StatisticalEquilibriumSolver
from ComaSpec.Rates.RadiativeAbsorption import RadiativeAbsorption
from ComaSpec.Rates.SpontaneousEmission import SpontaneousEmission
from ComaSpec.Rates.StimulatedEmission import StimulatedEmission
from ComaSpec.Results.MeanRadiationField import MeanRadiationField
from ComaSpec.Spectroscopy.CollisionData import CollisionData
from ComaSpec.Spectroscopy.Lamda import DATA_DIR, PARTNER_NAMES, Lamda, default_species
from ComaSpec.Utils.Constants import c, h, k_B, m_h2o, u
from ComaSpec.Utils.Indices import IDEN, IELE, ITEL, ITEMP, IVEL
from ComaSpec.Utils.Validation import ValidationError

BUNDLED = {
    # file: (nlevel, nline, [(partner, ntrans, ntemp), ...], mass_amu)
    "hdo.dat": (30, 115, [("p-H2", 435, 10), ("o-H2", 435, 10)], 19.0),
    "a-ch3oh.dat": (256, 1853, [("H2", 32522, 20)], 32.0),
    "e-ch3oh.dat": (256, 2324, [("H2", 32502, 20)], 32.0),
    "ph2o@daniel.dat": (45, 158, [("p-H2", 990, 16), ("o-H2", 990, 16)], 18.0),
    "oh2o@daniel.dat": (45, 158, [("p-H2", 990, 16), ("o-H2", 990, 16)], 18.0),
}


def test_bundled_files_are_listed_and_resolved():
    assert set(BUNDLED) <= set(Lamda.available())
    assert Lamda.path("hdo.dat") == DATA_DIR / "hdo.dat"
    with pytest.raises(FileNotFoundError):
        Lamda.path("no-such-molecule.dat")


@pytest.mark.parametrize("name", sorted(BUNDLED))
def test_bundled_file_parses_with_declared_counts(name):
    nlevel, nline, partners, mass_amu = BUNDLED[name]
    data = Lamda.parse(name)

    assert (data.nlevel, data.nline, data.mass_amu) == (nlevel, nline, mass_amu)
    assert [(t.partner, t.ntransition, t.temperatures.size) for t in data.collisions] == partners
    assert len(set(data.level_label)) == nlevel             # quantum-number labels are unique
    assert len(set(data.line_labels)) == nline
    assert np.all(data.level_energy[data.line_upper] > data.level_energy[data.line_lower])
    # the tabulated E_upper [K] agrees with the level energies to the file's rounding
    tabulated = np.isfinite(data.E_upper_K)
    assert np.allclose(data.E_upper_K[tabulated],
                       data.level_energy[data.line_upper][tabulated] / k_B, atol=0.1)
    for table in data.collisions:
        assert table.k_ul.shape == (table.ntransition, table.temperatures.size)
        assert np.all(table.k_ul >= 0.0) and np.all(np.diff(table.temperatures) > 0.0)


def test_units_are_converted_on_the_way_in():
    data = Lamda.parse("hdo.dat")
    # level 7 is 2_1_1 at 66.1845 cm^-1; first p-H2 row 2 -> 1 at 10 K is 1.0e-11 cm^3 s^-1
    assert data.level_label[6] == "2_1_1"
    assert data.level_energy[6] == pytest.approx(h * c * 100.0 * 66.1845)
    assert data.mass == pytest.approx(19.0 * u)
    p_h2 = data.collision_table("p-H2")
    assert (p_h2.level_upper[0], p_h2.level_lower[0]) == (1, 0)
    raw = [s.split() for s in (DATA_DIR / "hdo.dat").read_text().splitlines()
           if not s.lstrip().startswith("!")]
    first_rate_row = next(r for r in raw if len(r) == 3 + 10 and r[0] == "1")
    assert p_h2.k_ul[0, 0] == pytest.approx(float(first_rate_row[3]) * 1.0e-6)


@pytest.mark.parametrize(
    "name, label, nu_GHz, A_ul, g_upper, E_upper_K",
    [
        # Salazar Manzano et al. (2026): HDO 2_11-2_12, p-H2O 3_13-2_20, CH3OH 5_K-4_K and 4_K-3_K
        ("hdo.dat", "2_1_1-2_1_2", 241.561550, 1.187e-05, 5.0, 95.2),
        ("ph2o@daniel.dat", "3_1_3-2_2_0", 183.310087, 3.576e-06, 7.0, 204.7),
        ("a-ch3oh.dat", "5_0-4_0", 241.791352, 6.047366e-05, 11.0, 34.8),
        ("e-ch3oh.dat", "5_-1-4_-1", 241.767234, 5.806215e-05, 11.0, 40.4),
    ],
)
def test_paper_lines_carry_catalogue_values(name, label, nu_GHz, A_ul, g_upper, E_upper_K):
    line = Lamda.read(name, transition=label)
    assert line.species == default_species(name)
    assert line.label == label
    assert line.nu_ul == pytest.approx(nu_GHz * 1e9, rel=1e-6)
    assert line.A_ul == pytest.approx(A_ul, rel=1e-3)
    assert line.g_upper == g_upper
    assert line.E_upper / k_B == pytest.approx(E_upper_K, abs=0.1)
    assert line.B_ul == pytest.approx(line.A_ul * c**2 / (2 * h * line.nu_ul**3))


def test_transition_lookup_accepts_compact_labels_and_rejects_unknown():
    data = Lamda.parse("oh2o@daniel.dat")
    assert data.line_labels[data.line_index("1_10-1_01")] == "1_1_0-1_0_1"
    with pytest.raises(KeyError):
        data.line_index("9_9_9-8_8_8")


def test_methanol_partition_function_matches_cdms():
    # CDMS entry 032504 (A + E, nuclear-spin weight 4): Q(37.5 K) = 920.96;
    # the LAMDA v=0 levels miss torsionally excited states, so 75 K is ~4% low.
    a, e = Lamda.parse("a-ch3oh.dat"), Lamda.parse("e-ch3oh.dat")
    q = 4.0 * (a.partition_function(37.5) + e.partition_function(37.5))
    assert q == pytest.approx(920.96, rel=2e-3)
    q75 = 4.0 * (a.partition_function(75.0) + e.partition_function(75.0))
    assert 0.94 * 2924.30 < q75 < 2924.30


def test_read_molecule_builds_levels_lines_and_masses():
    molecule = Lamda.read_molecule("hdo.dat")

    assert isinstance(molecule, Molecule)
    assert molecule.name == "hdo"
    assert (molecule.nlevel, molecule.ntransition) == (30, 115)
    assert molecule.levels[6].label == "2_1_1"
    assert molecule.mass == pytest.approx(19.0 * u)
    mass = 19.0 * u
    assert molecule.reduced_mass == pytest.approx(mass * m_h2o / (mass + m_h2o))
    assert molecule.collision_datasets == []                  # nothing attached unless asked
    assert molecule.metadata["collision_partners_available"] == ("p-H2", "o-H2")
    assert molecule.get_transition("2_1_1-2_1_2").nu_ul == pytest.approx(241.56155e9)
    assert Lamda.read_molecule("hdo.dat", species="HDO", reduced_mass=1.0e-26).reduced_mass == 1.0e-26


def test_collision_tables_attach_only_when_asked():
    molecule = Lamda.read_molecule("hdo.dat", collision_partners=("p-H2",))
    assert len(molecule.collision_datasets) == 435
    first = molecule.collision_datasets[0]
    assert isinstance(first, CollisionData)
    assert first.partner == "p-H2"
    assert (first.level_upper, first.level_lower) == (1, 0)
    assert first.temperatures.size == 10
    with pytest.raises(KeyError):
        Lamda.read_molecule("a-ch3oh.dat", collision_partners=("p-H2",))   # the file's code is 1, "H2"
    assert PARTNER_NAMES[4] == "e-"


def write(tmp_path, text):
    path = tmp_path / "tiny.dat"
    path.write_text(text)
    return path


TINY = """!MOLECULE
X
!WEIGHT
20.0
!NLEV
3
1 0.0 1.0 0
2 10.0 3.0 1
3 30.0 5.0 2
!NLIN
2
1 2 1 1.0e-4 299.792458 14.4
2 3 2 2.0e-4 599.584916 43.2
!NPART
1
4 X - electrons
!NCOLL
2
!NTEMP
3
!TEMPS
100 1000
10000
1 2 1 1e-7 2e-7 3e-7
2 3 2 4e-7 5e-7 6e-7
"""


def test_parser_reads_a_minimal_file_with_wrapped_temperatures(tmp_path):
    data = Lamda.parse(write(tmp_path, TINY))
    assert (data.nlevel, data.nline) == (3, 2)
    assert data.nu_ul[0] == pytest.approx(299.792458e9)
    table = data.collision_table("e-")
    assert np.array_equal(table.temperatures, [100.0, 1000.0, 10000.0])
    assert np.allclose(table.k_ul, [[1e-13, 2e-13, 3e-13], [4e-13, 5e-13, 6e-13]], atol=0.0)
    molecule = data.molecule(collision_partners=("e-",))
    assert [d.partner for d in molecule.collision_datasets] == ["e-", "e-"]


@pytest.mark.parametrize(
    "broken, message",
    [
        (TINY.replace("2 10.0 3.0 1", "4 10.0 3.0 1"), "numbered"),
        (TINY.replace("2 3 2 2.0e-4", "2 3 7 2.0e-4"), "outside"),
        (TINY.replace("1 2 1 1.0e-4", "1 2 1 -1.0e-4"), "positive"),
        (TINY.replace("100 1000", "1000 100"), "increasing"),
        (TINY.replace("2 3 2 4e-7 5e-7 6e-7\n", ""), "ends early"),
        (TINY + "junk\n", "unexpected"),
    ],
)
def test_malformed_files_fail_with_a_named_problem(tmp_path, broken, message):
    with pytest.raises(ValidationError, match=message):
        Lamda.parse(write(tmp_path, broken))


def test_lamda_molecule_runs_through_the_n_level_solver():
    # Radiation-only statistical equilibrium must thermalize all 30 HDO levels
    # to the background temperature (the radiative lines connect every level).
    molecule = Lamda.read_molecule("hdo.dat")
    ncell, T_rad = 4, 40.0
    props = np.zeros((5, ncell))
    props[ITEMP], props[IDEN], props[IVEL] = 70.0, np.geomspace(1e14, 1e8, ncell), 400.0
    props[IELE], props[ITEL] = 0.0, 1.0e4
    xbound = np.geomspace(1e4, 1e8, ncell + 1)
    coma = Coma(xcell=np.sqrt(xbound[:-1] * xbound[1:]), xbound=xbound, props=props,
                nlevel=molecule.nlevel, heliocentric_distance=1.37)
    nu = np.array([line.nu_ul for line in molecule.transitions])
    jbar = (2 * h * nu**3 / c**2) / np.expm1(h * nu / (k_B * T_rad))
    field = MeanRadiationField(np.broadcast_to(jbar, (ncell, nu.size)).copy())

    solver = StatisticalEquilibriumSolver(
        [SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption()])
    fractions = solver.solve(coma, molecule, field) / coma.total_density[:, None]

    # The lines' h nu and the level energy differences agree only to the file's
    # rounding, which leaves ~2e-6 relative departures from the Boltzmann law.
    weights = molecule.degeneracies * np.exp(-molecule.energies / (k_B * T_rad))
    assert np.allclose(fractions, weights / weights.sum(), rtol=1e-5, atol=1e-12)
