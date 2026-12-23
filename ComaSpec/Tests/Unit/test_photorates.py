import math

import numpy as np
import pytest

from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Spectroscopy import Photorates

pytestmark = pytest.mark.unit

# Totals summed from the rows of Huebner & Mukherjee (2015) [s^-1 at 1 au],
# (quiet Sun, active Sun); checked against the paper in the review of PR #29.
TOTALS = {
    "h2o": (1.205635e-5, 2.20318e-5),
    "ch3oh": (1.1381e-5, 2.0764e-5),
    "co": (7.492e-7, 1.8796e-6),
    "co2": (2.0210e-6, 4.7589e-6),
    "hcn": (1.3051e-5, 3.242e-5),
    "h2co": (2.15121e-4, 2.28901e-4),
    "nh3": (1.767405e-4, 1.991344e-4),
    "h2s": (3.207836e-4, 3.67717e-4),
    "oh": (2.0086e-5, 3.4053e-5),
}


@pytest.mark.parametrize("species", Photorates.available())
def test_every_bundled_file_parses(species):
    table = Photorates.read(species)
    assert table.branches
    assert table.source
    assert table.species.lower() == species
    for b in table.branches:
        assert " " not in b.products


def test_bundled_species():
    # a subset check, so that adding a molecule (README) does not break it
    assert set(TOTALS) <= set(Photorates.available())
    assert Photorates.read("h2o.dat") == Photorates.read("H2O")


@pytest.mark.parametrize("species", sorted(TOTALS))
def test_totals(species):
    quiet, active = TOTALS[species]
    assert math.isclose(Photorates.rate(species, "quiet"), quiet, rel_tol=1e-12)
    assert math.isclose(Photorates.rate(species.upper(), "active"), active, rel_tol=1e-12)


def test_process_selection_adds_up():
    parts = [Photorates.rate("h2o", "active", p)
             for p in ("dissociation", "ionization", "dissociative_ionization")]
    assert math.isclose(sum(parts), Photorates.rate("h2o", "active"), rel_tol=1e-12)
    assert math.isclose(parts[0], 1.76e-5 + 1.48e-6 + 1.91e-6, rel_tol=1e-12)


def test_unknown_species_and_arguments():
    with pytest.raises(KeyError, match="HM2015|Huebner"):
        Photorates.rate("HDO")
    with pytest.raises(ValueError):
        Photorates.rate("h2o", activity="minimum")
    with pytest.raises(ValueError):
        Photorates.rate("h2o", processes="photolysis")
    with pytest.raises(ValueError, match="empty"):
        Photorates.rate("h2o", processes=[])


def test_process_generator_and_missing_branch():
    gen = (p for p in ["ionization"])
    assert Photorates.rate("h2o", "quiet", gen) == 3.31e-7
    assert Photorates.rate("hcn", processes="dissociative_ionization") == 0.0


def _bad(tmp_path, old, new):
    text = Photorates.path("oh").read_text()
    assert old in text
    path = tmp_path / "bad.dat"
    path.write_text(text.replace(old, new, 1))
    return path


@pytest.mark.parametrize("old, new, match", [
    ("1.20e-5", "1.20e5", "lost minus sign"),
    ("1.37e-5", "1.37e5", "lost minus sign"),
    ("1.20e-5", "inf", "lost minus sign"),
    ("1.20e-5", "-1.20e-5", r"\[0, 1\)"),
    ("1.20e-5", "1.20x", "must be numbers"),
    ("dissociation", "photolysis", "unknown process"),
    ("O(3P)+H     dissociation", "O(3P) +H     dissociation", "4 columns"),
    ("O(1S)+H", "O(3P)+H", "appears twice"),
    ("! NUMBER OF BRANCHES\n4", "! NUMBER OF BRANCHES\nfour", "integer"),
    ("! NUMBER OF BRANCHES\n4", "! NUMBER OF BRANCHES\n5", "NUMBER OF BRANCHES"),
    ("! UNITS\nrate coefficient at 1 au, no dilution [s^-1]\n", "", "missing"),
    ("[s^-1]", "[d^-1]", "s\\^-1"),
    ("[s^-1]", "[days^-1]", "s\\^-1"),
    ("! SOURCE", "! SPECIES\nOH\n! SOURCE", "appears twice"),
    ("! NUMBER OF BRANCHES\n4\n", "! NUMBER OF BRANCHES\n", "missing or empty"),
    ("! PRODUCTS  PROCESS", "! BRANCHES  PROCESS", "PRODUCTS"),
    ("QUIET_SUN  ACTIVE_SUN", "ACTIVE_SUN  QUIET_SUN", "column header"),
    ("! SOURCE", "!", "empty"),
])
def test_malformed_files_are_rejected(tmp_path, old, new, match):
    with pytest.raises(ValueError, match=match):
        Photorates.read(_bad(tmp_path, old, new))


def test_species_must_match_a_bundled_file_name(tmp_path, monkeypatch):
    import sys

    module = sys.modules["ComaSpec.Spectroscopy.Photorates"]   # the module, not the class

    path = tmp_path / "so2.dat"
    path.write_text(Photorates.path("oh").read_text())   # still says OH
    monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match="does not match the file name"):
        Photorates.read(path)


def test_paths_never_fall_back_to_bundled_files(tmp_path):
    for missing in (tmp_path / "h2o.dat", "no/such/dir/h2o.dat", "15N/nh3"):
        with pytest.raises(KeyError):
            Photorates.read(missing)
    own = tmp_path / "H2O.DAT"
    own.write_text(Photorates.path("h2o").read_text().replace("1.03e-5", "2.00e-5"))
    assert Photorates.read(own).rate() != Photorates.rate("h2o")
    for name in ("h2o.dat", "H2O.DAT", "H2O"):
        assert Photorates.read(name) == Photorates.read("h2o")

def test_density_profile_from_photorates():
    profile = DensityProfile.from_photorates("CH3OH", activity="active")
    reference = DensityProfile(beta=Photorates.rate("ch3oh", "active"))
    r = np.geomspace(1e3, 1e8, 20)
    kw = dict(production_rate=1e27, heliocentric_distance=1.37)
    np.testing.assert_array_equal(profile.evaluate(r, 400.0, **kw),
                                  reference.evaluate(r, 400.0, **kw))
    ion = DensityProfile.from_photorates("CH3OH", "active", processes="ionization")
    assert ion.beta == Photorates.rate("ch3oh", "active", "ionization") == 1.02e-6
