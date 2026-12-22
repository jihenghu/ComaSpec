import math

import numpy as np
import pytest

from ComaSpec.Profiles.DensityProfile import DensityProfile
from ComaSpec.Spectroscopy import Photorates

pytestmark = pytest.mark.unit

# Totals summed by hand from Huebner & Mukherjee (2015) [s^-1 at 1 au].
TOTALS = {
    "h2o": (1.205635e-5, 2.20318e-5),
    "ch3oh": (1.1381e-5, 2.0764e-5),
}


@pytest.mark.parametrize("species", Photorates.available())
def test_every_bundled_file_parses(species):
    table = Photorates.read(species)
    assert table.branches
    assert "Huebner & Mukherjee (2015)" in table.source
    for b in table.branches:
        assert " " not in b.products
        assert b.quiet > 0.0 and b.active > 0.0


def test_bundled_species():
    assert Photorates.available() == [
        "ch3oh", "co", "co2", "h2co", "h2o", "h2s", "hcn", "nh3", "oh"]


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


def test_branch_count_must_match(tmp_path):
    path = Photorates.path("oh")
    text = path.read_text().replace("! NUMBER OF BRANCHES\n4", "! NUMBER OF BRANCHES\n5")
    bad = tmp_path / "bad.dat"
    bad.write_text(text)
    with pytest.raises(ValueError, match="NUMBER OF BRANCHES"):
        Photorates.read(bad)


def test_density_profile_from_photorates():
    profile = DensityProfile.from_photorates("CH3OH", activity="active")
    reference = DensityProfile(beta=Photorates.rate("ch3oh", "active"))
    r = np.geomspace(1e3, 1e8, 20)
    kw = dict(production_rate=1e27, heliocentric_distance=1.37)
    np.testing.assert_array_equal(profile.evaluate(r, 400.0, **kw),
                                  reference.evaluate(r, 400.0, **kw))
