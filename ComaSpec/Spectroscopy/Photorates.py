"""Photodestruction rates of coma molecules, bundled from Huebner & Mukherjee (2015).

One file per molecule lives in ``ComaSpec/data/photorates/`` (``h2o.dat``,
``ch3oh.dat``, ...); the format and how to add a molecule are described in the
README of that folder. Each file lists every photo branch (dissociation,
ionization, dissociative ionization) with its rate coefficient at 1 au for the
quiet and the active Sun. The total rate is the sum over branches; it scales
with heliocentric distance as r_h^-2, as `DensityProfile` does.

    >>> from ComaSpec.Spectroscopy import Photorates
    >>> round(Photorates.rate("H2O", activity="active"), 9)   # s^-1 at 1 au
    2.2032e-05
"""

from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "photorates"

ACTIVITIES = ("quiet", "active")
PROCESSES = ("dissociation", "ionization", "dissociative_ionization")


@dataclass(frozen=True)
class PhotoBranch:
    """One photo branch: products, process and the rates at 1 au [s^-1]."""

    products: str
    process: str
    quiet: float
    active: float


@dataclass(frozen=True)
class PhotorateTable:
    """All branches of one molecule, as read from its file."""

    species: str
    source: str
    branches: tuple

    def rate(self, activity="quiet", processes="all"):
        """Total rate at 1 au [s^-1], summed over the selected branches."""
        if activity not in ACTIVITIES:
            raise ValueError(f"activity must be one of {ACTIVITIES}, got {activity!r}")
        if processes == "all":
            processes = PROCESSES
        elif isinstance(processes, str):
            processes = (processes,)
        unknown = set(processes) - set(PROCESSES)
        if unknown:
            raise ValueError(f"unknown process {sorted(unknown)}; choose from {PROCESSES}")
        return float(sum(getattr(b, activity) for b in self.branches if b.process in processes))


def _sections(path):
    sections, key = {}, None
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("!"):
            key = line[1:].split()[0].upper()
            sections[key] = []
        elif key is None:
            raise ValueError(f"{path}: data before the first '!' section header")
        else:
            sections[key].append(line)
    return sections


class Photorates:
    """Reader for the bundled photodestruction-rate files."""

    DATA_DIR = DATA_DIR

    @staticmethod
    def available():
        """Species with a bundled file, as file stems (``"h2o"``, ``"ch3oh"``, ...)."""
        return sorted(p.stem for p in DATA_DIR.glob("*.dat"))

    @staticmethod
    def path(species):
        """File of a species (case ignored), or any existing path given as is."""
        path = Path(species)
        if path.suffix == ".dat" and path.exists():
            return path
        bundled = DATA_DIR / f"{str(species).lower()}.dat"
        if bundled.exists():
            return bundled
        raise KeyError(
            f"no photorate file for {species!r}; bundled: {Photorates.available()}. "
            f"To add one, copy the format of an existing file in {DATA_DIR} "
            "(see its README.md) and enter the branches from Huebner & Mukherjee (2015)."
        )

    @staticmethod
    def read(species):
        """Parse one file into a `PhotorateTable`."""
        path = Photorates.path(species)
        s = _sections(path)
        for key in ("SPECIES", "SOURCE", "UNITS", "NUMBER", "PRODUCTS"):
            if key not in s:
                raise ValueError(f"{path}: missing '! {key}...' section")
        n = int(s["NUMBER"][0])
        rows = s["PRODUCTS"]
        if len(rows) != n:
            raise ValueError(f"{path}: NUMBER OF BRANCHES is {n} but {len(rows)} rows follow")
        branches = []
        for row in rows:
            parts = row.split()
            if len(parts) != 4:
                raise ValueError(f"{path}: expected 4 columns, got {row!r}")
            products, process, quiet, active = parts
            if process not in PROCESSES:
                raise ValueError(f"{path}: unknown process {process!r} in {row!r}")
            q, a = float(quiet), float(active)
            if not (q >= 0.0 and a >= 0.0):
                raise ValueError(f"{path}: rates must be non-negative in {row!r}")
            branches.append(PhotoBranch(products, process, q, a))
        return PhotorateTable(s["SPECIES"][0], " ".join(s["SOURCE"]), tuple(branches))

    @staticmethod
    def rate(species, activity="quiet", processes="all"):
        """Total photodestruction rate at 1 au [s^-1] of a bundled species.

        ``activity`` is ``"quiet"`` or ``"active"`` (the Sun). ``processes`` is
        ``"all"`` or one or more of ``"dissociation"``, ``"ionization"``,
        ``"dissociative_ionization"``. Isotopologues are not mapped: for HDO
        pass ``"H2O"`` explicitly if its rate is to be used.
        """
        return Photorates.read(species).rate(activity, processes)
