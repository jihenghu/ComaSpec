# Photodestruction rates

Photodissociation and photoionization rate coefficients of coma molecules, one
file per molecule, from

> Huebner, W. F. & Mukherjee, J. (2015), *Photoionization and photodissociation
> rates in solar and blackbody radiation fields*, Planet. Space Sci. 106, 11–45,
> doi:10.1016/j.pss.2014.11.022

Read them with `ComaSpec.Spectroscopy.Photorates`:

```python
from ComaSpec.Spectroscopy import Photorates
from ComaSpec.Profiles.DensityProfile import DensityProfile

Photorates.available()                       # ['ch3oh', 'co', ...]
Photorates.rate("H2O", activity="active")    # total at 1 au [s^-1]
Photorates.read("H2O").branches              # every branch
DensityProfile.from_photorates("CH3OH", activity="active")   # Haser beta
```

## Files

| file | molecule | HM2015 table | branches | total, quiet Sun [s⁻¹] | total, active Sun [s⁻¹] |
|---|---|---|---:|---:|---:|
| `h2o.dat` | H2O | 4 | 7 | 1.206e-5 | 2.203e-5 |
| `ch3oh.dat` | CH3OH | 7 | 5 | 1.138e-5 | 2.076e-5 |
| `co.dat` | CO, ground state X¹Σ⁺ | 3 | 5 | 7.49e-7 | 1.88e-6 |
| `co2.dat` | CO2 | 4 | 7 | 2.02e-6 | 4.76e-6 |
| `hcn.dat` | HCN | 4 | 2 | 1.31e-5 | 3.24e-5 |
| `h2co.dat` | H2CO | 5 | 6 | 2.15e-4 | 2.29e-4 |
| `nh3.dat` | NH3 | 5 | 8 | 1.77e-4 | 1.99e-4 |
| `h2s.dat` | H2S | 4 | 4 | 3.21e-4 | 3.68e-4 |
| `oh.dat` | OH, the "(exp)" entry | 3 | 4 | 2.01e-5 | 3.41e-5 |

Notes:

* **OH.** HM2015 give two OH entries, computed from theoretical and from
  experimental cross sections; `oh.dat` holds the experimental one. The
  theoretical totals are 7.49e-6 (quiet) and 9.50e-6 (active). Neither includes
  the dependence of OH photodissociation on the heliocentric velocity.
* **CO.** Only the ground state X¹Σ⁺; the table also lists the excited a³Π state.
* **Isotopologues** are not in HM2015. The reader does not map them: for HDO,
  ask for `"H2O"` explicitly if its rate is to be used.

## Meaning of the numbers

* Rate coefficients at 1 au from the Sun with no dilution, in s⁻¹. At
  heliocentric distance r_h they scale as r_h⁻², which `DensityProfile` applies.
* **Quiet Sun** and **Active Sun** are the HM2015 columns for the solar
  spectrum at solar minimum and maximum. The blackbody columns are not copied.
* The **total** photodestruction rate, the β of a Haser profile, is the sum over
  all branches of a file. `Photorates.rate(..., processes=...)` can restrict the
  sum to `dissociation`, `ionization` or `dissociative_ionization`.
* Only the rates (first entry of each HM2015 row) are copied, not the average
  excess energies (second entry).

## File format

Plain text. A line starting with `!` opens a section; blank lines are ignored.

```
! SPECIES
H2O
! SOURCE
Huebner & Mukherjee (2015), Planet. Space Sci. 106, 11-45, doi:10.1016/j.pss.2014.11.022, Table 4 (triatomic)
! UNITS
rate coefficient at 1 au, no dilution [s^-1]
! NUMBER OF BRANCHES
7
! PRODUCTS  PROCESS                  QUIET_SUN  ACTIVE_SUN
H+OH        dissociation             1.03e-5    1.76e-5
H2+O(1D)    dissociation             5.97e-7    1.48e-6
...
```

* `PRODUCTS` has no spaces: products are joined by `+`, an ion charge is
  written `(+)`, and the free electron is `e`, e.g. `OH(+)+H+e`.
* `PROCESS` is one of `dissociation`, `ionization`, `dissociative_ionization`.
* The number of rows after the header must equal `NUMBER OF BRANCHES`.
* Totals are not stored; the reader sums the branches.

## How the files were made and checked

Each row was typed from the HM2015 PDF (tables 3, 4, 5 and 7) and checked
against the PDF text extracted in two layouts, and checked again row by row
against images of the tables in the review of PR #29. In the extracted text the
minus sign of an exponent is lost: `1:03ð 5Þ` means 1.03 × 10⁻⁵; the reader
rejects any rate of 1 s⁻¹ or more for that reason. The totals of all nine files,
summed from the paper's rows, are tested in `ComaSpec/Tests/Unit/test_photorates.py`.

## Adding a molecule

The files cover common coma gases only. If you need another molecule:

1. Look it up in Huebner & Mukherjee (2015), tables 1–10 (or the PHIDRATES
   database, <https://phidrates.space.swri.edu>, which the paper describes).
2. Copy an existing file to `<molecule>.dat`, lower case (e.g. `so2.dat`), and
   enter every branch with its quiet- and active-Sun rate in the format above.
   Set `NUMBER OF BRANCHES`, write the molecule in `SPECIES` as in the file
   name (case aside), and give the paper and table (or PHIDRATES) in `SOURCE`.
3. Check each value against the source, add the molecule's quiet and active
   totals, summed from the source's rows, to `TOTALS` in
   `ComaSpec/Tests/Unit/test_photorates.py`, then run that file: it parses every
   file in this folder, so a malformed file or a wrong total fails.
4. Add a row to the table above.

When using these data, cite Huebner & Mukherjee (2015).
