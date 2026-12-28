# LAMDA data files

Molecular data files from the Leiden Atomic and Molecular Database (LAMDA),
<https://home.strw.leidenuniv.nl/~moldata/>, downloaded unmodified on 2026-10-14.
Read them with `ComaSpec.Spectroscopy.Lamda` (`Lamda.parse`, `Lamda.read`,
`Lamda.read_molecule`); a bare file name resolves to this directory.

They are the molecules used by Salazar Manzano et al. (2026, *Nat. Astron.*,
3I/ATLAS water D/H), whose non-LTE model takes level and radiative data from LAMDA.

| file | molecule | levels | radiative lines | collision tables (LAMDA partner code) | spectroscopy / collisions |
|---|---|---:|---:|---|---|
| `hdo.dat` | HDO | 30 | 115 | p-H2 (2), o-H2 (3), 10 temperatures 5–300 K | JPL; Faure, Wiesenfeld et al. (2012) |
| `a-ch3oh.dat` | A-CH3OH, v = 0 | 256 | 1853 | H2 (1), 20 temperatures 10–200 K | CDMS; Rabli & Flower (2010) |
| `e-ch3oh.dat` | E-CH3OH, v = 0 | 256 | 2324 | H2 (1), 20 temperatures 10–200 K | CDMS; Rabli & Flower (2010) |
| `ph2o@daniel.dat` | para-H2O | 45 | 158 | p-H2 (2), o-H2 (3), 16 temperatures | JPL / H. Müller; Daniel et al. (2011), Dubernet et al. (2009) |
| `oh2o@daniel.dat` | ortho-H2O | 45 | 158 | p-H2 (2), o-H2 (3), 16 temperatures | JPL / H. Müller; Daniel et al. (2011), Dubernet et al. (2009) |

Lines of interest for 3I/ATLAS: HDO `2_1_1-2_1_2` (241.561550 GHz), para-H2O
`3_1_3-2_2_0` (183.310087 GHz), A/E-CH3OH `5_K-4_K` (241.7–241.9 GHz) and
`4_K-3_K` (193.4–193.5 GHz).

## File format

Plain text, described by LAMDA at
<https://home.strw.leidenuniv.nl/~moldata/molformat.html>. The values come in a
fixed order, each block under a comment line starting with `!`. The start of
`hdo.dat`, its first collision table, and where the second begins (`...` marks
rows left out):

```
!MOLECULE
HDO
!MOLECULAR WEIGHT
19.0
!NUMBER OF ENERGY LEVELS
30
!LEVEL + ENERGIES(cm^-1) + WEIGHT + J, Ka, Kc
  1         0.000000        1.0      0_0_0
  2        15.508200        3.0      1_0_1
...
!NUMBER OF RADIATIVE TRANSITIONS
115
!TRANS + UP + LOW + EINSTEINA(s^-1) + FREQ(GHz) + E_u(K)
  1    2    1      1.692e-04         464.924520     22.3
...
!NUMBER OF COLL PARTNERS
2
!COLLISIONS BETWEEN
2 HDO - para-H2, Faure, Wiesenfeld et al. (2012)
!NUMBER OF COLL TRANS
435
!NUMBER OF COLL TEMPS
10
!COLL TEMPS
     5.0    10.0    15.0    20.0    30.0    50.0   100.0   150.0   200.0   300.0
!TRANS + UP + LOW + COLLRATES(cm^3 s^-1)
    1   2   1  1.22E-11  1.34E-11  1.31E-11  1.24E-11  1.08E-11  8.35E-12  6.59E-12  7.95E-12  9.81E-12  1.19E-11
...
!COLLISIONS BETWEEN
3 HDO - ortho-H2, Faure, Wiesenfeld et al. (2012)
...
```

* **Header.** Molecule name and molecular weight [amu].
* **Energy levels.** Level number from 1, energy [cm⁻¹], statistical weight,
  quantum numbers. The other tables refer to levels by this number.
* **Radiative transitions.** Transition number, upper level, lower level,
  `A_ul` [s⁻¹], frequency [GHz], upper-level energy [K]. LAMDA treats the
  columns after `A_ul` as optional; the reader needs the frequency.
* **Collision partners.** The number of partners, then one block for each: the
  partner code (1 H2, 2 para-H2, 3 ortho-H2, 4 electrons, 5 H, 6 He, 7 H⁺) and
  reference, the number of transitions, the number of temperatures, the
  temperatures [K], and one row per transition: transition number, upper level,
  lower level, and the downward rate coefficient `k_ul` [cm³ s⁻¹] at each
  temperature.

The reader skips the `!` lines, so their wording may differ between files, but
the order may not. `Lamda.parse` returns level numbers from 0, frequencies in Hz
and `k_ul` in m³ s⁻¹.

## Notes for use in a coma

* **Energy zero.** Ortho-H2O energies are measured from the para-H2O ground
  state (1_01 at 23.79 cm⁻¹) and E-CH3OH from the A-CH3OH ground state (7.9 K),
  as in the files. Level ratios within one molecule do not depend on it.
* **Collision partners.** All tables are for H2 (or electrons in other LAMDA
  files). Water, the dominant collider in a coma, is not in LAMDA, so
  `read_molecule` attaches no collision table unless asked. The CH3OH files use
  partner code 1 (H2) although the description says para-H2.
* **Frequencies vs. energies.** `nu_ul` comes from the line list; level
  energies are rounded in the files, so `h nu_ul` and `E_upper − E_lower`
  differ by up to 1.7 % for the lowest-frequency CH3OH lines (1–2.5 GHz) and
  by < 0.1 % elsewhere.

When using these data, cite LAMDA — Schöier, F. L., van der Tak, F. F. S.,
van Dishoeck, E. F., & Black, J. H. 2005, A&A, 432, 369; van der Tak, F. F. S.,
Lique, F., Faure, A., Black, J. H., & van Dishoeck, E. F. 2020, Atoms, 8, 15 —
and the original sources listed above.
