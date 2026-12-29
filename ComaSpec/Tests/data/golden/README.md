# Golden results

Results of the fixed models in `ComaSpec/Tests/golden_cases.py`, one `.npz` per
case, computed with the model code of v1.0.0. `Tests/Integration/test_golden.py`
runs every case again and compares, so a refactoring that changes a number fails.

| case | what it covers |
|---|---|
| `reflecting_nucleus_local_ep` | seven-level ortho-H2O at 3.5 AU, 100 cells, nucleus of emissivity 0.9, Local EP; MIRO 557 GHz from 100 km |
| `reflecting_nucleus_spherical` | the same with the spherical Λ solver |
| `overlapping_methanol` | A-CH3OH near 241.8 GHz in LTE, two lines 1 kHz apart, optically thick; ALMA Band 6 |

## Contents

Arrays are named `input_*` (grid, coma, line data), `state_*` (`jBar`, `Λ*`,
rates, or the line opacity and emission) and `result_*` (populations, `T_ex`,
spectra). When a test fails, the first group that differs shows where to look.
`provenance` is a JSON string with the version, the commit of the model code
(`model_commit`), the iteration tolerance and the Python, NumPy and SciPy versions.
Files written from now on also record the commit of `golden_cases.py` (`cases_commit`).
The `model_commit` of the three files above is 2669a0c, which differs from the v1.0.0
tag only in `ComaSpec/data/lamda/README.md`.

The non-LTE iterations are converged to 1e-12. The comparison allows 1e-10,
relative to each entry, or to the peak for line spectra (`result_ta`,
`result_flux_density`), whose wings go to zero. `state_jBar` is compared to 1e-10 of
the peak of each line, and each entry to 1e-6: far from the nucleus it falls to 1e-11
of the peak, where round-off depends on the NumPy version and the CPU. The data types
must match too.

## Replacing a file

A golden result shows that the numbers have not changed, not that they are right.
Never replace a file to make a refactoring pass. Replace one only when the physics
or the numerics change on purpose. The new file goes in the same pull request as that
change, with no refactoring in it. The description says what changed and gives the
largest difference per array, which `pytest -s ComaSpec/Tests/Integration/test_golden.py`
prints; run it before replacing the file. Add the pull request number to the table above.

```bash
python -m ComaSpec.Tests.make_golden CASE --force
```
