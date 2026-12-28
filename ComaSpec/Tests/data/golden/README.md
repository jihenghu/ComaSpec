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
`provenance` is a JSON string with the version, the commit of the model code, the
iteration tolerance and the Python, NumPy and SciPy versions.

The non-LTE iterations are converged to 1e-12. The comparison allows 1e-10,
relative to each entry, or to the peak for line spectra (`result_ta`,
`result_flux_density`), whose wings go to zero.

## Replacing a file

A golden result shows that the numbers have not changed, not that they are right.
Never replace a file to make a refactoring pass. Replace one only when the physics
or the numerics change on purpose, in a pull request of its own that says what
changed and by how much:

```bash
python -m ComaSpec.Tests.make_golden CASE --force
```
