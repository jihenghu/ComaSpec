# Golden results

Results of the fixed models in `ComaSpec/Tests/golden_cases.py`, one `.npz` per
case, computed with the model code of v1.0.0 unless the table says that it was replaced. `Tests/Integration/test_golden.py`
runs every case again and compares, so a refactoring that changes a number fails.

| case | what it covers |
|---|---|
| `two_level_water_lte` | two-level ortho-H2O in the 3.5 AU coma of Lee et al. (2011), 100 cells, LTE; MIRO 557 GHz from 100 km |
| `two_level_water_local_ep` | the same, non-LTE with Local EP |
| `lee2011_3p5au_local_ep` | seven-level ortho-H2O of Lee et al. (2011) at 3.5 AU, 200 cells, black nucleus, Local EP; MIRO 557 GHz from 10, 100 and 1000 km, on the nucleus and one beam width off the limb |
| `lee2011_2p5au_local_ep` | the same at 2.5 AU |
| `lee2011_1p3au_local_ep` | the same at 1.3 AU |
| `lee2011_3p5au_spherical` | the same at 3.5 AU with the spherical Λ solver, 100 cells |
| `atlas_hdo_lte` | HDO in 3I/ATLAS, 30 levels, 100 cells, LTE; ALMA 241.56 GHz. Replaced in #58 |
| `atlas_hdo_local_ep` | the same, non-LTE with Local EP (16 directions), thermalizing collisions and PSG pumping. Replaced in #58 |
| `reflecting_nucleus_local_ep` | seven-level ortho-H2O at 3.5 AU, 100 cells, nucleus of emissivity 0.9, Local EP; MIRO 557 GHz from 100 km. Replaced in #61 |
| `reflecting_nucleus_spherical` | the same with the spherical Λ solver. Replaced in #61 |
| `overlapping_methanol` | A-CH3OH near 241.8 GHz in LTE, two lines 1 kHz apart, optically thick; ALMA Band 6 |

In #58 the radius along a ray near the nucleus became more accurate, which matters when the
outer boundary is very far away. Only `result_flux_density` of the two `atlas_hdo_*` files changed,
by 1.2e-10 and 1.4e-10 of the peak.

In #61 the nucleus also reflects the coma emission in the spectrum, as it already did in the
population solve. Only `result_ta` of the two `reflecting_nucleus_*` files changed, by up to
+3.3 K and +3.4 K on the red side (2.9 % and 3.0 % of the peak); the other arrays agree to round-off.

## Contents

Arrays are named `input_*` (grid, coma, line data), `state_*` (`jBar`, `Λ*`,
rates, or the line opacity and emission) and `result_*` (populations, `T_ex`,
spectra). When a test fails, the first group that differs shows where to look.
`provenance` is a JSON string with the version, the commit of the model code
(`model_commit`), the iteration tolerance and the Python, NumPy and SciPy versions.
All files but `overlapping_methanol` also record the commit of `golden_cases.py`
(`cases_commit`). Commits that are not in `main` are reachable through the pull request that
wrote the file: #38, or the one in the table. The `model_commit` of `overlapping_methanol`
is 2669a0c, which differs from the v1.0.0 tag only in `ComaSpec/data/lamda/README.md`.

The spectra of the `lee2011_*` cases are `(view, channel)`: the three distances on the
nucleus, then the same three off the limb.

The non-LTE iterations are converged to 1e-12. The comparison allows 1e-10,
relative to each entry, or to the peak of each spectrum for line spectra (`result_ta`,
`result_flux_density`), whose wings go to zero. `state_jBar` and
`state_lambda_star` are compared to 1e-10 of the peak of each line, and each entry to 1e-6.
Their smallest entries carry round-off that depends on the NumPy version and the CPU: far
from the nucleus `jBar` falls to 1e-11 of its peak, and `Λ*` in Local EP
depends on `dv/dr`, which is only round-off where the outflow has reached its terminal
speed; it also goes through zero where a line becomes inverted. The data types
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
