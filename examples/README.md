# ComaSpec examples

Runnable, end-to-end examples of the ComaSpec pipeline.

| directory | content |
|---|---|
| `tutorials/` | one step of the pipeline at a time; start here |
| `validation/` | solvers compared with each other |
| `papers/` | reproductions of published results, one directory per paper |

## Numbering

Notebooks start with a number so that a directory lists them in reading order.

- In `tutorials/` the number is a unit: the tens digit is the stage of the pipeline, the units
  digit the order within it. A new notebook takes the next free number in its stage.
- In `validation/` and in each `papers/` directory the number is the reading order.
- Helper modules and data files (`lee2011.py`, `*.csv`) have no number.

| unit | stage | notebooks |
|---|---|---|
| 1x | the coma | `11` |
| 2x | line profile and optics | `21`-`23` |
| 3x | excitation: rates, statistical equilibrium, non-LTE | `31`-`33` |
| 4x | synthetic observations | `40`-`42` |

## `tutorials/`

- `11_make_coma.ipynb` — build the coma state from the profile models
- `21_line_profile.ipynb` — the Gaussian local line profile
- `22_line_optics.ipynb` / `23_line_optics_nonLTE.ipynb` — emissivity, opacity, `S_ν`, `T_ex`
  for an LTE and for an imposed non-LTE coma
- `31_rates_water.ipynb` — the excitation mechanisms, the rate matrix, and statistical
  equilibrium for ortho-H₂O 557 GHz
- `32_statistical_equilibrium.ipynb` — `StatisticalEquilibriumSolver`: batched per-cell
  populations from a mechanism list and `jBar`, the two-level closed-form check, the
  response to `jBar`, and a three-level density sweep from the radiative limit to LTE
- `33_nonLTE_water_vs_production_rate.ipynb` — `NonLTESolver`: the converged non-LTE solution
  for ortho-H₂¹⁶O 557 GHz at Q = 10²⁶–10³⁰ s⁻¹, the excitation structure (`T_ex`, upper-level
  fraction, `⟨β⟩`, `jBar`), which mechanism makes which feature, how the thermalization
  radius scales with Q and how much of that is radiative trapping, what plain Λ-iteration
  costs as the line thickens, and the same controller driven by either RT solver
- `40_first_spectrum.ipynb` — start here for spectra: the shortest way from a coma to a
  spectrum, then the same spectrum redone by hand from the lines of sight, non-LTE in place of
  LTE, and an observer inside the coma; every step written out line by line
- `41_spectrum_alma.ipynb` — `ALMAInstrument` and `SphericalFormalSolver`: HDO 241.56 GHz in
  3I/ATLAS from a distant observer; the restoring beam, the Hanning channel response, the lines
  of sight the beam asks for, the Jy/beam spectrum in LTE and non-LTE, and what
  `flux_recovery` and `velocity_offset` change
- `42_spectrum_miro.ipynb` — `MIROInstrument`: ortho-H₂O 557 GHz in a 67P-like coma seen
  from inside it; the eight CTS bands and their rest frequencies, `ta` and `ta_continuum` from
  10 to 10⁴ km, a beam turned off the nucleus, the beam efficiency and the error beam

`Lee11_au25_tmp.csv` and `Lee11_au25_vel.csv` are read by `23_line_optics_nonLTE.ipynb`.

## `validation/`

[`validation/README.md`](validation/README.md) summarizes what these notebooks show: where the
local escape probability holds, when to use the spherical Λ solver, and what ALI gains.

- `01_LocalEP_vs_spherical_lambda.ipynb` — the population-coupling RT solvers: the physics of
  local (Sobolev) escape probability and the spherical Λ-operator solver, `jBar` and `Λ_ij` on the same
  coma, a homologous-flow check where Sobolev is exact, where and why the two differ, and
  the converged `T_ex` from each, the nucleus boundary, and a DISORT cross-check of the
  spherical Λ solver
- `02_LocalEP_SphericalLambda_SphericalDisort.ipynb` — the three radiation-field solvers side by
  side: `jBar`, cost and transmission on one coma, the split of their differences into
  physics (local vs. spherical) and numerics (DISORT vs. analytic integration, shared
  direction quadrature), a radiative nucleus, populations converged with each, and what the
  non-scattering DISORT cross-check refuses

- `03_ali_convergence.ipynb` — accelerated Λ-iteration against plain Λ-iteration for the
  seven-level Lee et al. (2011) water model at 3.5, 2.5 and 1.3 AU under both solvers: true error
  against a 1e-10 reference per iteration and per wall time, residual vs true error, iterations,
  times and speed-ups, `jBar_eff` clips, the 557 GHz `T_ex` of the common fixed point, and the
  answer to issue #5. It only reads the cache in `ali_convergence/`, written by
  `ali_convergence.py` (`RECOMPUTE = True` reruns it)

`01` and `02` need the optional `pydisort` and `torch` packages (`pip install -e ".[disort]"`).

## `papers/Lee2011_67P/`

- `lee2011.py` — what the notebooks share: the three comae (parameters, velocity and
  temperature profiles, `build_coma`), the seven-level ortho-H₂O molecule with the Buffa et al.
  power-law collisions (`seven_level_water`), and the values read from Lee et al. Figs. 5–8
- `01_seven_level.ipynb` — Lee et al. (2011) 67P at 1.3, 2.5 and 3.5 AU with the seven
  lowest ortho-H₂O levels: the coma (Figs. 1–2), power-law fits to the Buffa et al. H₂O–H₂O
  cross-sections of all nine lines, Zakharov et al. solar pumping, the non-LTE iteration history,
  and the converged 1₁₀→1₀₁ rates (Fig. 5), populations (Fig. 3) and `T_ex` (Figs. 4, 6), with
  `T_ex`(1₁₀–1₀₁) compared with values read from the paper
- `02_two_level_beta_comparison.ipynb` — the same three 67P cases with the two-level `Water()`, comparing
  two H₂O–H₂O power laws against points read from Lee et al. Figs. 5 and 6: the Buffa et al.
  table fit (`"buffa2000_fit"`, β = −1.00) and the same power law with β = −0.17 (`"lee2011"`),
  the shallow end of the range Lee et al. quote

- `03_seven_level_line_profiles.ipynb` — Lee et al. Figs. 7 and 8 with `MIROInstrument`: the
  557 GHz antenna temperature looking at the nucleus from 10 to 10⁵ km, and at 100 km with the
  beam turned off the limb, next to values read from the paper; why the continuum off the
  limb differs, and what the absorption at 3.5 AU says about the ortho share

All three model the ortho-H₂O as 3/4 of the water (`OPR = 3` in `lee2011.py`), with the total
water as the collision partner.

## `papers/Lee2015_67P/`

- `data/` — the MIRO 556.936 GHz H₂O spectrum of 2014-08-07 10:00–10:10 UTC (15 co-added
  L4 records, beam on the nucleus) with its submm and mm continuum and geometry, and
  `prepare_data.py`, which builds it from the PDS volume; see `data/README.md`
- `01_single_spectrum_retrieval.ipynb` — the Lee et al. (2015) five-parameter retrieval
  (production rate, two temperature coefficients, terminal velocity and its scale length) from
  that one spectrum, by optimal estimation with Levenberg–Marquardt, run four times: Local EP
  and spherical Λ, each with plain iteration and with ALI. It compares the retrieved states and
  their uncertainties, the fit, and the cost of each retrieval, and ends with the ALI speed-up
  figure. It only reads the cache in `single_spectrum/`, written by `single_spectrum.py`
  through `run_retrievals.py` (`RECOMPUTE = True` reruns it, about four hours)

## `papers/Manzano2026_3I/`

- `data/` — the ALMA ACA Band 6 spectrum at the nucleus of 3I/ATLAS on 4 November 2025
  (spectral windows 28 and 30, Jy/beam) with its beam, channels and noise, and `prepare_data.py`,
  which extracts it from the image cubes; see `data/README.md`
- `01_band6_forward_model.ipynb` — one forward model of the HDO 241.56 GHz line and the CH₃OH
  5_K–4_K lines with the best-fit parameters of Salazar Manzano et al. (2026), compared with the
  observed spectrum. It explains the coma (2 km to 10⁶ km in 100 shells), the 68 lines of sight
  that sample the beam and the channel response, and times one forward model with Local EP,
  with and without ALI (one forward model takes about 30 s on four cores, the whole notebook,
  seven forward models, about 3½ minutes; the methanol needs the 18 MB PSG file, which
  `Psg` downloads on first use)

## Running them

The notebooks need matplotlib and JupyterLab (`pip install -e ".[examples]"`). Run a notebook
from the directory it lives in. It puts the repository root on `sys.path`, so ComaSpec itself
need not be installed:

```bash
cd examples/tutorials && jupyter lab 31_rates_water.ipynb
cd examples/papers/Lee2011_67P && jupyter lab 01_seven_level.ipynb
```

Before committing a notebook, restart the kernel and run all cells in order.
