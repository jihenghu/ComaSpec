# ComaSpec examples

Runnable, end-to-end examples of the ComaSpec pipeline. These are populated as the
implementation lands.

| directory | content |
|---|---|
| `tutorials/` | one step of the pipeline at a time; start here |
| `validation/` | solvers compared with each other |
| `papers/` | reproductions of published results, one directory per paper |

## `tutorials/`

In pipeline order:

- `make_coma.ipynb` — build the coma state from the profile models
- `line_profile.ipynb` — the Gaussian local line profile
- `line_optics.ipynb` / `line_optics_nonLTE.ipynb` — emissivity, opacity, `S_ν`, `T_ex`
  for an LTE and for an imposed non-LTE coma
- `rates_water.ipynb` — the excitation mechanisms, the rate matrix, and statistical
  equilibrium for ortho-H₂O 557 GHz
- `statistical_equilibrium.ipynb` — `StatisticalEquilibriumSolver`: batched per-cell
  populations from a mechanism list and `jBar`, the two-level closed-form check, the
  response to `jBar`, and a three-level density sweep from the radiative limit to LTE
- `nonLTE_water_vs_production_rate.ipynb` — `NonLTESolver`: the converged non-LTE solution
  for ortho-H₂¹⁶O 557 GHz at Q = 10²⁶–10³⁰ s⁻¹, the excitation structure (`T_ex`, upper-level
  fraction, `⟨β⟩`, `jBar`), which mechanism makes which feature, how the thermalization
  radius scales with Q and how much of that is radiative trapping, what plain Λ-iteration
  costs as the line thickens, and the same controller driven by either RT solver

`Lee11_au25_tmp.csv` and `Lee11_au25_vel.csv` are read by `line_optics_nonLTE.ipynb`.

## `validation/`

- `LocalEP_vs_spherical_lambda.ipynb` — the population-coupling RT solvers: the physics of
  local (Sobolev) escape probability and the spherical Λ-operator solver, `jBar` and `Λ_ij` on the same
  coma, a homologous-flow check where Sobolev is exact, where and why the two differ, and
  the converged `T_ex` from each, the nucleus boundary, and a DISORT cross-check of the
  spherical Λ solver
- `LocalEP_SphericalLambda_SphericalDisort.ipynb` — the three radiation-field solvers side by
  side: `jBar`, cost and transmission on one coma, the split of their differences into
  physics (local vs. spherical) and numerics (DISORT vs. analytic integration, shared
  direction quadrature), a radiative nucleus, populations converged with each, and what the
  non-scattering DISORT cross-check refuses

Both need the optional `pydisort` and `torch` packages (`pip install -e ".[disort]"`).

## `papers/Lee2011_67P/`

- `lee2011.py` — what the notebooks share: the three comae (parameters, velocity and
  temperature profiles, `build_coma`) and the values read from Lee et al. Figs. 5 and 6
- `seven_level.ipynb` — Lee et al. (2011) 67P at 1.3, 2.5 and 3.5 AU with the seven
  lowest ortho-H₂O levels: the coma (Figs. 1–2), power-law fits to the Buffa et al. H₂O–H₂O
  cross-sections of all nine lines, Zakharov et al. solar pumping, the non-LTE iteration history,
  and the converged 1₁₀→1₀₁ rates (Fig. 5), populations (Fig. 3) and `T_ex` (Figs. 4, 6), with
  `T_ex`(1₁₀–1₀₁) compared with values read from the paper
- `two_level_beta_comparison.ipynb` — the same three 67P cases with the two-level `Water()`, comparing
  two H₂O–H₂O power laws against points read from Lee et al. Figs. 5 and 6: the Buffa et al.
  table fit (`"buffa2000_fit"`, β = −1.00) and the same power law with β = −0.17 (`"lee2011"`),
  the shallow end of the range Lee et al. quote

Still to come:

- `h2o_557_escape_probability.py` — converge the ortho-H₂O 557 GHz line with the
  escape-probability solver
- `simple_observation.py` — carry the converged coma through to an antenna-temperature
  spectrum `T_A(v)`

## Running them

Run a notebook from the directory it lives in. It puts the repository root on `sys.path`,
so ComaSpec need not be installed:

```bash
cd examples/tutorials && jupyter lab rates_water.ipynb
cd examples/papers/Lee2011_67P && jupyter lab seven_level.ipynb
```

Before committing a notebook, restart the kernel and run all cells in order.
