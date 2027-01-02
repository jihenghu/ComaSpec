# Validation notes

What the notebooks in this folder, and the paper examples, show about the
radiative-transfer solvers: where the local escape probability is good enough,
when to use the spherical Λ solver, and what accelerated Λ-iteration (ALI) gains.
The numbers are quoted from the notebooks; each section says which:
[`01`](01_LocalEP_vs_spherical_lambda.ipynb),
[`02`](02_LocalEP_SphericalLambda_SphericalDisort.ipynb),
[`03`](03_ali_convergence.ipynb), and the paper examples
[`../papers/Lee2015_67P/`](../papers/Lee2015_67P/) and
[`../papers/Manzano2026_3I/`](../papers/Manzano2026_3I/).

## The solvers

| | `LocalEscapeProbabilitySolver` (Local EP) | `SphericalLambdaSolver` | `SphericalDisortSolver` |
|---|---|---|---|
| method | Sobolev escape probability, cell by cell, plus the exact nucleus correction | formal solution along long characteristics through the shells | the same rays integrated by DISORT, non-scattering |
| a cell sees | itself, the background and the nucleus | every shell along every ray | every shell along every ray |
| `lambda_star` for ALI | `1 - <beta>` | the diagonal `Lambda_ii` | none (plain iteration only) |
| cost per call, about 100 shells | milliseconds | about 1–2 s | several seconds |
| role | the default for iterating | the reference | a check of the reference's integrator |

All three return the same `MeanRadiationField`, so switching is one argument:
`NonLTESolver(rt_solver=...)`. `SphericalDisortSolver` needs
`pip install -e ".[disort]"`.

## Where the local escape probability holds

Local EP assumes that a photon leaves resonance within a short distance, the
Sobolev length `L_S = sigma_v / |dv_los/ds|`, over which density, temperature and
populations hardly change. It is exact when that holds and the resonance zone is
homogeneous; `01_LocalEP_vs_spherical_lambda.ipynb` checks this on a homologous
flow, where the spherical Λ solver reproduces the local answer.

In a real coma the premise fails in three places (`01`, §1 and §4):

* **The inner coma**, where the gas has not yet accelerated past its thermal speed
  (`v` comparable to `sigma_v`). In the test coma of `01` that is the inner ~30 km.
* **The coasting outer coma.** With `dv/dr → 0`, a photon travelling radially
  never leaves resonance, and the column it sees thins as r⁻²; Local EP fills that
  column with the local emissivity.
* **The outer boundary**, which a local model cannot see.

What this does to the numbers:

| quantity | Local EP vs spherical Λ | source |
|---|---|---|
| `jBar` | ≲ 1 % where the line leaves LTE; tens of % in intensity, but ≈ 0.2 K in `T_J`, in the coasting outer coma (557 GHz is in the Wien tail) | `01` §4, `02` §1 |
| converged `T_ex` | within 1 %, a few hundredths of a kelvin | `01` §5, `02` §5 |
| Lee et al. (2011) seven-level water at 3.5 / 2.5 / 1.3 AU | largest `T_ex(557)` gap 9.79 / 0.06 / 0.04 K; largest relative population gap 26 / 32 / 25 % | `03` §5 |
| Lee et al. (2015) MIRO retrieval | production rate 4.66 vs 4.32 × 10²⁵ s⁻¹ (about 1σ); terminal velocity the same within 0.3 m/s | `../papers/Lee2015_67P/` |

So Local EP is a good default for water in the denser comae (2.5 and 1.3 AU
here), where the gap in `T_ex(557)` is a few hundredths of a kelvin; in the thin
coma at 3.5 AU it reaches 9.8 K, and the populations differ by tens of percent at
all three distances. Use the spherical Λ
solver as the reference: to check a result, to refine a converged Local EP
solution (start it from those populations), or where the excitation depends on
the regions above — slow or turbulent flows (small `v / sigma_v`), weak
collisional coupling near the nucleus, and lines whose excitation is set by
trapping in the coasting outer coma.

The nucleus is handled consistently by both: Local EP adds the exact boundary
term over the nucleus cone, and agrees with the spherical solvers to rounding on
what the nucleus adds (`01` §6: 10⁻¹⁴ to 5 × 10⁻¹¹ of the nucleus term).

The formal solution starts its rays from the same surface. For an emissivity below 1
this includes the coma emission that the nucleus reflects, so a spectrum with the beam
on the nucleus is brighter on the red side than one from version 1.2.0 or earlier.

## How far the spherical Λ solver is checked

* **Integration along rays:** `SphericalDisortSolver` integrates the same rays
  independently and agrees to a few 10⁻⁵, the offset of DISORT's Planck constants;
  transmissions agree to machine precision; converged `T_ex` to below 1 mK
  (`02` §1, §5).
* **Direction quadrature:** not checked by DISORT, which shares it. It is checked by
  refining it (`02` §3) and by the homologous-flow test (`01` §4).
* **What it does not model:** specular reflection and a day/night nucleus; dust,
  and scattering in general (`02`, summary).

## What ALI gains

ALI treats the cell's coupling to its own source function implicitly and leaves
the fixed point unchanged (`03` §4: plain and ALI agree to ≤ 5.4 × 10⁻¹⁰ K in
`T_ex(557)`). Its gain grows with the optical depth of the lines that set the
excitation:

| case | Local EP | spherical Λ | source |
|---|---|---|---|
| Lee et al. (2011) 67P at 3.5 / 2.5 / 1.3 AU, iterations to a residual of 10⁻⁶ | 16 → 8, 47 → 7, 82 → 11 | 14 → 11, 45 → 15, 81 → 11 | `03` §7 |
| the same, time to a true error of 10⁻⁶ | 2.1×, 8.7×, 10.4× | 1.2×, 3.5×, 8.4× | `03` §7 |
| Lee et al. (2015) MIRO retrieval, whole retrieval | 2.21× | 1.31× | `../papers/Lee2015_67P/` |
| Salazar Manzano et al. (2026) 3I/ATLAS ALMA Band 6, one forward model | 1.05× | — | `../papers/Manzano2026_3I/` |

Each speed-up is a ratio of two runs on the same machine: Lee et al. (2015) was
timed on an AMD EPYC 7R13, the others on an AMD Ryzen Threadripper PRO 5975WX.

The cost of ALI per iteration is small next to the transfer call. Where the
observed and the exciting lines are thin, as for 3I/ATLAS, there is little to
gain. Plain iteration also understates its own error: when its residual first
meets 10⁻⁶, the true error is 6.35× larger at 1.3 AU (6.21× for spherical Λ),
against at most 0.57× under ALI (`03` §1). `NonLTESolver` uses ALI by default whenever the solver
provides `lambda_star` (`acceleration="auto"`).

## Open

* **[Issue #5](https://github.com/jihenghu/ComaSpec/issues/5).** At 1.3 AU the `T_ex(557)` peak beyond the contact surface is
  21.7 K, against about 28 K read from Lee et al. (2011) Fig. 6. It is the same
  under both solvers, so the transfer solver is not the cause (`03` §6). The
  electron collision rates and profiles are the remaining candidates.
* **Monte Carlo and plane-parallel DISORT solvers** are planned, for grains and
  scattering, and as further checks (see the [main README](../../README.md)).
