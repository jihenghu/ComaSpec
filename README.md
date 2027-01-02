# ComaSpec — A Non-LTE Spectral Model for Cometary Atmospheres and Planetary Plume, Differentiable from Version 2.0 (Planned)

A modular radiative transfer simulator for cometary atmospheres and planetary
plume, with extensible solvers and high-performance computing.

ComaSpec treats non-LTE molecular excitation and spectral-line radiative
transfer. The first application is sub-millimeter water lines in cometary
comae.

ComaSpec is designed around the underlying physics: physical entities are
first-class objects (`Coma`, `MolecularLine`, `MeanRadiationField`, `Spectrum`),
and state is stored as contiguous `float64` arrays. The code runs on NumPy; a JAX
backend with gradients is planned for version 2.0.

> **Physics determines the software architecture.**

## Status

Version 1.2.0. The v1 radiative-transfer core:

```
Coma → Molecule/MolecularLine → LineProfile → Rates → RT (Local EP / SphericalLambdaSolver)
     → Statistical Equilibrium → NonLTESolver (Λ or accelerated Λ iteration)
     → SphericalFormalSolver → Spectrum: T_A(v) (MIRO) or flux density in Jy/beam (ALMA)
```

The Local EP and spherical Λ solvers, accelerated Λ-iteration (ALI), and the
MIRO and ALMA instruments are implemented. Bundled data in `ComaSpec/data/`:
LAMDA files, PSG fluorescence pumping and the Huebner & Mukherjee (2015)
photodestruction rates; the Buffa et al. (2000) water-collision table is in
`Spectroscopy/WaterCollisionRates.py`. The design rules live in the
[design spec](https://github.com/jihenghu/ComaSpec/blob/529ae27/ComaSpec-project-design-spec-v2.md).

The formulas are pure functions in `ComaSpec/Kernels/`, written so that they can also run on
JAX; version 1.2 completed this. Cell-by-cell code remains for the optional DISORT
cross-check and for a ray tracer that you replace with your own.

Planned:

* **2.0**: an optional JAX backend, gradients of the spectrum, and parameter retrieval
  with emcee or PyMC. The JAX and PyMC parts will need Python 3.12; the rest stays on
  Python ≥ 3.9. See [the planned interface](#planned-for-version-20-jax-gradients-and-retrieval).

## Install (development)

Requires Python ≥ 3.9, and pip ≥ 21.3 for the editable install.

```bash
git clone https://github.com/jihenghu/ComaSpec.git
cd ComaSpec
pip install -e ".[dev]"            # the package and pytest
pip install -e ".[dev,examples]"   # plus matplotlib and JupyterLab for the notebooks in examples/
```

## Quickstart

The 557 GHz line of ortho-H₂O in a coma with Q = 10²⁷ s⁻¹ at 1 au: non-LTE level
populations, then the spectrum seen in a 10″ beam from 1 au. It runs in a few
seconds.

```python
import numpy as np

from ComaSpec.Core import make_coma
from ComaSpec.Instruments import ALMAInstrument, GaussianBeam, SpectralWindow
from ComaSpec.Populations.NonLTESolver import NonLTESolver
from ComaSpec.Populations.PopulationInitializer import LTEInitializer
from ComaSpec.Rates import (ElectronCollision, MolecularCollision, RadiativeAbsorption,
                            SolarPumping, SpontaneousEmission, StimulatedEmission)
from ComaSpec.RTSolvers import LocalEscapeProbabilitySolver, SphericalFormalSolver
from ComaSpec.Spectroscopy.MolecularData import Water
from ComaSpec.Utils.Units import AU

# the molecule: two-level ortho-H2O, the 557 GHz line
water = Water()
line = water.transitions[0]

# the coma: 100 shells from 2 km to 1e6 km, Q = 1e27 s^-1 at 1 au, LTE to start
coma = make_coma(ncell=100, r_nucleus=2.0e3, r_outer=1.0e9, heliocentric_distance=1.0,
                 production_rate=1.0e27, nlevel=water.nlevel, molecule=water,
                 initializer=LTEInitializer())

# non-LTE populations: local escape probability with accelerated Lambda-iteration
mechanisms = [SpontaneousEmission(), StimulatedEmission(), RadiativeAbsorption(),
              MolecularCollision(), ElectronCollision(), SolarPumping()]
result = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(), mechanisms=mechanisms,
                      acceleration="ali", tolerance=1.0e-6).solve(coma, water)

# the observation: 10" beam from 1 au, 101 channels of 50 kHz
window = SpectralWindow(frequency=line.nu_ul + 50.0e3 * np.arange(-50, 51), nu_ref=line.nu_ul)
telescope = ALMAInstrument(distance=1.0 * AU, beam=GaussianBeam.from_arcsec(10.0),
                           spectral_windows=window, flux_recovery=1.0)
spectrum = SphericalFormalSolver().solve(coma, water, telescope)

print(result)
print(f"peak {spectrum.flux_density.max():.3f} Jy/beam at {spectrum.velocity[spectrum.flux_density.argmax()]:.0f} m/s")
```

It prints

```
NonLTESolution(converged, n_iter=14, residual=8.529e-07, tolerance=1.000e-06)
peak 45.269 Jy/beam at 27 m/s
```

From here, the tutorials go one step of the pipeline at a time, starting with
[`examples/tutorials/40_first_spectrum.ipynb`](examples/tutorials/40_first_spectrum.ipynb)
for spectra; [`examples/README.md`](examples/README.md) lists all the notebooks.
Which radiative-transfer solver to use, and how far each has been checked, is in
[`examples/validation/README.md`](examples/validation/README.md).

## Speed: plain and accelerated iteration

Accelerated Λ-iteration (ALI) lowers the number of iterations; the converged populations
are the same. Continuing from the quickstart, this compares it with plain iteration in a denser coma (Q = 10²⁹ s⁻¹):

```python
from time import perf_counter

for acceleration in ("none", "ali"):
    coma = make_coma(ncell=100, r_nucleus=2.0e3, r_outer=1.0e9, heliocentric_distance=1.0,
                     production_rate=1.0e29, nlevel=water.nlevel, molecule=water,
                     initializer=LTEInitializer())
    solver = NonLTESolver(rt_solver=LocalEscapeProbabilitySolver(), mechanisms=mechanisms,
                          acceleration=acceleration, tolerance=1.0e-6)
    start = perf_counter()
    result = solver.solve(coma, water)
    print(f"{acceleration}: {result.n_iter} iterations, {perf_counter() - start:.2f} s")
```

It prints (the times depend on the machine)

```
none: 73 iterations, 0.03 s
ali: 21 iterations, 0.01 s
```

At the same `tolerance`, plain iteration stops further from the solution than ALI, so
a fair comparison uses the error against a tightly converged run, as in
[`examples/validation/03_ali_convergence.ipynb`](examples/validation/03_ali_convergence.ipynb).

To compute several variants of a coma, keep its settings in a `ComaRecipe`. It takes the
arguments of `make_coma`:

```python
from ComaSpec.Core import ComaRecipe

recipe = ComaRecipe(ncell=100, r_nucleus=2.0e3, r_outer=1.0e9, heliocentric_distance=1.0,
                    production_rate=1.0e27, nlevel=water.nlevel, molecule=water,
                    initializer=LTEInitializer())
coma = recipe.build()                                    # as make_coma(...)
denser = recipe.replace(production_rate=1.0e28).build()  # the first recipe is unchanged
```

## Planned for version 2.0: JAX, gradients and retrieval

**None of the code in this section works yet.** It shows the planned interface; names may
still change. The quickstart above stays valid.

A `SpectrumForwardModel` will turn parameters into a spectrum. It will take a recipe for the coma
instead of a finished coma, and a list of free parameters:

```python
# planned for 2.0: does not run yet
recipe = ComaRecipe(...)                       # the arguments of make_coma
parameters = ParameterSpec([
    Parameter("log10_Q", target="coma.production_rate", scale="log10", bounds=(25, 29)),
    Parameter("T0", target="temperature.t0", bounds=(20, 150)),
])
model = SpectrumForwardModel(recipe, water, telescope, parameters=parameters,
                             solver=NonLTESolver(...),
                             formal_solver=SphericalFormalSolver(),
                             backend="jax",            # default "numpy"
                             gradient_mode="auto")     # or "forward", "reverse"

flux = model.predict(theta)                    # one spectrum
flux = model.predict_batch(thetas)             # many spectra
jacobian = model.jacobian(theta)               # d flux / d theta, JAX only
coma = model.build_coma(theta)                 # the profiles, for plots
info = model.solve(theta)                      # populations, iterations, residual, status
```

Retrieval with emcee will need no gradient and run on either backend:

```python
# planned for 2.0: does not run yet
def log_prob(thetas):
    flux, status = model.predict_batch(thetas, return_status=True)
    logp = np.full(len(thetas), -np.inf)
    ok = status == 0
    logp[ok] = log_prior(thetas[ok]) - 0.5 * (((data - flux[ok]) / sigma) ** 2).sum(axis=1)
    return logp

sampler = emcee.EnsembleSampler(nwalker, nparam, log_prob, vectorize=True)
```

Retrieval with PyMC 6 will use the gradient, so it will need `backend="jax"`:

```python
# planned for 2.0: does not run yet
with build_pymc_model(model, data=data, noise="window", priors="uniform"):
    idata = pm.sample(nuts_sampler="numpyro")
```

* The `NonLTESolver` given to the model will be read as settings; its `solve()` will not be called.
* JAX will have to be in 64-bit mode, which the user switches on; otherwise the model will
  raise an error. For several processes, set `JAX_ENABLE_X64=1` before Python starts.
* In version 2.0 only Local EP will have a gradient. The spherical Λ solver will work for
  forward runs and emcee, not for PyMC's gradient-based samplers.

**Planned speed comparison.** ALI lowers the number of iterations and JAX the time per
iteration, so each version is timed with `acceleration="none"` and `"ali"`, at the same
error, with the JAX compile time given separately:

| version | how it is run |
|---|---|
| 1.0.0 | the `v1.0.0` tag in its own environment, `solve()` |
| 2.0, NumPy | `backend="numpy"` |
| 2.0, JAX on CPU | `backend="jax"`, started with `JAX_PLATFORMS=cpu` |
| 2.0, JAX on GPU | `backend="jax"`, started with `JAX_PLATFORMS=cuda` |

## Conventions

* **Units.** SI inside the package: m, s, Hz, kg, K, and m⁻³ for densities.
  Exceptions are marked in the argument name or docstring: heliocentric distance in
  au, production rate in molecules s⁻¹, flux density in Jy/beam, antenna
  temperature in K. `ComaSpec.Utils.Units` has `AU`, `JANSKY` and the like.
* **Doppler width.** `sigma_v` is the standard deviation of the Gaussian line
  profile in velocity, ``sigma_v = sqrt(k_B T / m + sigma_v_turb**2)``, not the 1/e
  half-width `b` (``b = sqrt(2) sigma_v``) and not the FWHM
  (``2 sqrt(2 ln 2) sigma_v ≈ 2.355 sigma_v``). Turbulence is given the same way,
  as `sigma_v_turb`.
* **Velocity axis.** Spectra use the radio convention ``v = c (1 - nu / nu_ref)``
  in the comet rest frame. A positive `velocity_offset` of the formal solver, e.g.
  `SphericalFormalSolver(velocity_offset=300.0)` in m/s, moves the line away from
  the observer, to positive velocity.
* **Photodestruction rates** are given at 1 au and scale as r_h⁻²
  (`DensityProfile`, `Spectroscopy.Photorates`).

## Run the tests

```bash
pytest
```

[`CONTRIBUTING.md`](CONTRIBUTING.md) describes the branch and pull-request
workflow, the tests, and the rules for notebooks.

## Layout

```
ComaSpec/         the package
  Core/           Coma, make_coma, ComaRecipe, Molecule, Nucleus, Observer
  Profiles/       density / temperature / velocity / electron profiles
  Spectroscopy/   MolecularLine, BuiltinLines, LAMDA and PSG readers (HITRAN and CDMS planned),
                  line profiles, line optics, photodestruction rates
  Rates/          excitation mechanisms + rate-matrix assembly
  RTSolvers/      Local EP, spherical Λ, SphericalFormalSolver, the ray tracer (ShellRays),
                  SphericalDisortSolver (cross-check, optional pydisort)
  Populations/    StatisticalEquilibriumSolver, NonLTESolver
  Instruments/    beam pattern, spectral window, ALMA, MIRO
  Results/        MeanRadiationField, NonLTESolution, FormalSolution, Spectrum
  Kernels/        the formulas as pure functions, for NumPy now and JAX in 2.0
  Utils/          Backend (the array functions kernels may call), constants, units, validation
  Tests/          Unit / Integration / Benchmarks, and the stored results of 1.0.0
                  (two HDO spectra were replaced in 1.2)
  data/           LAMDA, PSG pumping and photodestruction-rate files
examples/         tutorials, solver validation, paper reproductions
```

Planned for 2.0:

```
ComaSpec/
  Model/          SpectrumForwardModel, Parameter, ParameterSpec
  Jax/            JAX-only code: the iteration loop, gradients, special functions
  Retrieval/      likelihoods, diagnostics, emcee helper, build_pymc_model
```

The classes and the planned model will stand side by side on the same kernels, so that each
formula is written once:

```
NonLTESolver.solve(), SphericalFormalSolver.solve()     SpectrumForwardModel.predict()
                    NumPy                                       NumPy or JAX
                      └──────────────────┬───────────────────────────┘
                                      Kernels
```

Imports go one way: `Retrieval` → `Model` → `Core` and `Kernels`. `Model` loads `Jax` only
for `backend="jax"`.
