# ComaSpec — A Differentiable Non-LTE Spectral Model for Cometary Atmospheres and Planetary Plume

A modular radiative transfer simulator for cometary atmospheres and planetary
plume, with extensible solvers and high-performance computing.

ComaSpec treats non-LTE molecular excitation and spectral-line radiative
transfer. The first application is sub-millimeter water lines in cometary
comae.

ComaSpec is designed around the underlying physics: physical entities are
first-class objects (`Coma`, `MolecularLine`, `MeanRadiationField`, `Spectrum`),
state is stored as contiguous `float64` arrays, and algorithms are vectorized for
NumPy/CuPy/JAX.

> **Physics determines the software architecture.**

## Status

Early development. Building the v1 radiative-transfer core:

```
Coma → Molecule/MolecularLine → LineProfile → Rates → RT (Local EP / SphericalLambdaSolver)
     → Statistical Equilibrium → NonLTESolver → SphericalFormalSolver → Spectrum T_A(v)
```

The spherical Λ-iteration solver is implemented. Monte Carlo and plane-parallel
DISORT solvers are planned. The design rules live in the
[design spec](https://github.com/jihenghu/ComaSpec/blob/529ae27/ComaSpec-project-design-spec-v2.md).

## Install (development)

```bash
pip install -e ".[dev]"            # the package and pytest
pip install -e ".[dev,examples]"   # plus matplotlib and JupyterLab for the notebooks in examples/
```

## Run the tests

```bash
pytest
```

## Layout

```
ComaSpec/         the package
  Core/           Coma, ComaFactory, Molecule, Observer
  Profiles/       density / temperature / velocity / electron profiles
  Geometry/       placeholder; the spherical ray tracer is in RTSolvers/ShellRays.py
  Spectroscopy/   MolecularLine, BuiltinLines, LAMDA/HITRAN/CDMS readers,
                  line profiles, line optics
  Rates/          excitation mechanisms + rate-matrix assembly
  Populations/    StatisticalEquilibriumSolver, NonLTESolver
  RTSolvers/      RTSolver / FormalRTSolver + Local EP, spherical Λ,
                  SphericalFormalSolver
  Results/        MeanRadiationField, NonLTESolution, FormalSolution, Spectrum
  Instruments/    beam pattern, spectral window, ALMA, MIRO
  Utils/          Constants, Indices, Numerics, Units, Validation
  Tests/          Unit / Integration / Benchmarks
examples/         tutorials, solver validation, paper reproductions
```
