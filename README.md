<div align="center">

<img src="logos/ElmerLogoPlain128x128.png" alt="Elmer logo" width="96">

# Elmer FEM, TRAFOLO fork

**Open-source multiphysics finite elements, extended for transformers, inductors and chokes.**

[![License: GPL v2+](https://img.shields.io/badge/license-GPL--2.0%2B-blue)](LICENSE.md)
[![Library: LGPL v2.1](https://img.shields.io/badge/solver%20library-LGPL--2.1-blue)](license_texts/ElmerLicensePolicy.md)
[![Upstream: ElmerCSC/elmerfem](https://img.shields.io/badge/upstream-ElmerCSC%2Felmerfem-555)](https://github.com/ElmerCSC/elmerfem)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.7892181-555)](https://doi.org/10.5281/zenodo.7892181)

[What the fork adds](#what-the-fork-adds) ·
[Get started](#get-started) ·
[Tests](#tests) ·
[Documentation](#documentation) ·
[Contributing](#contributing)

</div>

---

[Elmer](https://www.elmerfem.org) solves partial differential equations with the finite element
method: electromagnetics, heat transfer, fluid dynamics, structural mechanics and combinations of
them, from a PC to a parallel cluster. It is developed mainly at
[CSC – IT Center for Science](https://research.csc.fi/service/elmer/), Finland.

This repository is [TRAFOLO](https://trafolo.eu)'s fork. It is the solver source for the TRAFOLO
applications and follows upstream `devel`. The working branch is `trafolo`.

> [!NOTE]
> Looking for Elmer itself, its GUI or its installers? Go to
> [ElmerCSC/elmerfem](https://github.com/ElmerCSC/elmerfem).

## What the fork adds

| Area | Additions |
|---|---|
| **Windings** | Foil and flat wire coils (`Coil Type = foil sheet`, `flat wire`), transient homogenization of stranded and litz windings, closed coils |
| **Circuits** | Diodes, Zener clamps, PWM switches and solution-dependent resistances in transient circuits |
| **Cores** | Laminate stack model for harmonic and transient A-V, transient core loss with GSE and iGSE |
| **Linear solvers** | MUMPS for A-V systems without a gauge: diagonal regularization, iterative refinement, choice of ordering |
| **Heat** | Convection coefficients that depend on temperature (`htc_udf`), additions for conjugate heat transfer |
| **Reliability** | Failed runs that report failure, fixes for Windows paths and formatted output |

[**README-TRAFOLO.md**](README-TRAFOLO.md) describes every change with its keywords, limits and tests.

## Get started

### Build from source

You need CMake, a C/C++ compiler and gfortran 7 or newer, BLAS/LAPACK, and MPI for parallel runs.

```bash
git clone --branch trafolo https://github.com/TRAFOLO/elmerfem.git
cd elmerfem
cmake -S . -B build -DWITH_MPI=ON -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build -j
cmake --install build
```

Instructions for each platform:
[Ubuntu](compilation_instructions/Ubuntu.md) ·
[Windows (MSYS2)](compilation_instructions/Windows-msys2.md) ·
[macOS](compilation_instructions/macOS.md) ·
[Nix](compilation_instructions/nix.md)

### Build the TRAFOLO bundle (Windows)

One script builds, checks and packages the solver bundle that ships with TRAFOLO:

```bash
bash build_all.sh
```

Read [Building the distributed bundle](README-TRAFOLO.md#building-the-distributed-bundle) first. It
lists the required setup and the folders the script writes to.

### Run a case

A case is a mesh and a solver input file (`.sif`). With the installed `bin` folder on your `PATH`:

```bash
ElmerSolver case.sif                    # serial

ElmerGrid 2 2 mesh -metiskway 4         # split the mesh folder "mesh" into 4 parts
mpiexec -n 4 ElmerSolver_mpi case.sif   # parallel
```

The folders in [`fem/tests`](fem/tests) are small working examples for most features.

## Tests

```bash
cd build
ctest -L quick          # fast tests only
ctest -LE slow -j 4     # everything except the slow tests
```

Each test compares its result with a stored reference value. `run_gates.sh` runs the extra checks
that a TRAFOLO bundle has to pass.

## Repository layout

| Path | Contents |
|---|---|
| [`fem/src`](fem/src) | ElmerSolver library |
| [`fem/src/modules`](fem/src/modules) | Physics and post-processing solvers |
| [`fem/tests`](fem/tests) | Regression tests |
| [`elmergrid`](elmergrid) | Mesh generation, conversion and partitioning |
| [`mumps410`](mumps410) | Build of the public-domain MUMPS 4.10.0 |
| [`trafolo_bundle`](trafolo_bundle) | Licences and validation cases of the bundle |

## Documentation

- [Elmer manuals and tutorials](https://www.nic.funet.fi/pub/sci/physics/elmer/doc/) (PDF)
- [Changes in this fork](README-TRAFOLO.md)
- [Elmer forum](https://www.elmerfem.org/forum/) for questions about Elmer in general
- [Elmer/Ice](https://elmerice.elmerfem.org) for ice-sheet and glacier modelling

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md).

- Problem in something this fork adds: open an issue, or a pull request against `trafolo`.
- Problem in Elmer itself: report it [upstream](https://github.com/ElmerCSC/elmerfem/issues), so that
  every Elmer user gets the fix.

This repository is public. Leave customer data and unpublished designs out of issues, tests and commits.

## Citing Elmer

Use the metadata in [CITATION.cff](CITATION.cff) or the DOI
[10.5281/zenodo.7892181](https://doi.org/10.5281/zenodo.7892181).

## Licence

Same as upstream: GPL-2.0 or later, with the ElmerSolver library under LGPL-2.1. See
[LICENSE.md](LICENSE.md) and the [Elmer licensing policy](license_texts/ElmerLicensePolicy.md).
Elmer is the work of CSC and many contributors. TRAFOLO maintains this fork.
