<div align="center">

<img src="logos/ElmerLogoPlain128x128.png" alt="Elmer logo" width="96">

# Elmer FEM with single-GPU cuDSS

**A development fork of [TRAFOLO/elmerfem](https://github.com/TRAFOLO/elmerfem) that solves large magnetic models on one NVIDIA GPU.**

[![License: GPL v2+](https://img.shields.io/badge/license-GPL--2.0%2B-blue)](LICENSE.md)
[![Library: LGPL v2.1](https://img.shields.io/badge/solver%20library-LGPL--2.1-blue)](license_texts/ElmerLicensePolicy.md)
[![Forked from: TRAFOLO/elmerfem](https://img.shields.io/badge/forked%20from-TRAFOLO%2Felmerfem-555)](https://github.com/TRAFOLO/elmerfem)
[![Status: experimental](https://img.shields.io/badge/cuDSS%20branch-experimental-orange)](https://github.com/tejeshdevdas-py/elmerfem-cudss/tree/cudss-single-gpu)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.7892181-555)](https://doi.org/10.5281/zenodo.7892181)

[What's new](#whats-new-in-this-fork) ·
[Results](#results) ·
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

[TRAFOLO](https://trafolo.eu) maintains a fork of Elmer for transformers, inductors and chokes. This
repository starts from that fork and adds the work below.

## What's new in this fork

Elmer already had an interface to [cuDSS](https://developer.nvidia.com/cudss), NVIDIA's direct solver
for sparse matrices. In parallel runs it was designed for one GPU per MPI process. Here, one GPU
serves all processes.

> [!IMPORTANT]
> The new code is on the branch
> [`cudss-single-gpu`](https://github.com/tejeshdevdas-py/elmerfem-cudss/tree/cudss-single-gpu). It is
> experimental and not merged into `trafolo`.
>
> This is a separate development fork, not a TRAFOLO release. TRAFOLO decides whether to use any of it.

| | TRAFOLO/elmerfem | This fork |
|---|---|---|
| **Parallel cuDSS runs** | Designed for one GPU per process | One GPU in total: the matrix is gathered on the first process |
| **A-V systems without a gauge** | No regularization with cuDSS | Diagonal regularization, then GMRES corrections on the original matrix |
| **Inaccurate solution** | The run continues | The run stops with an error |
| **Exact zeros in the matrix** | Sent to the GPU | Left out with `Mumps Drop Zeros` |
| **Nonlinear iterations** | New analysis when the matrix is rebuilt | In parallel runs, analysis reused while the sparsity pattern stays the same |
| **Models too large for the GPU** | The run stops | Switches by itself to a hybrid mode that keeps part of the factors in normal RAM |
| **Analysis on the CPU** | Threading not set up | Several threads, if the cuDSS threading library is available |
| **Build** | Needs the CUDA toolkit package | Needs it only for the multi-GPU communication layer |

Three regression test files are also corrected, on both branches: one had an outdated reference value and two had
unsuitable solver settings. The solver code is not changed for them.

Everything else is the same as in TRAFOLO's fork: foil and flat wire coils, winding homogenization,
diodes and switches, laminated cores, MUMPS and heat transfer. See
[README-TRAFOLO.md](README-TRAFOLO.md) for that list.

### How it works

The chart shows a parallel run. Every process builds its part of the matrix, but only the first one
uses the GPU. The teal dashed line is the correction loop, the gray one the next iteration or time step.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/cudss-flow-dark.svg">
    <img src="docs/cudss-flow-light.svg" alt="Flow chart: every process assembles its rows, the first process gathers and prepares the matrix, the GPU factorizes and solves it, the first process checks the error and has the GPU correct it, and the solution goes back to all processes." width="680">
  </picture>
</p>

Regularization needs `Mumps Diagonal Regularization` in the case file. The right-hand side is gathered
in the same way before each solve. The multi-GPU mode works differently and is not shown.

## Results

Time for the complete run in seconds, with 4 processes. Median of 3 runs.

| Model | Elements | Iterative | MUMPS | cuDSS |
|---|--:|--:|--:|--:|
| Two-limb inductor, harmonic | 335,000 | – | 209.9 | **130.9** |
| Differential mode choke, harmonic | 161,000 | **13.9** | 24.0 | 15.6 |
| Foil winding with busbars, harmonic | 123,000 | – | 20.5 | **18.5** |
| Planar inductor, harmonic | 92,000 | – | 7.8 | **6.5** |
| Three-phase inductor, harmonic, nonlinear | 50,000 | **22.0** | 33.6 | 24.8 |
| Flyback transformer, transient | 31,000 | **50.0** | 157.8 | 60.1 |
| Toroidal inductor, harmonic | 15,000 | **1.2** | 1.6 | 1.6 |

- **When it helps:** large models that need a direct solver. Where the iterative solver converges
  well, it is as fast or faster.
- **Accuracy:** see [Accuracy](#accuracy).
- **Precision:** double (64-bit) for all three solvers. The cuDSS interface has no single-precision mode.
- **Cost of the accuracy:** the flyback transformer took 49.7 s with cuDSS before the GMRES corrections. The other
  times changed by up to 8 %.
- **GPU memory:** the largest model used about 6.5 GB.
- **Not firm:** the foil winding, where the MUMPS and cuDSS times overlap from run to run.

Measured on a Ryzen 9 7950X with an RTX 5060 Ti 16 GB, Windows 11, MUMPS 4.10.0 and cuDSS 1.0.0.
Other programs were running. The cuDSS times are newer than the others. "–" means the iterative solver was not tried.

### Accuracy

cuDSS replaces pivots that are too small for a stable factorization. In A-V models with circuits this can make the
first solution wrong. The solver corrects it with GMRES, which uses the same factors and the original matrix. If the
scaled residual stays above 1e-9, the run stops with an error and suggests MUMPS.

Before this correction, two planar transformer models gave wrong voltages without a warning. If you used an earlier
version of this branch, repeat those runs.

All 69 cases of 32 magnetic models were run with cuDSS on 4 processes. None failed or stopped. 20 of the models
were also run with MUMPS. Largest relative difference in energies, losses, currents and voltages:

| Models | Difference | |
|---|--:|---|
| 17 models | 4e-7 | Harmonic and transient |
| Dual active bridge, transient | 2e-5 | Except one switching step, see [Known limits](#known-limits) |
| Flyback transformer, transient | 5e-4 | Voltages near two switching steps. Energies and losses: 6e-6 |
| Planar transformer, transient | 4e-4 | Voltages near a switching step. Compared for 13 of 25 steps, with a regularization of 1e-12 for MUMPS. With 1e-10, voltages from MUMPS are up to 18 % off |

The other 12 models agree to within 1e-9 with stored results that were computed with MUMPS. The electric
energy is left out: in A-V models without a gauge it is not unique.

### Use cuDSS in a case

```
Linear System Solver = Direct
Linear System Direct Method = cudss
Mumps Diagonal Regularization = Real 1e-10
Mumps Drop Zeros = Logical True
Use Tree Gauge = Logical False
```

cuDSS reads four MUMPS keywords and ignores the others: the two above, `Mumps Refinement Tolerance`, and
`Mumps Refinement Max Iterations`. For cuDSS, the last one limits the number of solves with the factors. Its default is
50, and values from 1 to 19 count as 20.

| Optional setting | Effect |
|---|---|
| `cuDSS Pivot Epsilon = Real 1e-8` | Size below which cuDSS replaces a pivot, relative to the matrix. This is the default; 0 uses cuDSS's own. 1e-10 gives more accurate voltages at switching steps, but some transient models then take longer |
| `Linear System Abort Not Converged = Logical False` | Only warn when the solution is not accurate |

| Environment variable | Effect |
|---|---|
| `CUDSS_THREADING_LIB` | Path of the cuDSS threading library. Turns on several threads for the analysis |
| `ELMER_CUDSS_THREADS` | Number of those threads. Default: the number of processes |
| `ELMER_CUDSS_MGMN` | Set it to use the multi-GPU mode, with one GPU per process |

### Models that do not fit in GPU memory

This is automatic. After the analysis, cuDSS reports how much GPU memory the model needs. If that is more
than 90 % of the free GPU memory, the solver switches to cuDSS's hybrid memory mode, which keeps part of the
factors in normal RAM. Models that fit run at full speed as before. The log says when it switches.

| Optional setting | Effect |
|---|---|
| `cuDSS Device Memory Limit = Real 8.0` | GPU memory in GB that cuDSS may use, instead of 90 % of what is free |
| `cuDSS Hybrid Memory = Logical True` | Always use the hybrid mode |
| `cuDSS Hybrid Memory = Logical False` | Never use it: the run stops if the memory is not enough |

The hybrid mode is slower. For the two-limb inductor, held to 2.5 GB, the complete run took 145 s instead of
134 s (one run each) and used 3.1 GB of GPU memory instead of 6.2 GB. The results agree to within 1e-11, except
for one energy value close to zero (2e-7). A test system with 729,000 complex unknowns that needs 14.4 GB was
solved with 8.7 GB usable.

### Known limits

- Tested on Windows with one GPU. Linux, macOS and the multi-GPU mode are untested with these changes.
- The multi-GPU mode does not correct the solution or check its accuracy.
- Very short time steps: in a dual active bridge with a switching step of 1e-12 s, voltages were up to 60 % off in
  that step (15 % with a pivot epsilon of 1e-10). The accuracy check does not notice this.
- Voltages close to zero at a switching step: in a transient planar transformer they were up to 2 % off in one step,
  which is 0.02 % of the peak voltage. With a pivot epsilon of 1e-10 it was 0.01 % off.
- A matrix declared as positive definite has to be symmetric. If it is not, the solution is wrong and the accuracy
  check does not notice it.
- Built only with `COMPILE_CUDSS_COMMLAYER=FALSE`, as in the build steps below. The default, `TRUE`, also
  builds the multi-GPU communication layer. It needs a CUDA compiler and is untested.
- The matrix and its factors have to fit in the memory of one GPU, or in RAM with the hybrid memory mode.
  That mode does not work with several GPUs.
- `Mumps Regularize Nodal Dofs = False` is not supported with cuDSS.
- 1501 of 1507 regression tests pass, including all cuDSS and MUMPS tests. This counts a full run on Windows and a
  rerun of 4 circuit and eddy current tests whose files were corrected after it. After the GMRES corrections were
  added, only the 36 tests of the direct solvers were run again, and all pass. The other 6 are mesh partitioning
  tests. They also fail without the solver changes: METIS uses the random numbers of the C library, so on Windows it
  splits the mesh differently from the reference values.
- cuDSS is proprietary NVIDIA software. Check its licence against the GPL before you distribute a build.

## Get started

### Build from source

You need CMake, a C/C++ compiler and gfortran 7 or newer, BLAS/LAPACK, and MPI for parallel runs.
For cuDSS you also need the [cuDSS package](https://developer.nvidia.com/cudss) and the CUDA runtime
with its headers.

```bash
git clone --branch cudss-single-gpu https://github.com/tejeshdevdas-py/elmerfem-cudss.git
cd elmerfem-cudss
cmake -S . -B build -DWITH_MPI=ON -DCMAKE_INSTALL_PREFIX="$PWD/install" \
      -DWITH_CUDSS=ON -DCOMPILE_CUDSS_COMMLAYER=FALSE -DCUDSS_ROOT=/path/to/cudss
cmake --build build -j
cmake --install build
```

To build without cuDSS, leave out `-DWITH_CUDSS=ON` and the two options after it.

Instructions for each platform:
[Ubuntu](compilation_instructions/Ubuntu.md) ·
[Windows (MSYS2)](compilation_instructions/Windows-msys2.md) ·
[macOS](compilation_instructions/macOS.md) ·
[Nix](compilation_instructions/nix.md)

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
ctest -L cudss          # cuDSS tests, in a build with cuDSS
```

Each test compares its result with a stored reference value.

## Repository layout

| Path | Contents |
|---|---|
| [`fem/src`](fem/src) | ElmerSolver library. The cuDSS code is in `SolveCUDSS.c` and `DirectSolve.F90` |
| [`fem/src/modules`](fem/src/modules) | Physics and post-processing solvers |
| [`fem/tests`](fem/tests) | Regression tests |
| [`elmergrid`](elmergrid) | Mesh generation, conversion and partitioning |
| [`mumps410`](mumps410) | Build of the public-domain MUMPS 4.10.0 |
| [`trafolo_bundle`](trafolo_bundle) | Licences and validation cases of the TRAFOLO bundle |

## Documentation

- [Elmer manuals and tutorials](https://www.nic.funet.fi/pub/sci/physics/elmer/doc/) (PDF)
- [Changes in TRAFOLO's fork](README-TRAFOLO.md)
- [Elmer forum](https://www.elmerfem.org/forum/) for questions about Elmer in general
- [Elmer/Ice](https://elmerice.elmerfem.org) for ice-sheet and glacier modelling

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md).

- Single-GPU cuDSS: open a pull request here, against `cudss-single-gpu`.
- Windings, circuits and other TRAFOLO features: go to
  [TRAFOLO/elmerfem](https://github.com/TRAFOLO/elmerfem).
- Elmer itself: report it [upstream](https://github.com/ElmerCSC/elmerfem/issues), so that every Elmer
  user gets the fix.

This repository is public. Leave customer data and unpublished designs out of issues, tests and commits.

## Citing Elmer

Use the metadata in [CITATION.cff](CITATION.cff) or the DOI
[10.5281/zenodo.7892181](https://doi.org/10.5281/zenodo.7892181).

## Licence

Same as upstream: GPL-2.0 or later, with the ElmerSolver library under LGPL-2.1. See
[LICENSE.md](LICENSE.md) and the [Elmer licensing policy](license_texts/ElmerLicensePolicy.md).
Elmer is the work of CSC and many contributors, and TRAFOLO maintains the fork this one is based on.
