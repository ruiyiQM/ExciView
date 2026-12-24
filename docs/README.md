# ExciView User Manual

**ExciView** is an open-source post-processing toolkit for Bethe–Salpeter equation (BSE) and linear-response TDDFT exciton wavefunctions from **FHI-aims**, **HGAQ/LibBSE**, and experimental **ABACUS** workflows, and for real-time TDDFT dynamical transition orbitals (DTOs) from **PySCF** and **QBACH** via `exciview-dto`.

## What do you want to know?

| Question | Command |
| --- | --- |
| Which states and input files are available? | `exciview inspect RUN` |
| How do I stage the ABACUS export? | `exciview stage --scf OUT.scf --librpa OUT.librpa --solver solver --analysis analysis` |
| Which transitions dominate state 0? | `exciview report RUN 0 out/state` |
| Which atoms host the hole? | `exciview mulliken run --source RUN --files PROJECTIONS` |
| Where are the average densities? | `exciview average run --source RUN --orbitals CUBES --cube-unit bohr^-3` |
| Where is the electron for a fixed hole? | `exciview conditional run --source RUN --orbitals CUBES --state 0 --atom 1` |
| Which orbital pairs contribute? | `exciview nto run --source RUN --state 0 --output-prefix out/pairs` |

Use the [CLI reference](cli-reference.md) for input requirements and the [periodic workflow](periodic-bse-workflow.md) to prepare missing files.

## Tutorials

- [Hands-on DTO Tutorial](tutorials/dto.md) — PySCF benzene and plane-wave QBACH import
- [Hands-on Average Density Tutorial](tutorials/average-density.md) — FHI-aims / LibBSE TDA and Full-BSE

## Contents

| Section | Guide | Scope |
| --- | --- | --- |
| **1. Overview & Quick Start** | [README.md](../README.md) | Installation (`pip install .` / `.[full]`), LiF benchmark, and interactive walkthrough |
| **2. Theory & Conventions** | [theory.md](theory.md) | Equations for coherent conditional density (TDA & Full-BSE), per-k NTOs, reciprocal/Mulliken marginals, optical spectra $\varepsilon_2(\omega)$, and unit conventions |
| **3. CLI Reference** | [cli-reference.md](cli-reference.md) | Complete flags, defaults, and outputs for all 8 ExciView commands |
| **4. FHI-aims & LibBSE Workflow** | [periodic-bse-workflow.md](periodic-bse-workflow.md) | End-to-end periodic BSE run directory preparation, spectra, reports, Mulliken, average cubes, and conditional density |
| **5. Natural Transition Orbitals** | [nto.md](nto.md) | Per-k SVD weights, tie groups, coherent marginals, and pair densities (`exciview-nto`) |
| **6. ABACUS Workflows (Experimental)** | [abacus.md](abacus.md) | LibRPA staging, native LR-TDDFT / internal BSE shards, Bloch cubes, and direct NAO evaluation (Route 2) |
| **7. Data Contract & Schemas** | [data-contract.md](data-contract.md) | Supported calculation boundaries, ELSI CSC binary layout, gauge rules, serialization, and LibBSE migration |
| **8. Offline Examples** | [examples/README.md](../examples/README.md) | Runnable offline packages with `input/`, `expected/`, and manifest hash validation |
| **9. Dynamical Transition Orbitals** | [dto.md](dto.md) | Real-time principal angles, QBACH imports and PySCF benzene checks |

## Recommended reading paths

- **First time running on FHI-aims or LibBSE:** start with [README.md Quick Start](../README.md#quick-start), then follow [periodic-bse-workflow.md](periodic-bse-workflow.md).
- **Analyzing excitons with NTOs or ABACUS:** read [nto.md](nto.md) and [abacus.md](abacus.md).
- **Checking equations, signs, gauges, or cube units:** consult [theory.md](theory.md) and [data-contract.md](data-contract.md).
- **Looking up a specific command-line flag:** jump directly to [cli-reference.md](cli-reference.md).
