<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/wordmark-light.svg" />
  <img src="docs/assets/wordmark-light.svg" alt="ExciView" height="44" />
</picture>

[![CI status](https://img.shields.io/github/actions/workflow/status/ruiyiQM/ExciView/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/ruiyiQM/ExciView/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/ruiyiQM/ExciView?style=flat-square&color=1f4e79&label=release)](https://github.com/ruiyiQM/ExciView/releases)
[![Python >=3.9](https://img.shields.io/badge/python-%E2%89%A53.9-52525b?style=flat-square)](pyproject.toml)
[![BSD-3-Clause license](https://img.shields.io/badge/license-BSD--3--Clause-52525b?style=flat-square)](LICENSE)

[Showcase](https://ruiyiqm.github.io/ExciView/) &middot; [Manual](docs/README.md) &middot; [Workflow](#workflow) &middot; [Capabilities](#capabilities) &middot; [Quick Start](#quick-start) &middot; [Examples](#examples) &middot; [References](#references)

ExciView analyzes excitons and natural transition orbitals (NTOs) from **FHI-aims** and **LibBSE** BSE calculations and experimental **[ABACUS BSE/LR-TDDFT](docs/abacus.md)** workflows. Use `exciview-dto` for real-time TDDFT dynamical transition orbital (DTO) analysis with PySCF trajectories or QBACH logs and cubes. Use ExciView standalone or via the release-pinned subtree integrated in [HGAQ/LibBSE](https://github.com/HGAQ/LibBSE/tree/main/examples/09_libbse_exciview_analysis).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" />
  <img src="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" alt="Coherent conditional electron density of rock-salt LiF on the (001) plane" width="540" />
</picture>

<sub>Coherent conditional electron density of rock-salt LiF on the (001) plane (FHI-aims G₀W₀ + LibBSE; <a href="examples/conditional_density/">dataset</a> &middot; <a href="docs/assets/generate_hero.py">script</a>).</sub>

## Quick Start

Every ExciView analysis runs on Python and NumPy alone. In two minutes,
inspect the bundled LiF calculation and export the first state and the electron distribution with the hole fixed near atom 2.
Run these commands from a checkout with Python 3.9 or newer.

```sh
python -m pip install .
run=examples/conditional_density/input
exciview inspect "$run" --bse-mode full
exciview report "$run" 0 out/lif --bse-mode full
exciview conditional run --source "$run" --orbitals "$run/aims_export" \
  --states 0 1 2 --fix hole --atom 2 --offset 0.25 0 0 --bse-mode full \
  --output-prefix out/lif-density --write-cube --crop-cells 2 2 2
```

Open `out/lif-density.cube` in a cube viewer. The JSON and NPZ files
contain metadata and arrays. States and k indices start at 0, atoms and
bands at 1. For [Mulliken populations](examples/mulliken/README.md) or
[average densities](docs/tutorials/average-density.md), try the bundled MgO inputs.

```sh
exciview mulliken run --source examples/mulliken/input --output-prefix out/mulliken
exciview average run --source examples/average_density/input \
  --orbitals examples/average_density/input --cube-unit bohr^-3 --output-prefix out/average-density
```

Use `exciview RUN_DIRECTORY` for the menu. It prints the corresponding
[batch command](docs/cli-reference.md) for each action. All standalone scripts
remain available. Examples and tests are included in the checkout.

## Workflow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/workflow-light.svg" />
  <img src="docs/assets/workflow-light.svg" alt="ExciView workflows for periodic BSE/LR-TDDFT exciton analysis and real-time TDDFT dynamical transition orbitals (DTOs)" width="100%" />
</picture>

For ABACUS, stage LibRPA inputs or read native LR-TDDFT and internal BSE amplitude shards, using complex Bloch cubes for real-space exciton and NTO densities or evaluating numerical atomic orbitals (NAOs) directly from KS coefficients and radial tables with [Route 2](docs/abacus.md#direct-numerical-atomic-orbitals).

## Capabilities

- **[Absorption spectra](docs/periodic-bse-workflow.md#2-export-a-spectrum)** — Broadened ε₂ CSV spectra from FHI-aims ELSI TDA transition dipoles (`exciview-spectrum`).
- **[Reciprocal-space weights & reports](docs/periodic-bse-workflow.md#3-export-an-exciton-result)** — k-point and band marginals, dominant transitions, and JSON/NPZ state bundles from FHI-aims ELSI (TDA) or LibBSE (TDA and Full-BSE) (`exciview-report`). Menu 5 also shows reciprocal statistics for ABACUS LR TDA.
- **[Mulliken projections](examples/mulliken/README.md)** — Retained-mass-normalized atomic and orbital populations from FHI-aims or ABACUS outputs (menu 2).
- **[Average densities](examples/average_density/README.md)** — Incoherent hole and electron `.cube` volumes from FHI-aims `eigenstate_density` grids, ABACUS cubes or NAOs (menu 4).
- **[Dynamical transition orbitals](docs/dto.md)** — Analyze real-time occupied subspaces or import QBACH logs and modulus cubes (`exciview-dto`).
- **[Natural transition orbitals](docs/nto.md)** — Per-k pair weights, coherent marginals and selected pair densities across scalar TDA sources (`exciview-nto`).
- **[Conditional density & LibBSE import](examples/conditional_density/README.md)** — Coherent fixed-hole or fixed-electron 3D FFT `.npz` / `.cube` densities and validated MPI rank import for TDA and Full-BSE `(X, Y)` amplitudes (`exciview-conditional`, `exciview-import-libbse`, menus 6–7).

LibBSE TDA and Full-BSE states support reciprocal reports, Mulliken projections, average densities and coherent conditional densities with FHI-aims or [periodic ABACUS orbitals](docs/abacus.md). The ABACUS route requires a native gauge and a full, unshifted scalar SCF mesh. Full-BSE uses [promotion-normalized attachment and detachment weights](docs/data-contract.md#libbse-full-bse-averages) for diagonal averages and both X and Y amplitudes for conditional intensity. NTOs require TDA. Full-BSE amplitudes from ABACUS’s own LR or internal BSE solver remain inspection-only.

## Python API

In Python, load a state once and reuse it for several analyses.

```python
import exciview

state = exciview.load("examples/conditional_density/input", 0)
weights = exciview.reciprocal(state)["k_weights"]
pairs = exciview.nto(state)
```

Use `exciview.load_states` and `exciview.conditional_density` for a group
of states, or `exciview.dto` for real-time occupied orbitals.

Run the regression suite from the repository root. The showcase tests use the optional Pages dependencies.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

<details>
<summary>Alternative installs &amp; native FHI-aims walkthrough</summary>

- **Editable or GitHub install:** `python -m pip install -e .` or `python -m pip install git+https://github.com/ruiyiQM/ExciView.git`
- **Dependencies:** `python -m pip install ".[scipy]"` adds the optional sparse ELSI reader. The `full` extra remains an alias for `scipy`.
- **Inside HGAQ/LibBSE:** `bash examples/09_libbse_exciview_analysis/run_examples.sh` (pass `--numpy-only` for LiF conditional density only)
- **Native FHI-aims ELSI walkthrough** (`tests/fixtures/synthetic_periodic` — in interactive `exciview`, select state `0` and menu `5`, which is read-only and requires no orbital cubes, then `0` to exit):

```sh
aims=tests/fixtures/synthetic_periodic
out=$(mktemp -d)
exciview "$aims"
exciview-report "$aims" 0 "$out/state-0" --retained-mass 0.99
exciview-spectrum "$aims" "$out/spectrum.csv" --broadening lorentzian --width 0.20 --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

</details>

## Examples

- **[Conditional density](examples/conditional_density/README.md)** — Real ETH Euler rock-salt LiF (`python examples/conditional_density/run.py /tmp/exciview-lif`).
- **[ABACUS orbitals](docs/abacus.md)** — Read native cubes or evaluate scalar densities directly from KS coefficients and numerical atomic orbitals with `--orbital-format abacus-nao`.
- **[Mulliken projections](examples/mulliken/README.md)** — Synthetic MgO (`python examples/mulliken/run.py /tmp/exciview-mgo-mulliken`).
- **[Average density](examples/average_density/README.md)** — Synthetic MgO (`python examples/average_density/run.py /tmp/exciview-mgo-density`).

## Documentation

- **[User Manual index](docs/README.md)** — Reading paths and complete table of contents
- [DTO hands-on tutorial](docs/tutorials/dto.md)
- [Average-density hands-on tutorial](docs/tutorials/average-density.md)
- [Theory & physical conventions](docs/theory.md) — TDA/Full-BSE conditional density, NTOs, Mulliken, $\varepsilon_2(\omega)$, and units
- [CLI reference](docs/cli-reference.md) — Flags, defaults, and outputs for all 8 ExciView commands
- [Natural transition orbitals (NTOs)](docs/nto.md)
- [ABACUS BSE/LR-TDDFT, staging and direct NAO evaluation](docs/abacus.md)
- [Periodic BSE workflow & orbital export](docs/periodic-bse-workflow.md)
- [Data contract, units & schemas](docs/data-contract.md)
- [Examples index](examples/README.md) &middot; [Release history](CHANGELOG.md)
- [Test suite](tests/) &middot; [Si validation manifest](validation/si-777-1v1c-average-density.json)

## References

- Ruiyi Zhou and Yosuke Kanai, *Dynamical transition orbitals: A particle–hole description in real-time TDDFT dynamics*, *J. Chem. Phys.* **154**, 054107 (2021). [DOI 10.1063/5.0035435](https://doi.org/10.1063/5.0035435)
- **Exciton wavefunction analysis:** S. Bhattacharya, J. Xu, R. Zhou, and Y. Kanai, *Proton Quantum Effects on Electronic Excitation in Hydrogen-Bonded Organic Solid: A First-Principles Green’s Function Theory Study*, *J. Phys. Chem. Lett.* **17**, 1419–1427 (2026). [DOI: 10.1021/acs.jpclett.5c03515](https://doi.org/10.1021/acs.jpclett.5c03515) &middot; [arXiv:2602.07791](https://arxiv.org/abs/2602.07791)
- **LibBSE & ExciView:** *LibBSE* — periodic Bethe–Salpeter equation solver with integrated `ExciView` post-processing ([HGAQ/LibBSE](https://github.com/HGAQ/LibBSE)). *Paper coming soon.*

## License & Acknowledgments

Thanks to **Songrui Liu** ([HGAQ/LibBSE](https://github.com/HGAQ/LibBSE)) for the LibBSE eigenvector format and early conditional-density prototype. Distributed under the [BSD 3-Clause License](LICENSE).

<details>
<summary>BibTeX citation</summary>

```bibtex
@software{zhou_exciview,
  author  = {Zhou, Ruiyi},
  title   = {ExciView: Bethe--Salpeter Equation Exciton Wavefunction Analysis},
  version = {<release-tag>},
  url     = {https://github.com/ruiyiQM/ExciView}
}
```

</details>
