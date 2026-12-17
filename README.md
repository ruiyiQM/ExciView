<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/wordmark-light.svg" />
  <img src="docs/assets/wordmark-light.svg" alt="ExciView" height="44" />
</picture>

[![CI status](https://img.shields.io/github/actions/workflow/status/ruiyiQM/ExciView/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/ruiyiQM/ExciView/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/ruiyiQM/ExciView?style=flat-square&color=1f4e79&label=release)](https://github.com/ruiyiQM/ExciView/releases)
[![Python >=3.9](https://img.shields.io/badge/python-%E2%89%A53.9-52525b?style=flat-square)](pyproject.toml)
[![BSD-3-Clause license](https://img.shields.io/badge/license-BSD--3--Clause-52525b?style=flat-square)](LICENSE)

[Showcase](https://ruiyiqm.github.io/ExciView/) &middot; [Workflow](#workflow) &middot; [Capabilities](#capabilities) &middot; [Quick Start](#quick-start) &middot; [Examples](#examples) &middot; [References](#references)

ExciView analyzes excitons and natural transition orbitals (NTOs) from **FHI-aims** and **LibBSE** BSE calculations and experimental **[ABACUS BSE/LR-TDDFT](docs/abacus.md)** workflows. Use ExciView standalone or via the release-pinned subtree integrated in [HGAQ/LibBSE](https://github.com/HGAQ/LibBSE/tree/main/examples/09_libbse_exciview_analysis).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-dark.png" />
  <source media="(prefers-color-scheme: light)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" />
  <img src="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" alt="Coherent conditional electron density of rock-salt LiF on the (001) plane" width="540" />
</picture>

<sub>Coherent conditional electron density of rock-salt LiF on the (001) plane (FHI-aims G₀W₀ + LibBSE; <a href="examples/conditional_density/">dataset</a> &middot; <a href="docs/assets/generate_hero.py">script</a>).</sub>

## Workflow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/workflow-light.svg" />
  <img src="docs/assets/workflow-light.svg" alt="ExciView v0.4.0 workflow from FHI-aims, HGAQ/LibBSE, and experimental ABACUS to conditional density, NTOs, weights, spectra, and average densities" width="100%" />
</picture>

For ABACUS, stage LibRPA inputs or read native LR-TDDFT and internal BSE amplitude shards, using complex Bloch cubes for real-space fields or evaluating numerical atomic orbitals (NAOs) directly from KS coefficients and radial tables with [Route 2](docs/abacus.md#direct-numerical-atomic-orbitals).

## Capabilities

- **Absorption spectra** — Broadened ε₂ CSV spectra from FHI-aims ELSI TDA transition dipoles (`exciview-spectrum`).
- **Reciprocal-space weights & reports** — k-point and band marginals, dominant transitions, and JSON/NPZ state bundles from ELSI or LibBSE TDA (`exciview-report`). Menu 5 also shows reciprocal statistics for ABACUS LR TDA.
- **Mulliken projections** — Retained-mass-normalized atomic and orbital populations from FHI-aims or ABACUS outputs (menu 2).
- **Average densities** — Incoherent hole and electron `.cube` volumes from FHI-aims `eigenstate_density` grids, ABACUS cubes or NAOs (menu 4).
- **[Natural transition orbitals](#natural-transition-orbitals)** — Per-k pair weights, coherent marginals and selected pair densities across scalar TDA sources (`exciview-nto`).
- **Conditional density & LibBSE import** — Coherent fixed-hole or fixed-electron 3D FFT `.npz` / `.cube` densities and validated MPI rank import for TDA and Full-BSE `(X, Y)` amplitudes (`exciview-conditional`, `exciview-import-libbse`, menus 6–7).

Menus **1–5** require TDA. LibBSE Full-BSE supports conditional density with native-gauge scalar cubes. ABACUS LR full X/Y amplitudes are for inspection only. Route 2 requires scalar TDA and a full, unshifted uniform k-mesh. See the [data contract](docs/data-contract.md).

## Quick Start

Install the NumPy core with Python ≥ 3.9 from a checkout and run the offline LiF Full-BSE example. The installed package and source distribution exclude examples and tests.

```sh
python -m pip install .

exciview-conditional run \
  --source examples/conditional_density/input \
  --orbitals examples/conditional_density/input/aims_export \
  --states 0 1 2 --fix hole --atom 2 --offset 0.25 0 0 \
  --spin singlet --bse-mode full --v-start 4 --c-start 7 \
  --output-prefix /tmp/lif-conditional --write-cube --crop-cells 2 2 2
```

Run the full regression suite from the repository root with ASE and SciPy installed.

```sh
python -m pip install -e ".[full]"
python -m unittest discover -s tests -v
```

<details>
<summary>Alternative installs &amp; native FHI-aims walkthrough</summary>

- **Editable or GitHub install:** `python -m pip install -e .` or `python -m pip install git+https://github.com/ruiyiQM/ExciView.git`
- **Dependencies:** `python -m pip install .` installs the NumPy-only core. `python -m pip install ".[full]"` adds ASE for average-density cubes and SciPy for the sparse ELSI API.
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

## Natural transition orbitals

For a scalar TDA state, factor the canonical transition matrix at each k
point. State, k and pair indices start at zero. Use an FHI-aims ELSI run, a LibBSE directory or NPZ archive,
or [native ABACUS LR-TDDFT or internal BSE output](docs/abacus.md#native-lr-tddft-and-internal-bse)
with `--producer abacus-lr`.

```sh
exciview-nto run --source RUN --state 1 --output-prefix out/s1
exciview-nto run --source RUN --state 1 --orbitals CUBES --pair 0 0 --output-prefix out/fields
```

The NPZ stores ket coefficients, singular values, weights λ = σ² and
fractions λ/W. The JSON records W = Σλ, participation W²/Σλ², gauge,
input hashes and tied pairs as `[k, first, stop]` with exclusive stop. Compare the joint
subspace within a tie. Zero-weight vectors are undefined. Rotating degenerate
exciton states can change the NTOs of the selected state.

Weights work with native, `first_k` or unknown gauge. Fields require matching
native orbitals with norms within 0.001 of unity. With `--orbitals`, both
`*.coherent.hole.cube` and `*.coherent.electron.cube` include interference
between bands. Repeat `--pair K I` for unweighted pair densities. Pair
selection leaves the full marginals unchanged. Cube values default to
Bohr⁻³. The Python API in `exciview.analysis.nto` returns densities in Å⁻³.

## Examples

- **[Conditional density](examples/conditional_density/README.md)** — Real ETH Euler rock-salt LiF (`python examples/conditional_density/run.py /tmp/exciview-lif`).
- **[ABACUS orbitals](docs/abacus.md)** — Read native cubes or evaluate scalar TDA fields directly from KS coefficients and numerical atomic orbitals with `--orbital-format abacus-nao`.
- **[Mulliken projections](examples/mulliken/README.md)** — Synthetic MgO (`python examples/mulliken/run.py /tmp/exciview-mgo-mulliken`).
- **[Average density](examples/average_density/README.md)** — Synthetic MgO (`python examples/average_density/run.py /tmp/exciview-mgo-density`).

## Documentation

- [ABACUS BSE/LR-TDDFT, staging and direct NAO evaluation](docs/abacus.md)
- [Periodic BSE workflow & orbital export](docs/periodic-bse-workflow.md)
- [Data contract, units & schemas](docs/data-contract.md)
- [Examples index](examples/README.md) &middot; [Release history](CHANGELOG.md)
- [Test suite](tests/) &middot; [Si validation manifest](validation/si-777-1v1c-average-density.json)

## References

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
