# ExciView

[![CI](https://github.com/ruiyiQM/ExciView/actions/workflows/ci.yml/badge.svg)](https://github.com/ruiyiQM/ExciView/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/ruiyiQM/ExciView)](https://github.com/ruiyiQM/ExciView/releases)
[![Python ≥3.9](https://img.shields.io/badge/python-%E2%89%A53.9-blue)](pyproject.toml)
[![BSD-3-Clause license](https://img.shields.io/badge/license-BSD--3--Clause-blue)](LICENSE)
[![LibBSE Integration](https://img.shields.io/badge/LibBSE-integration-blue)](https://github.com/HGAQ/LibBSE)

ExciView post-processes Bethe–Salpeter equation (BSE) results from **FHI-aims**
and **LibBSE**. It analyzes periodic excitons in reciprocal and real space and
computes real-space conditional densities for molecular Γ-only BSE states.

> [!NOTE]
> ExciView is integrated into [HGAQ/LibBSE](https://github.com/HGAQ/LibBSE) on
> the `exciview` branch. [Upstream PR #3](https://github.com/HGAQ/LibBSE/pull/3)
> proposes merging this integration into `main`.
>
> - **Inside LibBSE.** `tools/ExciView/` mirrors the canonical repository as a
>   Git subtree pinned to an ExciView release tag. The NumPy-only converter is
>   `tools/Formats/libbse_to_exciview.py`. From the LibBSE root on the
>   `exciview` branch, run `bash examples/09_libbse_exciview_analysis/run_examples.sh`
>   with NumPy, SciPy, and ASE available.
>   Add `--numpy-only` to run just the LiF example with NumPy.
>   [LibBSE walkthrough](https://github.com/HGAQ/LibBSE/tree/exciview/examples/09_libbse_exciview_analysis)
> - **Standalone.** Install from `ruiyiQM/ExciView` with
>   `python -m pip install git+https://github.com/ruiyiQM/ExciView.git` to
>   analyze native FHI-aims ELSI or LibBSE output independently. LibBSE import
>   and conditional density also work with the NumPy-only setup below.
>
> Thanks to Songrui Liu (HGAQ) for defining the LibBSE eigenvector format and
> sharing the conditional probability prototype that guided the integration.

## Workflow

```mermaid
flowchart LR
    aims["FHI-aims native ELSI BSE (TDA)"] --> ex["ExciView (interactive menus 1–7 and scriptable CLIs)"]
    libbse["HGAQ/LibBSE (TDA or Full-BSE)"] --> ex
    ex -->|FHI-aims TDA| spectra["Absorption spectra"]
    ex -->|TDA| weights["Reciprocal-space k-weights"]
    ex -->|TDA| mulliken["Mulliken projections"]
    ex -->|TDA| average["Average hole and electron .cube"]
    ex -->|TDA or Full-BSE| conditional["Coherent conditional probability density .cube"]
```

## Capabilities

| Analysis | BSE input | Entry point | Python packages | Method or output |
| --- | --- | --- | --- | --- |
| Absorption spectrum | Native ELSI TDA | `exciview-spectrum` | NumPy + SciPy + ASE | Gaussian or Lorentzian broadening of FHI-aims transition dipoles into an ε₂ CSV. |
| Reciprocal-space weights and band transitions | Native ELSI TDA, LibBSE TDA | `exciview` menu 5 | NumPy + SciPy (ELSI), NumPy only (LibBSE) | k-point and band weights, dominant transitions, and retained probability mass. |
| Reciprocal-space state bundle | Native ELSI TDA | `exciview-report` | NumPy + SciPy + ASE | JSON and NPZ with coefficients, weights, and available raw complex transition dipoles. |
| Mulliken projections | Native ELSI TDA, LibBSE TDA with matching FHI-aims Mulliken outputs | `exciview` menus 1–2 | NumPy + SciPy (ELSI), NumPy only (LibBSE) | Retained-mass-normalized atomic and orbital populations. |
| Average hole and electron density | Native ELSI TDA, LibBSE TDA with matching density cubes | `exciview` menus 3–4 | NumPy + SciPy + ASE | Incoherent sum of `eigenstate_density` cubes with matched grids and explicit density units. |
| Coherent conditional probability density | Native ELSI TDA, LibBSE TDA, LibBSE Full-BSE (`X`, `Y`) | `exciview-conditional`, `exciview` menus 6–7 | NumPy + SciPy (ELSI), NumPy only (LibBSE) | Fixed hole or electron, scattered 3D FFT on the Born–von Karman grid, optional `bohr^-3` cube. |
| LibBSE amplitude import | LibBSE TDA and Full-BSE (`X`, `Y`) | `exciview-import-libbse` | NumPy only | Reads MPI rank files and verifies amplitude norms before writing NPZ. |

Menus **1–5** reject Full-BSE inputs. Conditional density requires scalar
orbital cubes in the same native gauge as the amplitudes. It checks the
fixed position with a closed-form nodal guard. Use `--offset` with an atom
index to move off a node. Periodic distance descriptors use a 27-neighbor
Euclidean minimum-image search. Molecular Γ-only cases can use real orbital
cubes. [Data contract](docs/data-contract.md)

## Quick start

### Install

ExciView requires Python ≥3.9. CI tests Python 3.10–3.12. From the repository
root, install NumPy, SciPy, and ASE with the package.

```sh
python -m pip install .
exciview --version
```

Use `python -m pip install -e .` for an editable install. For NumPy-only
LibBSE import and conditional density, use these commands in a separate
Python environment.

```sh
python -m pip install numpy
python -m pip install --no-deps .
```

### LibBSE conditional density

Run from the ExciView root using the bundled LiF calculation. The converter
uses one-based band starts. The conditional command uses a zero-based state
index and a one-based atom index.

```sh
lif=examples/conditional_density/input
out=$(mktemp -d)

exciview-import-libbse "$lif" --v-start 4 --c-start 7 \
  --spin singlet --bse-mode full --output "$out/lif-full.npz"

exciview-conditional prepare --geometry "$lif/geometry.in" --kmesh 2 2 2 \
  --nv 3 --nc 1 --v-start 4 --c-start 7 --grid 8 8 8 \
  --output "$out/cube_cond_snippet.in"

exciview-conditional validate "$lif" --orbitals "$lif/aims_export" --json

exciview-conditional run --source "$out/lif-full.npz" --orbitals "$lif/aims_export" \
  --state 0 --fix hole --atom 2 --offset 0.25 0 0 \
  --output-prefix "$out/lif-conditional" --write-cube --crop-cells 2 2 2
```

`prepare` generates FHI-aims requests for fresh orbital cubes. This example
uses the existing cubes, and `validate` checks the orbital densities and
translated Bloch phases. `run` writes a JSON report and an NPZ density in
`angstrom^-3`. The optional Gaussian cube defaults to `bohr^-3`. Use
`--fix electron` for conditional hole density or `--position X Y Z` to
specify a fixed Cartesian point in Å in place of the atom and offset.
[Orbital export and conditional-density workflow](docs/periodic-bse-workflow.md#7-compute-a-conditional-density)

### Native FHI-aims analysis

For a periodic FHI-aims calculation, request `output bse_eigenvectors` and
keep `bse_eigenvector.csc`, `control.in`, `geometry.in`, and the completed
`aims.out` together. Include `BSE_transition_dipole.dat` for spectra. The
native workflow uses spin-unpolarized TDA on a full, unshifted regular grid.
[Periodic FHI-aims workflow](docs/periodic-bse-workflow.md)

Run these commands from the repository root with the full install. Set `aims`
to your own run directory to analyze your data. On the lightweight
`tests/fixtures/synthetic_periodic` fixture, enter state `0`, choose menu `5`
(read-only, writing no files and requiring no orbital cubes), and enter `0` to
exit; menus `1`–`7` apply to a full run directory.

```sh
aims=tests/fixtures/synthetic_periodic
out=$(mktemp -d)

exciview "$aims"
exciview-report "$aims" 0 "$out/state-0" --retained-mass 0.99
exciview-spectrum "$aims" "$out/spectrum.csv" \
  --broadening lorentzian --width 0.20 \
  --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

## Bundled examples

Run from the repository root. Each example runs offline and includes
reference outputs. [Example index](examples/README.md)

| Example | Data and output | Run command |
| --- | --- | --- |
| [Conditional density](examples/conditional_density/README.md) | Rock-salt LiF, 2 × 2 × 2. Three-stage ETH Euler calculation (FHI-aims with native G₀W₀, LibBSE, ExciView). The data include TDA and Full-BSE amplitudes. The runner fixes the hole on an F 2p lobe and writes the TDA electron density. | `python examples/conditional_density/run.py /tmp/exciview-lif` |
| [Mulliken projections](examples/mulliken/README.md) | Synthetic MgO. Retained-weight analysis of atomic and orbital populations. | `python examples/mulliken/run.py /tmp/exciview-mgo-mulliken` |
| [Average density](examples/average_density/README.md) | Synthetic periodic MgO. Spatially varying average hole and electron `.cube` files. | `python examples/average_density/run.py /tmp/exciview-mgo-density` |

## Documentation and validation

- [Periodic workflow and troubleshooting](docs/periodic-bse-workflow.md)
- [Input formats, units, and result schemas](docs/data-contract.md)
- [Release history](CHANGELOG.md)
- [Test suite](tests/) and [hash-pinned Si validation manifest](validation/si-777-1v1c-average-density.json)

```sh
python -m unittest discover -s tests -v
```

## Citation and license

Cite Ruiyi Zhou, *ExciView*, with the [release tag you used](https://github.com/ruiyiQM/ExciView/releases).
ExciView is distributed under the [BSD 3-Clause License](LICENSE).
