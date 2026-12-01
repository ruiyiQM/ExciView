<div align="center">

<img src="docs/assets/exciview-emblem.svg" width="68" alt="ExciView logo" />

<h1>ExciView</h1>

<p>
  Post-process Bethe–Salpeter equation (BSE) wavefunctions from <strong>FHI-aims</strong> and <strong>HGAQ/LibBSE</strong> — from reciprocal-space exciton weights to coherent real-space conditional densities.
</p>

<p>
  <a href="https://github.com/ruiyiQM/ExciView/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ruiyiQM/ExciView/ci.yml?branch=main&style=flat-square&label=CI" alt="CI status" /></a>
  <a href="https://github.com/ruiyiQM/ExciView/releases"><img src="https://img.shields.io/github/v/release/ruiyiQM/ExciView?style=flat-square&color=0284c7&label=release" alt="Latest release" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-%E2%89%A53.9-0ea5e9?style=flat-square" alt="Python ≥3.9" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-475569?style=flat-square" alt="BSD-3-Clause license" /></a>
</p>

<p>
  <a href="#workflow">Workflow</a> &middot;
  <a href="#capabilities">Capabilities</a> &middot;
  <a href="#quick-start">Quick Start</a> &middot;
  <a href="#bundled-examples">Examples</a> &middot;
  <a href="#libbse-conditional-density">LibBSE</a> &middot;
  <a href="#documentation-and-validation">Docs</a>
</p>

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://ruiyiqm.github.io/ExciView/assets/v1/lif-conditional-hero-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="https://ruiyiqm.github.io/ExciView/assets/v1/lif-conditional-hero-light.png" />
    <img src="https://ruiyiqm.github.io/ExciView/assets/v1/lif-conditional-hero-light.png" alt="Rock-salt LiF coherent conditional electron density on the (001) plane and 27-neighbor minimum-image radial probability distribution" width="100%" />
  </picture>
</p>

<p align="center">
  <sub>
    <strong>Authentic ETH Euler benchmark:</strong> rock-salt LiF (FHI-aims <em>G</em><sub>0</sub><em>W</em><sub>0</sub> + HGAQ/LibBSE, 2&times;2&times;2 <em>k</em>-mesh) lowest bound singlet (TDA state 0 shown): 9.859&nbsp;eV TDA / 9.855&nbsp;eV Full-BSE, <em>r</em><sub>rms</sub>&nbsp;=&nbsp;2.46&nbsp;&Aring;, Parseval error 3.6&times;10<sup>&minus;16</sup>.<br />
    Generated offline from <a href="examples/conditional_density/"><code>examples/conditional_density/</code></a> via <a href="docs/assets/generate_hero.py"><code>docs/assets/generate_hero.py</code></a>.
  </sub>
</p>

> [!NOTE]
> **Standalone &amp; HGAQ/LibBSE parity:** Install directly from `ruiyiQM/ExciView` to analyze native FHI-aims ELSI or LibBSE runs independently, or use the release-pinned Git subtree vendored at `tools/ExciView/` on the [HGAQ/LibBSE `exciview` branch](https://github.com/HGAQ/LibBSE/tree/exciview/examples/09_libbse_exciview_analysis) ([upstream PR #3](https://github.com/HGAQ/LibBSE/pull/3)).

## Workflow

```mermaid
flowchart LR
    aims["<b>FHI-aims</b><br/>Native ELSI BSE (TDA)"]:::input --> ex["<b>ExciView</b><br/>CLIs &amp; menus 1–7"]:::core
    libbse["<b>HGAQ/LibBSE</b><br/>TDA &amp; Full-BSE (X, Y)"]:::input --> ex
    ex -->|FHI-aims TDA| spectra["Absorption spectra<br/>ε₂ CSV"]:::output
    ex -->|TDA| weights["Reciprocal-space<br/>k &amp; band weights"]:::output
    ex -->|TDA| mulliken["Mulliken atomic &amp;<br/>orbital populations"]:::output
    ex -->|TDA| average["Average hole &amp; electron<br/>.cube densities"]:::output
    ex -->|TDA or Full-BSE| conditional["Coherent conditional<br/>density .cube &amp; NPZ"]:::flagship

    classDef input fill:#1e293b,stroke:#64748b,stroke-width:1.5px,color:#f8fafc
    classDef core fill:#0369a1,stroke:#38bdf8,stroke-width:2px,color:#ffffff
    classDef output fill:#334155,stroke:#94a3b8,stroke-width:1.2px,color:#f1f5f9
    classDef flagship fill:#0f766e,stroke:#2dd4bf,stroke-width:2px,color:#ffffff
```

## Capabilities

| Analysis | BSE input &amp; packages | Entry point | Method and output |
| --- | --- | --- | --- |
| **Absorption spectrum** | Native ELSI TDA (`NumPy + SciPy + ASE`) | `exciview-spectrum` | Gaussian or Lorentzian broadening of FHI-aims transition dipoles into an ε₂ CSV. |
| **Reciprocal-space weights** | Native ELSI TDA (`+SciPy`), LibBSE TDA (`NumPy`) | `exciview` menu 5 | k-point and band weights, dominant transitions, and retained probability mass. |
| **State result bundle** | Native ELSI TDA (`NumPy + SciPy + ASE`) | `exciview-report` | JSON and NPZ bundle with coefficients, weights, and available raw complex transition dipoles. |
| **Mulliken projections** | Native ELSI TDA (`+SciPy`), LibBSE TDA (`NumPy`) + FHI-aims Mulliken | `exciview` menus 1–2 | Retained-mass-normalized atomic and orbital populations. |
| **Average hole &amp; electron density** | Native ELSI TDA, LibBSE TDA + density cubes (`NumPy + SciPy + ASE`) | `exciview` menus 3–4 | Incoherent sum of `eigenstate_density` cubes with matched grids and explicit density units. |
| **Coherent conditional density** | Native ELSI TDA (`+SciPy`), LibBSE TDA or Full-BSE `(X, Y)` (`NumPy`) | `exciview-conditional`, `exciview` menus 6–7 | Fixed hole or electron, scattered 3D FFT on the Born–von Karman grid, `angstrom^-3` NPZ, optional `bohr^-3` `.cube`. |
| **LibBSE amplitude import** | LibBSE TDA &amp; Full-BSE `(X, Y)` (`NumPy` only) | `exciview-import-libbse` | Reads MPI rank files and verifies TDA or symplectic amplitude norms before writing NPZ. |

Menus **1–5** reject Full-BSE inputs. Conditional density requires scalar orbital cubes in the same native gauge as the amplitudes (`wavefunction_gauge native`), checks the fixed position with a closed-form nodal guard (`--offset` moves off an atomic node), computes periodic distance descriptors with a 27-neighbor Euclidean minimum-image search, and supports real orbital cubes for molecular Γ-only BSE states. See the [data contract](docs/data-contract.md) for schemas, conventions, and units.

## Quick Start

### Install

ExciView requires Python ≥ 3.9 (CI tests Python 3.10–3.12). From the repository root, install the full package with NumPy, SciPy, and ASE:

```sh
python -m pip install .
exciview --version
```

<details>
<summary>Alternative installs (editable, NumPy-only, from Git, or inside HGAQ/LibBSE)</summary>

- **Editable install:** `python -m pip install -e .`
- **Standalone from GitHub:** `python -m pip install git+https://github.com/ruiyiQM/ExciView.git`
- **NumPy-only environment** (supports LibBSE import and conditional density without SciPy/ASE):

```sh
python -m pip install numpy
python -m pip install --no-deps .
```

- **Inside HGAQ/LibBSE (`exciview` branch):** `tools/ExciView/` mirrors this repository as a Git subtree alongside the NumPy-only converter `tools/Formats/libbse_to_exciview.py`. From the LibBSE root, run:

```sh
bash examples/09_libbse_exciview_analysis/run_examples.sh            # full suite (NumPy, SciPy, ASE)
bash examples/09_libbse_exciview_analysis/run_examples.sh --numpy-only  # LiF conditional density only
```

</details>

### LibBSE Conditional Density

Run offline from the repository root on the bundled ETH Euler rock-salt LiF dataset (`examples/conditional_density/input/`). The importer uses one-based band starts; `exciview-conditional` uses a zero-based state index and a one-based atom index.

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

`prepare` writes FHI-aims scalar cube requests for fresh runs; `validate` verifies the orbital densities and translated Bloch phases; `run` writes a JSON report and an NPZ density in `angstrom^-3` plus an optional Gaussian cube in `bohr^-3`. Pass `--fix electron` for conditional hole density or `--position X Y Z` (Å) instead of `--atom`/`--offset`. See the [orbital export and conditional-density workflow](docs/periodic-bse-workflow.md#7-compute-a-conditional-density).

<details>
<summary>Native FHI-aims ELSI walkthrough (<code>synthetic_periodic</code> fixture)</summary>

For a periodic FHI-aims calculation, request `output bse_eigenvectors` and keep `bse_eigenvector.csc`, `control.in`, `geometry.in`, and the completed `aims.out` together (plus `BSE_transition_dipole.dat` for spectra). Native FHI-aims workflows use spin-unpolarized TDA on a full, unshifted regular grid ([periodic FHI-aims workflow](docs/periodic-bse-workflow.md)).

Run from the repository root with the full install, or point `aims` to your own run directory. On the lightweight `tests/fixtures/synthetic_periodic` fixture, enter state `0`, choose menu `5` (read-only, writing no files and requiring no orbital cubes), and enter `0` to exit; menus `1`–`7` apply to a full run directory.

```sh
aims=tests/fixtures/synthetic_periodic
out=$(mktemp -d)

exciview "$aims"
exciview-report "$aims" 0 "$out/state-0" --retained-mass 0.99
exciview-spectrum "$aims" "$out/spectrum.csv" \
  --broadening lorentzian --width 0.20 \
  --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

</details>

## Bundled Examples

Every example runs offline from the repository root and ships reference outputs ([example index](examples/README.md)).

| Example | Provenance | System &amp; key physics / output | Run command |
| --- | --- | --- | --- |
| [Conditional density](examples/conditional_density/README.md) | **Real ETH Euler G₀W₀ + LibBSE** | Rock-salt LiF (`2×2×2`, `a = 4.028 Å`), TDA (`9.859 eV`) &amp; Full-BSE (`9.855 eV`) amplitudes; hole at F `2p` lobe (`--offset 0.25 0 0`), `r_rms = 2.46 Å`, Parseval `3.6×10⁻¹⁶`. | `python examples/conditional_density/run.py /tmp/exciview-lif` |
| [Mulliken projections](examples/mulliken/README.md) | Synthetic workflow | MgO fixture demonstrating retained-weight atomic and orbital projections. | `python examples/mulliken/run.py /tmp/exciview-mgo-mulliken` |
| [Average density](examples/average_density/README.md) | Synthetic workflow | Periodic MgO fixture producing incoherent average hole and electron `.cube` files. | `python examples/average_density/run.py /tmp/exciview-mgo-density` |

## Documentation and Validation

- [Periodic workflow and troubleshooting](docs/periodic-bse-workflow.md)
- [Input formats, units, and result schemas](docs/data-contract.md)
- [Release history](CHANGELOG.md)
- [Test suite](tests/) and [hash-pinned Si validation manifest](validation/si-777-1v1c-average-density.json)

```sh
python -m unittest discover -s tests -v
```

## Citation and Acknowledgments

Thanks to **Songrui Liu** ([HGAQ/LibBSE](https://github.com/HGAQ/LibBSE)) for defining the LibBSE eigenvector format and sharing the conditional probability prototype that guided the integration.

Cite Ruiyi Zhou, *ExciView*, with the [release tag you used](https://github.com/ruiyiQM/ExciView/releases).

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

Ecosystem: [FHI-aims](https://fhi-aims.org/) &middot; [HGAQ/LibBSE](https://github.com/HGAQ/LibBSE) &middot; [ELSI](https://wordpress.elsi-interchange.org/) &middot; Distributed under the [BSD 3-Clause License](LICENSE).
