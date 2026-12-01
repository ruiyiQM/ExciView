<div align="center">
  <img src="docs/assets/exciview-emblem.svg" width="52" alt="ExciView logo" />
  <h1>ExciView</h1>
  <p>Bethe&ndash;Salpeter equation (BSE) exciton wavefunction analysis for <strong>FHI-aims</strong> and <strong>HGAQ/LibBSE</strong>.</p>
  <p>
    <a href="https://github.com/ruiyiQM/ExciView/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/ruiyiQM/ExciView/ci.yml?branch=main&style=flat-square&label=CI" alt="CI status" /></a>
    <a href="https://github.com/ruiyiQM/ExciView/releases"><img src="https://img.shields.io/github/v/release/ruiyiQM/ExciView?style=flat-square&color=0284c7&label=release" alt="Latest release" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-%E2%89%A53.9-0ea5e9?style=flat-square" alt="Python >=3.9" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--3--Clause-475569?style=flat-square" alt="BSD-3-Clause license" /></a>
  </p>
  <p><a href="#capabilities">Capabilities</a> &middot; <a href="#quick-start">Quick Start</a> &middot; <a href="#examples">Examples</a> &middot; <a href="#documentation">Docs</a></p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" />
    <img src="https://ruiyiqm.github.io/ExciView/assets/v2/lif-conditional-hero-light.png" alt="Coherent conditional electron density of rock-salt LiF on the (001) plane" width="560" />
  </picture>
  <p><sub>Coherent conditional electron density of rock-salt LiF on the (001) plane (FHI-aims <em>G</em><sub>0</sub><em>W</em><sub>0</sub> + LibBSE; <a href="examples/conditional_density/">dataset</a> &middot; <a href="docs/assets/generate_hero.py">script</a>).</sub></p>
</div>

> [!NOTE]
> Use ExciView standalone or via the release-pinned subtree vendored on the [HGAQ/LibBSE `exciview` branch](https://github.com/HGAQ/LibBSE/tree/exciview/examples/09_libbse_exciview_analysis).

## Workflow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workflow-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/workflow-light.svg" />
  <img src="docs/assets/workflow-light.svg" alt="ExciView workflow from FHI-aims and HGAQ/LibBSE to spectra, weights, average densities, and conditional density" width="100%" />
</picture>

## Capabilities

| Analysis | Source | Output |
| --- | --- | --- |
| **Absorption spectra** | FHI-aims ELSI (TDA) | Broadened ε₂ CSV (`exciview-spectrum`) |
| **State weights & reports** | ELSI or LibBSE (TDA) | k/band weights, JSON/NPZ (`exciview-report`) |
| **Mulliken projections** | ELSI or LibBSE (TDA) | Atomic & orbital weights (menus 1–2) |
| **Average densities** | ELSI or LibBSE (TDA) | Hole & electron `.cube` (menus 3–4) |
| **Conditional density** | ELSI or LibBSE (TDA, Full-BSE) | Coherent `.npz` / `.cube` (`exciview-conditional`) |
| **LibBSE import** | LibBSE MPI ranks (TDA, Full-BSE) | Validated `.npz` (`exciview-import-libbse`) |

Interactive menus **1–5** accept TDA inputs only; conditional density supports both TDA and Full-BSE `(X, Y)` amplitudes using native-gauge scalar orbital cubes ([data contract](docs/data-contract.md)).

## Quick Start

Install ExciView (Python ≥ 3.9), run the offline rock-salt LiF Full-BSE conditional density example, and verify the test suite:

```sh
python -m pip install .

exciview-conditional run \
  --source examples/conditional_density/input \
  --orbitals examples/conditional_density/input/aims_export \
  --state 0 --fix hole --atom 2 --offset 0.25 0 0 \
  --spin singlet --bse-mode full --v-start 4 --c-start 7 \
  --output-prefix /tmp/lif-conditional --write-cube --crop-cells 2 2 2

python -m unittest discover -s tests
```

<details>
<summary>Alternative installs &amp; native FHI-aims walkthrough</summary>

- **Editable / GitHub install:** `python -m pip install -e .` or `python -m pip install git+https://github.com/ruiyiQM/ExciView.git`
- **NumPy-only** (LibBSE import and conditional density without SciPy/ASE): `python -m pip install numpy && python -m pip install --no-deps .`
- **Inside HGAQ/LibBSE (`exciview` branch):** `bash examples/09_libbse_exciview_analysis/run_examples.sh` (pass `--numpy-only` for LiF conditional density only)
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

| Example | Dataset | Run |
| --- | --- | --- |
| [Conditional density](examples/conditional_density/README.md) | Real ETH Euler LiF | `python examples/conditional_density/run.py /tmp/exciview-lif` |
| [Mulliken projections](examples/mulliken/README.md) | Synthetic MgO | `python examples/mulliken/run.py /tmp/exciview-mgo-mulliken` |
| [Average density](examples/average_density/README.md) | Synthetic MgO | `python examples/average_density/run.py /tmp/exciview-mgo-density` |

## Documentation

- [Periodic BSE workflow & orbital export](docs/periodic-bse-workflow.md)
- [Data contract, units & schemas](docs/data-contract.md)
- [Examples index](examples/README.md) &middot; [Release history](CHANGELOG.md)
- [Test suite](tests/) &middot; [Si validation manifest](validation/si-777-1v1c-average-density.json)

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
