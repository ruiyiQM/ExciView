# ExciView

**BSE/Excited State Analysis Tools for FHI-aims**

**Implemented by:** Ruiyi Zhou (ETH Zurich) ruiyi.zhou@phys.chem.ethz.ch

ExciView analyzes periodic Bethe--Salpeter Equation (BSE) excitations produced by **FHI-aims**. It connects reciprocal-space eigenvector weights with atomic projections, optical spectra, and incoherent average electron/hole densities.

## 🚀 Key Features

*   **Efficient Binary I/O:** Reads specific eigenvectors directly from large ELSI binary files without loading the full matrix into memory.
*   **Reciprocal Space Analysis:** Analyzes momentum distribution ($k$-weights) and identifies dominant orbital transitions (e.g., HOMO/LUMO character) across the Brillouin zone.
*   **Optical Spectrum:** Parses `BSE_transition_dipole.dat` and produces Gaussian- or Lorentz-broadened $\epsilon_2$ spectra following the documented FHI-aims workflow.
*   **Real-Space Projection (Mulliken):** Performs decomposition analysis for particle (electron) and hole densities in systems with Periodic Boundary Conditions, including per-atom orbital angular momentum ($s, p, d, f$) breakdown.
*   **Average Volumetric Density:** Generates `.cube` files from retained-weight-normalized incoherent sums, after validating every requested band/k-point mapping and cube grid.
*   **Retained-Mass Selection:** Selects the fewest dominant contributions reaching an explicit probability-mass target and reports retained/omitted mass.
*   **Reproducible Results:** Writes schema-versioned JSON+NPZ state, Mulliken, and density bundles; spectra remain portable CSV.

## Installation

ExciView supports Python 3.9--3.12:

```sh
python -m pip install .
exciview --version
```

## Support matrix

| Input or analysis | Status |
| --- | --- |
| Periodic, spin-unpolarized, TDA BSE on a full unshifted regular k-grid | Supported and fail-closed |
| ELSI CSC random state access (real or complex, little or big endian) | Supported |
| Reciprocal/band statistics and Mulliken projection | Supported |
| Gaussian/Lorentzian optical spectra from `BSE_transition_dipole.dat` | Supported |
| Incoherent average electron/hole `eigenstate_density` cubes | Supported |
| Shifted or irreducible grids, SOC, spin polarization, non-TDA BSE | Rejected |
| Periodic conditional density from coherent complex wavefunctions | Not supported; phase/normalization contract pending |
| Molecular LR-TDDFT, BSE, or GW analysis | Not supported |

Unsupported modes are not exposed by the public CLI. ExciView never reconstructs a coherent conditional density from phase-free `eigenstate_density = |psi|^2` cubes.

## Input contract

See the [data contract](docs/data-contract.md) and [complete periodic workflow and troubleshooting guide](docs/periodic-bse-workflow.md).

For periodic BSE, request `output bse_eigenvectors` in FHI-aims and keep `control.in`, `geometry.in`, `aims.out`, and the resulting `bse_eigenvector.csc` together. Run `exciview` and enter that directory; ExciView derives the full k-grid, active valence/conduction bands, cell volume, and BSE dimension and cross-checks them against the ELSI file. State indices are zero-based. The current metadata reader deliberately rejects shifted/irreducible grids, SOC, spin polarization, non-TDA runs, malformed CSC data, and non-unit exciton vectors.

```python
from exciview.run import RunMetadata
from exciview.io import parse_bse_transition_dipoles
from exciview.analysis.spectrum import lorentzian_absorption_spectrum

run = RunMetadata.from_directory("path/to/aims/run")
energies, dipoles = parse_bse_transition_dipoles(run.transition_dipole_file)
epsilon2_x = lorentzian_absorption_spectrum(
    energies, dipoles, energy_grid_eV, width_eV=0.18,
    n_kpoints=run.nk, cell_volume_bohr3=run.cell_volume_bohr3,
)
```

## Exciton result bundle

Export one validated state, including coefficients, weights, k-point/band marginals, dominant transitions, raw complex transition dipoles and `|S|²`:

```sh
exciview-report RUN_DIRECTORY 0 state-0 --retained-mass 0.99
```

This writes `state-0.npz` and atomically publishes `state-0.json` as the hash-linked commit record; existing results are protected unless `--force` is supplied. The available FHI-aims primary sources do not define enough units and normalization information to derive a unique dimensionless oscillator strength, so ExciView records it as unavailable rather than guessing.

## Spectrum CSV export

Generate a reproducible spectrum directly from a validated run directory:

```sh
exciview-spectrum RUN_DIRECTORY spectrum.csv \
  --broadening lorentzian --width 0.20 \
  --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

`--broadening`, `--width`, the energy limits, and `--axis` are explicit scientific inputs. The axis may be `x`, `y`, `z`, or `average`. The CSV header records these choices together with the detected k-point count, cell volume, FHI-aims version/commit, and transition-dipole SHA-256. Existing files are protected unless `--force` is supplied.

## Examples and golden validation

Two independently authored synthetic MgO examples are runnable and include expected outputs:

```sh
python examples/mulliken/run.py /tmp/exciview-mgo-mulliken
python examples/average_density/run.py /tmp/exciview-mgo-density
```

The average-density example contains spatially varying 24³ hole/electron cubes suitable for visualization; see [`examples/average_density/README.md`](examples/average_density/README.md) for a recommended isovalue. These examples test workflow behavior and are neither FHI-aims output nor physical MgO benchmarks.

The tiny machine-only format fixture lives under `tests/fixtures`:

```sh
exciview-validate tests/fixtures/synthetic_periodic \
  tests/fixtures/synthetic_periodic/manifest.json --json
```

Real Si artifacts remain on Euler and are pinned by `validation/si-777-1v1c-average-density.json`. That manifest checks metadata, file hashes, every ELSI state norm, all 16 cubes, and all eight Mulliken files, then regenerates the average-density and atomic/orbital population hashes. JSON output follows `validation/result-v1.schema.json`.

## 📋 Workflow

The `exciview` command operates via an interactive menu with three supported analysis pipelines:

### 1. Atomic Population Pipeline (Mulliken)
*   **Phase 1 (Screening):** Selects the fewest $k$-points reaching the requested retained probability mass and generates `mulliken_snippet.in`.
*   **Phase 2 (Analysis):** Strictly maps every requested `band_mulliken` output back to the BSE weights, computes retained-mass-normalized atom/orbital populations, and writes a JSON+NPZ result bundle.

### 2. Average Density Pipeline (Volumetric)
*   **Phase 3 (Cube Generation):** Identifies significant hole/electron (k-point, band) pairs, records full, retained, and omitted probability mass, and generates a `cube_snippet.in` requesting `eigenstate_density`.
*   **Phase 4 (Summation):** Requires exactly one finite, nonnegative, nonzero `.cube` per snippet request, verifies active-space mapping and identical shape, origin, voxel vectors, cell/PBC, and atoms, then writes retained-weight-normalized `avg_hole_state_X.cube` and `avg_elec_state_X.cube`. Missing, duplicate, or inconsistent artifacts fail before either output is written.

### 3. Brillouin Zone & Band Analysis
*   **Phase 5 (Statistics):** Performs a pure statistical analysis of the BSE eigenvector to report the dominant $k$-points and the dominant band transitions (e.g., HOMO-1 $\to$ LUMO) responsible for the excitation.

## 🛠 Roadmap / To-Do

- [x] **Volumetric Plotting:** Generate `.cube` files for average hole/electron density visualization.
- [ ] **Conditional Density:** Deferred until a validated complex-wavefunction phase and normalization contract is available.
- [ ] **Molecular Analysis:** Support for finite systems (Molecules) covering LR-TDDFT, BSE, and full-frequency GW analysis.

## Release checks

GitHub Actions runs unit/integration tests, byte-compilation, wheel builds, and installed CLI smoke tests on Python 3.9--3.12. A local equivalent is:

```sh
python -m unittest discover -s tests -p 'test_*.py'
python -m compileall -q exciview
python -m pip wheel . --no-deps --wheel-dir dist
```

Large scientific artifacts are deliberately excluded from Git; their manifests contain exact FHI-aims provenance, parameters, byte sizes, and SHA-256 hashes. The synthetic release benchmark exercises random-state reads from a 100,000-state sparse ELSI file, a full norm scan, and streaming accumulation of 16 cubes:

```sh
PYTHONPATH=. python benchmarks/benchmark_pipeline.py
```

The checked release measurement is `validation/performance-2026-09-18.json`; timings are descriptive rather than brittle CI pass/fail limits.

## License

ExciView and its independently authored synthetic fixture are distributed under the [BSD 3-Clause License](LICENSE), an OSI-approved license suitable for JOSS and aligned with ELSI's license. FHI-aims itself, species defaults, and generated FHI-aims artifacts remain governed by their own terms and are not relicensed or redistributed here.

## 📦 Requirements
*   Python 3.9--3.12
*   NumPy
*   SciPy
*   **ASE (Atomic Simulation Environment)** (Required for Cube file operations)

## ✉️ Contact
For questions or issues, please contact **Ruiyi Zhou** (ruiyi.zhou@phys.chem.ethz.ch) at ETH Zurich.
