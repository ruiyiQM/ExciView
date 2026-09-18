# ExciView

**BSE/Excited State Analysis Tools for FHI-aims**

**Implemented by:** Ruiyi Zhou (ETH Zurich) ruiyi.zhou@phys.chem.ethz.ch

ExciView is a Python-based toolkit designed to analyze excited state wavefunctions (excitons) calculated using the Bethe-Salpeter Equation (BSE) formalism in **FHI-aims**. It bridges the gap between reciprocal space (k-space) eigenvector weights, real-space atomic contributions, and complex 3D volumetric wavefunctions.

## 🚀 Key Features

*   **Efficient Binary I/O:** Reads specific eigenvectors directly from large ELSI binary files without loading the full matrix into memory.
*   **Reciprocal Space Analysis:** Analyzes momentum distribution ($k$-weights) and identifies dominant orbital transitions (e.g., HOMO/LUMO character) across the Brillouin zone.
*   **Optical Spectrum:** Parses `BSE_transition_dipole.dat` and produces Gaussian- or Lorentz-broadened $\epsilon_2$ spectra following the official tutorial and MgO production workflow.
*   **Real-Space Projection (Mulliken):** Performs decomposition analysis for particle (electron) and hole densities in systems with Periodic Boundary Conditions, including per-atom orbital angular momentum ($s, p, d, f$) breakdown.
*   **Average Volumetric Density:** Generates `.cube` files from retained-weight-normalized incoherent sums, after validating every requested band/k-point mapping and cube grid.
*   **Conditional Wavefunction Analysis:** Calculates the correlated electron density distribution for a specific *fixed* hole position ($\rho_e(\mathbf{r} | \mathbf{r}_h)$) by performing coherent wavefunction summation.
*   **Smart Thresholding:** Optimizes computational cost by identifying dominant $k$-points/bands and generating optimized input snippets for FHI-aims.

## Input contract

For periodic BSE, request `output bse_eigenvectors` in FHI-aims and keep `control.in`, `aims.out`, and the resulting `bse_eigenvector.csc` together. Run `exciview` and enter that directory; ExciView derives the full k-grid, active valence/conduction bands, cell volume, and BSE dimension and cross-checks them against the ELSI file. State indices are zero-based. The current metadata reader deliberately rejects shifted/irreducible grids, SOC, spin polarization, non-TDA runs, malformed CSC data, and non-unit exciton vectors.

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

## Spectrum CSV export

Generate a reproducible spectrum directly from a validated run directory:

```sh
exciview-spectrum RUN_DIRECTORY spectrum.csv \
  --broadening lorentzian --width 0.20 \
  --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

`--broadening`, `--width`, the energy limits, and `--axis` are explicit scientific inputs. The axis may be `x`, `y`, `z`, or `average`. The CSV header records these choices together with the detected k-point count, cell volume, FHI-aims version/commit, and transition-dipole SHA-256. Existing files are protected unless `--force` is supplied.

## Golden validation

The repository stores only a small manifest; the real Si validation artifact remains on Euler. Validate an exact artifact copy with:

```sh
exciview-validate RUN_DIRECTORY validation/si-777-1v1c.json
```

This checks run metadata, file sizes and SHA-256 hashes, every ELSI CSC column, and all eigenvector norms.

## 📋 Workflow

The tool operates via an interactive menu with four main analysis pipelines:

### 1. Atomic Population Pipeline (Mulliken)
*   **Phase 1 (Screening):** Scans the binary BSE file to identify dominant $k$-points ($W_k > \epsilon$) and generates a `mulliken_snippet.in` for FHI-aims.
*   **Phase 2 (Analysis):** Maps the resulting FHI-aims `band_mulliken` outputs back to the BSE weights to compute the final spatial distribution and orbital character.

### 2. Average Density Pipeline (Volumetric)
*   **Phase 3 (Cube Generation):** Identifies significant hole/electron (k-point, band) pairs, records full, retained, and omitted probability mass, and generates a `cube_snippet.in` requesting `eigenstate_density`.
*   **Phase 4 (Summation):** Requires exactly one nonzero `.cube` per snippet request, verifies active-space mapping and identical shape, origin, voxel vectors, cell/PBC, and atoms, then writes retained-weight-normalized `avg_hole_state_X.cube` and `avg_elec_state_X.cube`. Missing, duplicate, or inconsistent artifacts fail before either output is written.

### 3. Brillouin Zone & Band Analysis
*   **Phase 5 (Statistics):** Performs a pure statistical analysis of the BSE eigenvector to report the dominant $k$-points and the dominant band transitions (e.g., HOMO-1 $\to$ LUMO) responsible for the excitation.

### 4. Conditional Density Pipeline (To be added)
*   **Phase 6 (Input Gen):** Generates input requests for raw `eigenstate` wavefunctions (preserving phase information) for relevant bands.
*   **Phase 7 (Coherent Sum):** Asks for a fixed hole coordinate $\mathbf{r}_h$, extracts hole amplitudes, computes mixing coefficients, and constructs the conditional electron density $\rho_{cond}(\mathbf{r})$.

## 🛠 Roadmap / To-Do

- [x] **Volumetric Plotting:** Generate `.cube` files for average hole/electron density visualization.
- [ ] **Conditional Density:** Calculate electron density distribution for a fixed hole position.
- [ ] **Molecular Analysis:** Support for finite systems (Molecules) covering LR-TDDFT, BSE, and full-frequency GW analysis.

## 📦 Requirements
*   Python 3.x
*   NumPy
*   SciPy
*   **ASE (Atomic Simulation Environment)** (Required for Cube file operations)

## ✉️ Contact
For questions or issues, please contact **Ruiyi Zhou** (ruiyi.zhou@phys.chem.ethz.ch) at ETH Zurich.
