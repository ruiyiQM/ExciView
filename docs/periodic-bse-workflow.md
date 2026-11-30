# Periodic FHI-aims BSE workflow

This is the supported end-to-end ExciView workflow. It applies only to spin-unpolarized TDA BSE on a full, unshifted regular k-grid.

## 1. Prepare one complete run directory

Keep the scientific inputs and outputs together. At minimum ExciView requires:

- `control.in` and `geometry.in`;
- a completed `aims.out` ending in the normal FHI-aims completion marker;
- `bse_eigenvector.csc`, requested with `output bse_eigenvectors`;
- `BSE_transition_dipole.dat` for optical spectra.

The BSE active band window in `control.in` must match the run. A representative periodic setup contains `k_grid`, `collect_eigenvectors .true.`, `output bse_eigenvectors`, `neutral_excitation bse`, `bse_s_t`, `state_lower_limit`, and `state_upper_limit`. Obtain the exact syntax and scientifically converged settings from the documentation for the FHI-aims revision being used. Do not infer a grid, band window, phase convention, or normalization from filenames.

Immediately check the directory:

```sh
exciview RUN_DIRECTORY
```

ExciView cross-checks the control file, output metadata, k-point sequence, active space, and ELSI dimension before loading a state. State indices shown by ExciView are zero-based.

## 2. Export a spectrum

```sh
exciview-spectrum RUN_DIRECTORY spectrum.csv \
  --broadening lorentzian --width 0.20 \
  --energy-min 0 --energy-max 10 --step 0.01 --axis x
```

The CSV header records schema and software versions, all spectrum parameters, FHI-aims provenance, the k-point count and cell volume, and the transition-dipole SHA-256. Existing output is protected unless `--force` is supplied.

## 3. Export an exciton result

```sh
exciview-report RUN_DIRECTORY STATE_INDEX state-result --retained-mass 0.99
```

This reads one ELSI CSC column and writes `state-result.json` plus `state-result.npz` containing complex coefficients, weights, k-point/band marginals, dominant transitions, energies, raw transition dipoles, `|S|²`, software versions and input hashes. The primary-source contract is insufficient to derive a unique dimensionless oscillator strength, so the JSON records it as unavailable.

The interactive option 5 prints a text view derived from the same structured statistics.

## 4. Generate and analyze Mulliken requests

Select interactive option 1 and enter a retained probability-mass percentage. ExciView selects the fewest k-points reaching that target and writes `mulliken_snippet.in`. Run those `band_mulliken` requests with a matching calculation, then select option 2 and provide the output pattern and starting sequence number.

ExciView rejects missing/duplicate files, snippet-label/coordinate mismatches, mismatched file k-point headers, absent or overlapping active bands, inconsistent atoms/orbital columns, conflicting duplicate rows, nonfinite values, and failed population closure before output. Successful analysis writes `exciton_analysis_state_X.dat`, `mulliken_state_X.json`, and `mulliken_state_X.npz` with source hashes and retained/omitted mass.

## 5. Generate average-density requests

In the same session select option 3 and enter the retained probability-mass target as a percentage. ExciView writes `cube_snippet.in` and reports:

- full probability mass;
- retained probability mass;
- omitted probability mass.

Inspect the snippet. Append it to a control file with an explicit, scientifically chosen cube origin, voxel vectors, and dimensions for every request. ExciView does not guess cube geometry. In FHI-aims 260824, `cube origin` is the **grid center** (not the first cube-file point), edge vectors are entered in Å, and `cube_content_unit bohr` selects consistent density/voxel units. Check these semantics for the exact FHI-aims revision in use; a wrong center can generate nonfinite values and will be rejected.

Run FHI-aims with the same geometry, electronic settings, BSE active space, and quasiparticle input. Keep the resulting `control.in`, `aims.out`, ELSI file, snippet, and cubes together. If the BSE result changes, regenerate the snippet from the final ELSI file before summing.

## 6. Build average electron and hole densities

Run `exciview` on the final directory, load the same state, and choose option 4. Supply the cube content unit explicitly (`bohr^-3` or `angstrom^-3`) and a Python format pattern with band first and k-point second, for example:

```text
/path/to/run/cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube
```

Before either output is written, ExciView requires exactly one finite, nonnegative, nonzero cube per request and identical shape, origin, voxel vectors, cell/PBC, atomic numbers, and positions. It writes:

- `avg_hole_state_X.cube` and `avg_elec_state_X.cube`;
- `average_density_state_X.json` and `average_density_state_X.npz`, including explicit units and density integrals.

Each density is divided by its retained probability mass. It is an incoherent average of `|psi|^2`, not a conditional exciton density.

## 7. Record a reproducible golden artifact

Large run files should remain in controlled storage. Commit a small schema-versioned manifest containing exact FHI-aims commits, scientific parameters, file byte sizes and SHA-256 hashes, expected ELSI norms, and—when applicable—average-density grid/data hashes. Validate an exact artifact copy with:

```sh
exciview-validate RUN_DIRECTORY validation/MANIFEST.json --json
```

The JSON result uses `schema_version: 1`. `tests/fixtures/synthetic_periodic/` is the machine-only contract fixture. Human-facing, independently authored synthetic MgO workflows live in `examples/mulliken/` and `examples/average_density/`; their expected outputs demonstrate population analysis and visible spatially varying average densities, but are not physical benchmark data. The real Si manifest validates a private hash-pinned cube and Mulliken artifact; the constructed quasiparticle scissor case validates data flow and normalization, not a published physical GW/BSE result.

## Common failures

| Message or symptom | Meaning and action |
| --- | --- |
| `Incomplete FHI-aims run` | Use a normally completed run; do not mix partial outputs. |
| k-point order/grid error | Shifted, irreducible, reordered, or inconsistent grids are unsupported. |
| ELSI dimension or normalization error | The binary does not belong to the detected active space/run, or the exporter is invalid. |
| `Missing cube` | Generate the exact `(band, k-point)` request from the snippet. |
| `Ambiguous cube mapping` | Tighten the glob or remove duplicate artifacts. |
| `identically zero` | The cube is not a valid eigenstate density; rerun FHI-aims. |
| `grid/atoms differ` | Regenerate all requested cubes with one explicit grid and structure. |
| snippet/state/retained-mass mismatch | Do not reuse a snippet from another eigenvector, state, or retained-mass target. |
| Conditional density requested | Unsupported until a validated complex-wavefunction phase and normalization contract exists. |
