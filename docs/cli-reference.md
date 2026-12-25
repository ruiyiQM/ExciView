# CLI Reference

ExciView installs **8 command-line entry points** (defined in [`pyproject.toml`](../pyproject.toml)). All state, k-point, and NTO pair indices are **zero-based** unless explicitly noted as one-based (atom indices and `--v-start`/`--c-start` band indices).

Use `exciview COMMAND` or `python -m exciview COMMAND` with the same arguments
as the standalone scripts where available. Commands are `inspect`, `stage`,
`mulliken`, `average`, `report`, `conditional`, `nto`,
`dto`, `import` (for `exciview-import-libbse`), `spectrum` and `validate`.
For example, `exciview report run 0 scan_0.5` writes `scan_0.5.json` and
`scan_0.5.npz`. An existing output suffix (`.json`, `.npz`, `.cube`, `.dat` or
`.csv`) is replaced. Use `exciview run` for the menu in a directory named
`run`, or `exciview ./report` for a directory named after a command.

## Command overview

| Command | Purpose | Backends | Outputs |
| --- | --- | --- | --- |
| [`exciview`](#1-exciview) | Interactive menu-driven analysis | FHI-aims, LibBSE, ABACUS LR | Snippets, `.dat`, `.json`/`.npz`, `.cube` |
| [`exciview-conditional`](#2-exciview-conditional) | Prepare, validate, and compute coherent conditional densities | FHI-aims, LibBSE (TDA & Full-BSE), ABACUS | `.json`, `.npz`, optional `.cube` |
| [`exciview-nto`](#3-exciview-nto) | Per-k natural transition orbitals & coherent marginals | FHI-aims, LibBSE, ABACUS LR (TDA) | `.json`, `.npz`, optional `.cube` |
| [`exciview-report`](#4-exciview-report) | Single-state reciprocal-space weights & transitions | FHI-aims (TDA), LibBSE (TDA & Full-BSE) | `.json`, `.npz` |
| [`exciview-spectrum`](#5-exciview-spectrum) | Broadened optical absorption spectrum $\varepsilon_2(\omega)$ | FHI-aims ELSI (TDA) | `.csv` |
| [`exciview-import-libbse`](#6-exciview-import-libbse) | Gather LibBSE MPI rank shards into one NPZ archive | HGAQ/LibBSE (TDA & Full-BSE) | `.npz` |
| [`exciview-dto`](#8-exciview-dto) | Real-time dynamical transition orbitals | Occupied-orbital NPZ, QBACH | `.json`, `.npz`, optional `.cube` |
| [`exciview-validate`](#7-exciview-validate) | Verify a run directory against a manifest | FHI-aims golden / fixture runs | Text summary or JSON |

---

## Batch inspection and densities

- `exciview inspect RUN` also accepts `--source RUN`. It shows the producer,
  spin, mesh, bands, first excitation energies in eV and groups separated by
  gaps up to 0.0001 eV. Local file suggestions are provisional. Add
  `--state 0` to print reciprocal statistics. LibBSE directories default
  to singlet TDA. Use `--spin` and `--bse-mode full` for another channel.
- `exciview stage --scf OUT.scf --librpa OUT.librpa --solver solver --analysis analysis`
  creates two new [ABACUS views](abacus.md#stage-a-solver-view-and-an-analysis-view).
- `exciview mulliken prepare --source RUN` and `exciview average prepare --source RUN`
  select a fraction of 0.99 by default (`--retained-mass`). They write
  `mulliken_snippet.in` or `cube_snippet.in`. Set `--output` to change it.
  All three prepare commands require `--force` to replace a snippet.
- `exciview mulliken run --source RUN --files DIR --output-prefix out/mlk`
  reads `bandmlk*.out` by k-point. A quoted glob also works. For numbered
  files use `--files 'DIR/bandmlk{:04d}.out' --offset 1001`. ABACUS
  `--pbands` implies `--orbital-format abacus` and requires `--stru-out` and `--band-out`.
- `exciview average run --source RUN --orbitals DIR --cube-unit bohr^-3 --output-prefix out/avg`
  reads FHI-aims density cubes. You must specify their content unit as
  `bohr^-3` or `angstrom^-3`. For ABACUS, `--cube-unit` selects the output
  density unit and defaults to `bohr^-3`. ABACUS input
  amplitudes default to `bohr^-3/2` (`--orbital-unit`). See the
  [cube and NAO commands](abacus.md#mulliken-populations-and-average-densities).

The two density commands default to state 0 or the first stored archive ID.
FHI-aims runs look for the snippet beside the data, in the source, then in
the current directory. Use `--snippet` to choose explicitly. JSON/NPZ
prefixes default to `mulliken_state_X` and `average_density_state_X`.
Mulliken writes a matching DAT file. Average writes `avg_hole_state_X.cube`
and `avg_elec_state_X.cube` beside the bundle. Use separate directories
for multiple grids of the same state. Use `--force` to replace outputs.

## 1. `exciview`

Interactive entry point for single-state analysis.

```sh
exciview [run_directory] \
  [--orbital-format {aims,abacus,abacus-nao}] \
  [--producer {auto,fhiaims,libbse,abacus-lr}] \
  [--lr-layout FILE] [--lr-step N] [--ks-dir DIR] [--kmesh NX NY NZ] \
  [--spin {singlet,triplet,rpa,ipa}] [--bse-mode {tda,full}] [--version]
```

**Interactive menu options:**
- `1` — `[Mulliken] Generate Inputs` (FHI-aims or LibBSE)
- `2` — `[Mulliken] Analyze Output` (FHI-aims, LibBSE, or ABACUS LR TDA)
- `3` — `[Volumetric] Generate Inputs (Avg)` (FHI-aims or LibBSE)
- `4` — `[Volumetric] Average Density`
- `5` — `[Reciprocal] Band/BZ Analysis` (FHI-aims, LibBSE, or ABACUS LR TDA)
- `6` — `[Conditional] Generate Orbital Cube Inputs` (FHI-aims/LibBSE)
- `7` — `[Conditional] Calculate Conditional Density` (FHI-aims/LibBSE TDA & Full-BSE)
- `0` — Exit

*Note:* `--lr-layout`, `--lr-step`, `--ks-dir`, and `--kmesh` apply to ABACUS LR sources only.
LibBSE also accepts `--spin` and `--bse-mode`. Menus 1–5 support LibBSE
Full-BSE with [unrelaxed attachment and detachment weights](data-contract.md#libbse-full-bse-averages)
for reciprocal statistics and FHI-aims projections and cubes. With
[ABACUS orbitals](abacus.md#periodic-libbse-full-bse-analysis), use menu 2
for `pbands1.xml`, menu 4 for cubes or NAOs and `exciview-conditional run`
for coherent fields. Native ABACUS LR and internal BSE analysis requires TDA.

---

## 2. `exciview-conditional`

Subcommand-based CLI for coherent fixed-hole or fixed-electron conditional densities.

### `exciview-conditional prepare`

Generate FHI-aims orbital cube request snippets (`cube_cond_snippet.in`).

```sh
exciview-conditional prepare \
  --geometry GEOMETRY_IN --kmesh NX NY NZ \
  --nv NV --nc NC --v-start V_START --c-start C_START \
  [--grid GX GY GZ] [--origin X Y Z] [--output FILE] \
  [--charge Q] [--no-validation-cubes]
```

- Defaults: `--grid 24 24 24`, `--output cube_cond_snippet.in`, `--charge 0`.

### `exciview-conditional validate`

Verify orbital density closure and translated Bloch phases for a producer run.

```sh
exciview-conditional validate RUN_OR_ORBITAL_DIR \
  [--orbitals DIR] [--producer {auto,libbse,fhiaims}] \
  [--cube-unit {angstrom^-3/2,bohr^-3/2}] [--no-check-orbital-norm] \
  [--json [PATH]] [--force]
```

- Default `--cube-unit`: `angstrom^-3/2`.

### `exciview-conditional run`

Compute a conditional density for one exciton state or a degenerate subspace.

```sh
exciview-conditional run \
  --source SOURCE --orbitals ORBITALS \
  (--state S | --states S0 S1 ...) \
  (--position X Y Z | --atom INDEX [--offset DX DY DZ]) \
  [--fix {hole,electron}] \
  [--producer {auto,fhiaims,libbse,abacus-lr}] \
  [--orbital-format {aims,abacus,abacus-nao}] \
  [--spin {singlet,triplet,rpa,ipa}] [--bse-mode {tda,full}] \
  [--v-start V] [--c-start C] [--geometry FILE] \
  [--cube-unit {angstrom^-3/2,bohr^-3/2}] [--no-check-orbital-norm] \
  [--allow-unverified-gauge] [--degeneracy-tol EV] \
  [--output-prefix PREFIX] [--write-cube [PATH]] \
  [--cube-output-unit {bohr^-3,angstrom^-3}] \
  [--crop-cells CX CY CZ] [--crop-only] \
  [--save-wavefunction] [--legacy-npz-only] \
  [--source-root DIR] [--min-node-ratio R] [--force]
```

**ABACUS-specific flags (also shared by `exciview-nto run`):**
- Producer options: `--lr-layout FILE`, `--lr-step N`, `--ks-dir DIR`, `--kmesh NX NY NZ`.
- Orbital options: `--stru-out FILE`, `--binding-manifest FILE`, `--stru FILE`, `--grid NX NY NZ`, `--band-out FILE`, `--orb SPECIES FILE` (repeatable), `--nao-source {ks,dat,txt,gamma-dat,gamma-txt}`, `--overlaps FILE`.

**Key defaults:** `--fix hole`, `--producer auto`, `--orbital-format aims`, `--cube-unit` defaults to `angstrom^-3/2` for aims and `bohr^-3/2` for ABACUS cubes, `--output-prefix conditional_density`, `--cube-output-unit bohr^-3`, `--min-node-ratio 1e-8`.

---

## 3. `exciview-nto`

### `exciview-nto run`

Compute per-k natural transition orbitals (scalar TDA states) and optionally write coherent marginal and unweighted pair `.cube` densities.

```sh
exciview-nto run \
  --source SOURCE --state S --output-prefix PREFIX \
  [--producer {auto,fhiaims,libbse,abacus-lr}] \
  [--spin {singlet,triplet,rpa,ipa}] [--bse-mode {tda,full}] \
  [--v-start V] [--c-start C] [--source-root DIR] \
  [--orbitals DIR] [--orbital-format {aims,abacus,abacus-nao}] \
  [--cube-unit {angstrom^-3/2,bohr^-3/2}] \
  [--cube-output-unit {angstrom^-3,bohr^-3}] \
  [--pair K I] ... [--force]
```

- `--pair K I` is zero-based and repeatable; requires `--orbitals`.
- Accepts the same ABACUS producer and orbital flags listed under `exciview-conditional run`.
- Default `--cube-output-unit`: `bohr^-3`. See [nto.md](nto.md) for output schema and tie-group conventions.

---

## 4. `exciview-report`

Export a single-state reciprocal-space JSON + NPZ result bundle.

```sh
exciview-report RUN_DIRECTORY STATE_INDEX OUTPUT_PREFIX \
  [--retained-mass FRACTION] \
  [--spin {singlet,triplet,rpa,ipa}] [--bse-mode {tda,full}] [--v-start V] [--c-start C] [--force]
```

- `RUN_DIRECTORY`: native FHI-aims TDA directory, LibBSE directory, or LibBSE NPZ archive.
- `--bse-mode` defaults to `tda` for directories and the stored mode for archives. Use `full` for LibBSE Full-BSE.
- `--retained-mass` accepts a fraction in `(0, 1]` and defaults to `0.99`.
- `--spin`, `--v-start`, and `--c-start` apply to LibBSE inputs only.

---

## 5. `exciview-spectrum`

Compute a broadened $\varepsilon_2(\omega)$ optical absorption spectrum CSV from FHI-aims `BSE_transition_dipole.dat`.

```sh
exciview-spectrum RUN_DIRECTORY OUTPUT_CSV \
  --broadening {gaussian,lorentzian} \
  --width EV \
  --energy-min EV --energy-max EV [--step EV] \
  --axis {x,y,z,average} [--force]
```

- Required flags: `--broadening`, `--width`, `--energy-min`, `--energy-max`, `--axis`.
- Default `--step`: `0.01` eV.

---

## 6. `exciview-import-libbse`

Gather LibBSE rank-local MPI excitation shards into a single self-contained NPZ archive.

```sh
exciview-import-libbse RUN_DIR \
  --v-start V_START --c-start C_START \
  [--spin {singlet,triplet,rpa,ipa}] [--bse-mode {tda,full}] \
  [-o OUTPUT | --output OUTPUT] \
  [--mulliken-dir DIR] [--states S0 S1 ...]
```

- `--v-start` and `--c-start` are required one-based band starts.
- Defaults: `--spin singlet`, `--bse-mode tda`, `-o/--output excitons.npz`.
- An existing archive is overwritten with a warning on standard error.
- `--states` exports a subset of original zero-based state indices (preserving original IDs inside the NPZ).

---

## 7. `exciview-validate`

Validate a run directory against a schema-versioned manifest (e.g., under `validation/` or `examples/*/input/manifest.json`).

```sh
exciview-validate RUN_DIRECTORY MANIFEST [--json]
```

- Returns exit code `0` (`PASS`) on full verification and `1` (`FAIL`) on any mismatch.

## 8. `exciview-dto`

```sh
exciview-dto run --source dto_input.npz --output-prefix out/dto [--frames 0 1 2] [--track-modes] [--sin-tol 1e-12] [--cos-tol 1e-12] [--ortho-tol 1e-10] [--force]
exciview-dto import-qbach --log qbach.out --output-prefix out/qbach [--spin-factor 2] [--cubes-dir DIR] [--write-density-cubes] [--force]
```

By default all frames are analyzed in descending pair-weight order within each k-point. The importer preserves QBACH ordering. See the [DTO guide](dto.md) for the input schema, tracking constraints and amplitude-to-density conversion.
