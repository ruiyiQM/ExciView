# ABACUS v0 conditional densities

This experimental route accepts scalar insulating runs with `nspin 1`,
`kpar 1`, `symmetry -1` and an unshifted full Gamma mesh. Use identical
KPT files for SCF and `get_wf`. Export complex Bloch orbitals as
`wfi<B>s1k<K>re.cube` and `wfi<B>s1k<K>im.cube` in Bohr⁻³ᐟ².
Band and k IDs start at one. Exciton indices start at zero.

## Stage a solver view and an analysis view

From the checkout, choose two new directories outside the raw exports.

```sh
python tools/stage_abacus_librpa.py --scf OUT.scf --librpa OUT.librpa \
  --solver solver --analysis analysis
```

The solver view uses the LibRPA `abacus-legacy` preset with `fn_vxc_scf vxc_out`.
Only the analysis view contains the five-column `bz_sampling_out`.
It also contains `band_out`, `KS_eigenvector_0.txt` and the alias hashes in
`abacus_stage.json`. Keep the raw inputs and preserve modification times
when copying run files. The QP result must be newer than the stage manifest.

Check the fresh result before running LibBSE. For example, for four occupied
and four virtual bands starting at state one, run the following from Python.

```python
from exciview.io.abacus import read_stru_out
from exciview.io.abacus_binding import validate_energy_qp_strict

validate_energy_qp_strict(
    "energy_qp", "analysis/band_out", read_stru_out("solver/stru_out").kpoints,
    nocc=4, nvirt=4, newer_than="analysis/abacus_stage.json",
)
```

The default window runs from `ncore + 1` through the last active virtual
band. Supply `nstates` for a different requested QP count. Retain the original
LibBSE settings and parameter echo. For analysis, use a copy of `libbse.in`
pointing `input_dir` at the analysis view, `qp_data` at the checked
`energy_qp` and `output_dir` at the actual eigenpair files. Record these path
changes. Set `input_format librpa`, `wavefunction_gauge native`,
`bse_use_fine_kgrid 0`, `bse_spin_types singlet` and `bse_tda tda` explicitly.

```sh
python -m exciview.conditional_cli run --source run --state 0 \
  --orbital-format abacus --orbitals OUT.get_wf --stru-out OUT.librpa/stru_out.txt \
  --binding-manifest binding.json --fix hole --atom 1 --output-prefix state0
```

## Binding evidence

Without a manifest, or with only a `type_to_z` map, the result records
`abacus_binding.status = incomplete`. The following example uses paths relative
to the binding JSON. Set `lat0` to the run's lattice constant in Bohr.

```json
{
  "type_to_z": {"1": "Si"},
  "lat0": 10.2,
  "restart_dir": "OUT.scf",
  "files": {
    "scf_input": "scf/INPUT",
    "get_wf_input": "get_wf/INPUT",
    "scf_kpt": "scf/KPT",
    "get_wf_kpt": "get_wf/KPT",
    "scf_log": "OUT.scf/running_scf.log",
    "get_wf_log": "OUT.get_wf/running_get_wf.log",
    "echo": "libbse.log",
    "overlaps": "overlaps.npy",
    "points": "ao_points.json"
  }
}
```

The optional top-level `sha256` object maps input paths to expected digests.
The CLI obtains the control, KS vectors and bands from the run. For standalone
`validate_binding(manifest, provider)` supply `control`, `ks` and `band_out`
in `files`. The overlap array has shape (Nk, NAO, NAO). Point JSON maps
each one-based `"k,band"` to rows `[ix, iy, iz, real, imag]` in Å⁻³ᐟ².
Supply independently evaluated complex AO sums at 12 or more distinct
zero-based grid points including boundary and interior sites and translated
images with unwrapped indices. Include nontrivial translations at non-Gamma k.

G0 compares ordered log tables and restart vectors. G1 compares the complex
KS coefficients directly and checks the AO metric. G2 checks the orbital Gram
matrix, half-voxel Bloch seams and supplied points. Failed checks raise errors.
Missing independent points leave the status incomplete. A `producer_verified`
result covers producer evidence only. The internal LibBSE frame remains
unverified. Gamma-only data cannot establish the Bloch sign.

The interpolator retains the printed k representative, including 2/3 or
−1/3. Their cell-periodic parts differ by one oscillation per cell, so
off-grid interpolation can differ by about 0.001 on a 48-plane grid.
