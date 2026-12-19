# Tutorial: Average Exciton Hole and Electron Densities

When you finish a periodic Bethe–Salpeter equation (BSE) calculation in **FHI-aims** or
**HGAQ/LibBSE**, the fastest way to see *where* the hole and electron sit inside the unit cell is
to form the **average (diagonal-band) hole and electron densities**. Unlike a coherent conditional
density (`exciview-conditional`), an average density does not require fixing one particle at a
reference coordinate or exporting complex Bloch orbital phases—it weights ordinary FHI-aims
`eigenstate_density` `.cube` files directly by the BSE band and $\mathbf{k}$-point marginals.

In this tutorial you will:

1. Run the **offline synthetic MgO example** in under a minute to see every output file and
   validation check.
2. Follow the complete **FHI-aims / LibBSE workflow**: generating `cube_snippet.in`, exporting
   `eigenstate_density` cubes safely, and summing them with `exciview`.
3. Understand **TDA vs. Full-BSE (`v0.5.0`) unrelaxed weights**, **retained vs. omitted
   probability mass**, and explicit **`bohr^-3` / `angstrom^-3` units**.
4. Visualize the resulting hole and electron clouds in **VESTA**.

---

## Prerequisites

Average-density `.cube` I/O requires **ASE** in addition to the NumPy core. Install the full
optional extras from the repository root:

```sh
python -m pip install ".[full]"
```

*(If you omit `[full]`, `exciview-report` and reciprocal-space inspection still work, while menu
option `4` will fail cleanly with `ImportError: ASE is required for cube operations.`)*

---

## 1. Five-minute offline warm-up (synthetic MgO)

Before touching a full FHI-aims run, run the self-contained synthetic MgO example included in the
repository (note: this fixture is a synthetic workflow test, not a physical MgO exciton):

```sh
python examples/average_density/run.py /tmp/exciview-mgo-density
exciview-validate examples/average_density/input \
  examples/average_density/input/manifest.json --json
```

Inspect `/tmp/exciview-mgo-density/`:

- `avg_hole_state_0.cube` and `avg_elec_state_0.cube` — normalized 3D hole and electron densities
  (in this synthetic fixture, O-centered hole and Mg-centered electron on a $24^3$ grid).
- `average-density.json` and `average-density.npz` — hash-linked provenance bundle recording
  grid geometry, every input cube's SHA-256, `density_unit: "bohr^-3"`, `weights`, and numerical
  integrals (`integrals.hole = 0.999996`, `integrals.electron = 0.999996`).

Look closely at two metadata keys in `average-density.json`:

```json
"approximation": "diagonal_band_approximation",
"incoherent_marginal": true
```

These remind you what an average density is: a weighted sum of individual Kohn–Sham band densities
$|\psi_{n\mathbf{k}}(\mathbf{r})|^2$ that drops inter-band phase coherences. To inspect coherent
electron–hole correlation $\rho_e(\mathbf{r}_e \mid \mathbf{r}_h)$, use
[`exciview-conditional`](../periodic-bse-workflow.md#7-compute-a-conditional-density).

---

## 2. End-to-end FHI-aims / LibBSE workflow

### Step 1 — Inspect the exciton state and generate `cube_snippet.in`

Start from a completed FHI-aims TDA BSE directory (containing `control.in`, `geometry.in`,
`aims.out`, and `bse_eigenvector.csc`) or a LibBSE directory / NPZ archive.

For a quick non-interactive check of reciprocal-space weights on the bundled rock-salt LiF
Full-BSE example, run:

```sh
exciview-report examples/conditional_density/input 0 /tmp/lif-full \
  --bse-mode full --retained-mass 1
```

To generate FHI-aims `eigenstate_density` cube requests, launch the interactive CLI:

```sh
# Native FHI-aims TDA directory:
exciview RUN_DIRECTORY

# Or a LibBSE Full-BSE directory:
exciview examples/conditional_density/input --bse-mode full
```

*(For a LibBSE `.npz` archive created by `exciview-import-libbse`, omit `--bse-mode`; ExciView
reads the stored TDA or Full-BSE mode automatically.)*

Inside the interactive menu:

1. Select the **zero-based** exciton state index (e.g., `0`). For a LibBSE directory, press Enter
   at the two extra prompts (`LibBSE channel [singlet]` and `First conduction band [auto]`) to
   accept the defaults (or supply explicit values if needed).
2. Choose option **`3`** (`[Volumetric] Generate Inputs (Avg)`).
3. Enter the **retained probability mass percentage** (for example, `99` to capture 99% of the
   hole and electron weights with the fewest cubes, or `100` to export every nonzero band/k-point).

ExciView writes `cube_snippet.in` into the **current working directory**. For a **TDA** run, the
snippet looks like:

```text
# ExciView average-density cube requests | state 0
# retained_mass_target=0.99
# hole_full_weight=1
# hole_retained_weight=0.9914
# hole_omitted_weight=0.0086
# electron_full_weight=1
# electron_retained_weight=0.9932
# electron_omitted_weight=0.0068

# Hole
output cube eigenstate_density 40
   cube kpoint 1
...
# Electron
output cube eigenstate_density 41
   cube kpoint 1
...
```

For a **LibBSE Full-BSE** run (`--bse-mode full`), ExciView also prints a notice and embeds an
explicit definition on line 2 of `cube_snippet.in`. For state 0 of the bundled LiF example:

```text
# bse_approximation=full; definition=unrelaxed_difference_density_attachment_detachment; promotion_number=1.00044891020963
```

Notice that `cube kpoint` indices inside `cube_snippet.in` are **one-based** (matching FHI-aims's
native z-fastest k-point ordering), whereas ExciView's state indices are **zero-based**.

### Step 2 — Run FHI-aims to export `eigenstate_density` cubes

Append `cube_snippet.in` to a matching FHI-aims `control.in` (same `geometry.in`, functional,
basis, `k_grid`, and active band window as the BSE calculation) and add explicit cube-grid
settings for each block:

```text
# Place before the `species` defaults section; verify semantics for your FHI-aims revision
cube_content_unit bohr
output cube eigenstate_density 40
   cube kpoint 1
   cube origin  2.014  2.014  2.014      # grid CENTER in Å (not first corner!)
   cube edge   24  0.16783  0.00000  0.00000
   cube edge   24  0.00000  0.16783  0.00000
   cube edge   24  0.00000  0.00000  0.16783
```

> **Critical FHI-aims `cube origin` convention:** In FHI-aims, `cube origin` is the **center of
> the cube grid** in Å, *not* the first corner voxel, and `cube edge` vectors are in Å. Setting
> `cube_content_unit bohr` ensures density values are written in $\mathrm{bohr}^{-3}$ (matching
> Gaussian cube voxel units). Keep the grid dimensions, origin, and edge vectors **identical**
> across every requested `(band, kpoint)` cube.

### Step 3 — Sum cubes into average hole and electron densities

Once FHI-aims finishes, run `exciview` from the **same working directory** containing
`cube_snippet.in` (menu `4` reads `./cube_snippet.in` and writes all outputs into the current
working directory), load the same run and state index, and select option **`4`**
(`[Volumetric] Sum Cubes (Avg)`):

1. **Pattern:** Enter a Python format pattern with **band index first** and **k-point index
   second**:
   ```text
   /path/to/run/cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube
   ```
2. **Cube density unit:** Enter `bohr^-3` (if you used `cube_content_unit bohr`) or `angstrom^-3`.

Before writing anything, ExciView verifies that every `(band, kpoint)` request in
`cube_snippet.in` matches **exactly one** finite, nonnegative, nonzero `.cube` file and that all
cubes share identical grid shape, origin, voxel spacing, cell/PBC, atomic numbers, and positions.
On success it writes:

- `avg_hole_state_X.cube` and `avg_elec_state_X.cube`
- `average_density_state_X.json` and `average_density_state_X.npz`

*(Keep `cube_snippet.in`, the input cubes, and the final BSE run together; if you re-run BSE with
different parameters, regenerate `cube_snippet.in` before summing.)*

---

## 3. TDA vs. Full-BSE (`v0.5.0`) weights and retained mass

### How transition weights are defined

| Approximation | Normalization check | Transition weight $w_{\mathbf{k}vc}$ | Band marginals |
| --- | --- | --- | --- |
| **TDA** (FHI-aims / LibBSE) | $\lVert X \rVert^2 = 1$ | $\lvert X_{\mathbf{k}vc} \rvert^2$ | $w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}$, $w^{(e)}_{\mathbf{k}c} = \sum_v w_{\mathbf{k}vc}$ |
| **Full-BSE** (LibBSE `v0.5.0`, `--bse-mode full`) | Symplectic $\lVert X \rVert^2 - \lVert Y \rVert^2 = 1$ | $\dfrac{\lvert X_{\mathbf{k}vc} \rvert^2 + \lvert Y_{\mathbf{k}vc} \rvert^2}{N_+}$, where $N_+ = \lVert X \rVert^2 + \lVert Y \rVert^2$ | Same sums over $c$ (hole detachment on valence) and $v$ (electron attachment on conduction) |

Key physics points for **Full-BSE (`v0.5.0`)**:

- **Unrelaxed attachment/detachment definition:** Before dividing by the promotion number
  $N_+ = \|X\|^2 + \|Y\|^2$, both the hole detachment block (valence bands) and the electron
  attachment block (conduction bands) have total mass $N_+$, so their difference conserves charge.
  Orbital relaxation is not included (`relaxation: "unrelaxed"`).
- **Distinct from the conditional-density marginal:** Integrating the coherent Full-BSE
  transition-density intensity from `exciview-conditional` over one particle places $Y$ weight
  into the *opposite* band sectors (hole weight on conduction bands, electron weight on valence
  bands). By contrast, average densities keep each particle in its own band sector—which is why
  the JSON explicitly records `"not_marginal_of_conditional_intensity": true`. The two definitions
  coincide in TDA ($Y = 0$).
- **Degenerate states:** Individual states inside a degenerate multiplet (e.g., triply degenerate
  $T_{1u}$ excitons in LiF) can redistribute weight under arbitrary basis rotations; check
  reciprocal weights across the full multiplet with `exciview-report` before interpreting a
  single component.

### Retained vs. omitted probability mass

In periodic solids with dense $\mathbf{k}$-meshes, dozens of tiny-weight `(k, band)` pairs may
contribute less than 1% of the exciton norm. Setting a retained-mass target (e.g., `99%` in menu
`3`) lets ExciView sort positive weights in descending order and select the **fewest** cubes
whose cumulative weight reaches the target:

$$
\bar{\rho}_{h}(\mathbf{r}) = \frac{1}{W_h^{\mathrm{ret}}} \sum_{(\mathbf{k},v) \in \mathcal{S}_h} w^{(h)}_{\mathbf{k}v}\,\rho_{v\mathbf{k}}(\mathbf{r}),
\qquad
W_h^{\mathrm{ret}} + W_h^{\mathrm{omit}} = W_h^{\mathrm{full}} = 1.
$$

Because ExciView divides by the retained weight $W^{\mathrm{ret}}$ (and never silently rescales
by a noisy grid sum), the output `.cube` integrates to $\approx 1$ while
`average_density_state_X.json` explicitly reports `weights.{hole,electron}.{full,retained,omitted}`
so you know exactly how much weight was truncated.

---

## 4. Units (`bohr^-3` vs. `angstrom^-3`) and VESTA visualization

### Why ExciView asks for the density unit explicitly

Gaussian `.cube` files store atomic positions and voxel vectors in **bohr**, but the file header
does not standardize whether volumetric grid values are in $\mathrm{bohr}^{-3}$ or
$\mathrm{Å}^{-3}$ (which differ by a factor of $a_0^{-3} \approx 6.7483$). ExciView therefore
requires you to declare `bohr^-3` or `angstrom^-3` explicitly, preserves that exact unit in
`avg_hole_state_X.cube` and `avg_elec_state_X.cube`, and uses it to verify `integrals.hole` and
`integrals.electron` ($\approx 1.0$) in the JSON bundle.

### Step-by-step VESTA visualization

1. **Open the hole density:** *File → Open* `avg_hole_state_0.cube` (try the offline MgO output
   in `/tmp/exciview-mgo-density/` first).
2. **Overlay the electron density with an independent color:** Go to *Edit → Edit Data → Phase*,
   click **Import...**, and select `avg_elec_state_0.cube` as a second **Phase** (optionally hide
   duplicate atoms in Phase 2 under *Objects → Phases*) so both clouds sit on the same crystal
   lattice with separate colors. *(Alternatively, open the two `.cube` files in side-by-side VESTA
   windows; do not use Volumetric Data → Add, which sums the two scalar fields into one surface.)*
3. **Configure isosurfaces:**
   - Open *Properties → Isosurfaces* and select each Phase in turn.
   - Enable **Positive** only (average densities are strictly nonnegative).
   - Start at **`0.005 bohr⁻³`** (scan `0.002`–`0.01 bohr⁻³` to widen or tighten the lobes; if
     your cube is in `angstrom^-3`, multiply those starting isovalues by $\sim 6.75$, i.e.,
     `0.015`–`0.07 Å⁻³`).
   - Color the hole and electron surfaces differently (e.g., teal/blue for hole on anions,
     amber/orange for electron on cations).
4. **Periodic view:** Use *Boundary...* to display a $2\times 2\times 2$ supercell if the exciton
   lobes straddle the unit-cell boundary.

---

## 5. Common pitfalls

| Error or symptom | Cause | Fix |
| --- | --- | --- |
| `ImportError: ASE is required for cube operations.` | Installed NumPy-only core (`pip install .`) | Install full extras: `python -m pip install ".[full]"`. |
| `Missing cube for band B, k-point K` | Format pattern order swapped or cube not exported | Verify `{:05d}` (band) comes **first** and `{:04d}` (1-based k-point) **second**, and every request in `cube_snippet.in` ran. |
| `Ambiguous cube mapping` | Glob matched multiple runs in the same folder | Tighten the directory/prefix or move old `.cube` files out of the run folder. |
| `grid/atoms differ` | Cubes were generated with inconsistent grid origins, edges, or geometries | Regenerate all requested cubes with one identical grid block and structure. |
| `integrals.hole` is `~6.75` or `~0.148` instead of `~1.0` | Declared `bohr^-3` for an `angstrom^-3` cube (or vice versa) | Check `cube_content_unit` in FHI-aims `control.in` and re-run menu `4` with the matching unit. |
| `Cube requests do not map to the active BSE space` | Reused `cube_snippet.in` from a different state or active band window | Re-run menu `3` on the current state to write a fresh `cube_snippet.in`. |

---

**See also:** [Periodic BSE workflow](../periodic-bse-workflow.md) · [Theory & conventions](../theory.md#4-reciprocal-space-weights-mulliken-projections-and-average-densities) · [Data contract (Full-BSE averages)](../data-contract.md#libbse-full-bse-averages) · [DTO tutorial](dto.md)
