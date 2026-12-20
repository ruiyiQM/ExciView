# Tutorial: Average Exciton Hole and Electron Densities

When you finish a periodic Bethe–Salpeter equation (BSE) calculation in **FHI-aims** or
**HGAQ/LibBSE**, the quickest real-space check of where the hole and electron sit inside the unit
cell is the **average (band-averaged) density**. Unlike a coherent conditional density
(`exciview-conditional`), it needs no fixed hole coordinate or complex Bloch orbital phases—it
weights standard FHI-aims `eigenstate_density` `.cube` files directly by the BSE band and
$\mathbf{k}$-point weights.

In this tutorial you will:

1. Run the **offline synthetic MgO example** to inspect the output files and density slices.
2. Follow the **FHI-aims / LibBSE workflow** from `cube_snippet.in` to summed `.cube` densities.
3. Understand **TDA vs. Full-BSE weights**, **weight cutoffs**, and **`bohr^-3` / `angstrom^-3`
   units**, then visualize the densities in **VESTA**.

---

## Prerequisites

Writing `.cube` files requires **ASE**. Install ExciView with optional dependencies from the
repository root:

```sh
python -m pip install ".[full]"
```

*(Without `[full]`, `exciview-report` still works, while menu `4` raises `ImportError: ASE is required for cube operations.`)*

---

## 1. Offline warm-up (synthetic MgO)

Run the bundled synthetic MgO example (a small test dataset for checking the workflow):

```sh
python examples/average_density/run.py /tmp/exciview-mgo-density
exciview-validate examples/average_density/input \
  examples/average_density/input/manifest.json --json
```

This writes `avg_hole_state_0.cube` and `avg_elec_state_0.cube`, along with `average-density.json`
and `average-density.npz` (density in $\mathrm{bohr}^{-3}$, with both hole and electron densities
integrating to `1.0`).

<!-- EXCIVIEW_FIGURE:avg-density-mgo -->

Because average densities sum individual Kohn–Sham band densities
$\lvert\psi_{n\mathbf{k}}(\mathbf{r})\rvert^2$ without inter-band interference, they show where
holes and electrons sit inside the unit cell but omit electron–hole correlation. For the coherent
conditional density $\rho_e(\mathbf{r}_e \mid \mathbf{r}_h)$, use
[`exciview-conditional`](../periodic-bse-workflow.md#7-compute-a-conditional-density).

---

## 2. End-to-end FHI-aims / LibBSE workflow

### Step 1 — Inspect weights and generate `cube_snippet.in`

For a fast non-interactive check of reciprocal-space weights on the bundled rock-salt LiF Full-BSE
run:

```sh
exciview-report examples/conditional_density/input 0 /tmp/lif-full \
  --bse-mode full --retained-mass 1
```

To generate FHI-aims `eigenstate_density` requests, launch the interactive CLI:

```sh
# Native FHI-aims TDA directory:
exciview RUN_DIRECTORY

# Or a LibBSE Full-BSE directory (omit --bse-mode for an imported LibBSE .npz):
exciview examples/conditional_density/input --bse-mode full
```

Inside the menu:

1. Select the **zero-based** exciton state index (e.g., `0`; for a LibBSE directory, press Enter to
   accept default `singlet` channel and `auto` conduction band).
2. Choose **`3`** (`[Volumetric] Generate Inputs (Avg)`).
3. Enter the **retained weight** (`--retained-mass`, e.g., `99` to keep 99% of the total weight
   with the fewest cubes, or `100` for all nonzero `(band, kpoint)` terms).

ExciView writes `cube_snippet.in` into the **current working directory** using FHI-aims's
**one-based** `cube kpoint` indices (with header comments recording the BSE mode and weight
convention).

### Step 2 — Export `eigenstate_density` cubes in FHI-aims

Append `cube_snippet.in` to a matching FHI-aims `control.in` (identical geometry, functional,
basis, `k_grid`, and active band window) and add one identical cube grid block to every request:

```text
# Place before the species blocks in control.in
cube_content_unit bohr
output cube eigenstate_density 40
   cube kpoint 1
   cube origin  2.014  2.014  2.014      # grid CENTER in Å (not first corner!)
   cube edge   24  0.16783  0.00000  0.00000
   cube edge   24  0.00000  0.16783  0.00000
   cube edge   24  0.00000  0.00000  0.16783
```

> **Critical FHI-aims convention:** `cube origin` is the **center** of the cube grid in Å (not the
> first voxel corner), and `cube edge` vectors are in Å. Setting `cube_content_unit bohr` writes
> densities in $\mathrm{bohr}^{-3}$. Keep grid shape, origin, and edges identical across all cubes.

### Step 3 — Sum cubes with `exciview`

Run `exciview` from the **same working directory** containing `cube_snippet.in`, load the same run
and state index, and select **`4`** (`[Volumetric] Sum Cubes (Avg)`):

1. Enter a Python format pattern with **band index first** and **1-based k-point index second**:
   ```text
   /path/to/run/cube_*_eigenstate_density_{:05d}_spin_1_k_point_{:04d}.cube
   ```
2. Declare the cube density unit explicitly: `bohr^-3` (if you used `cube_content_unit bohr`) or
   `angstrom^-3`.

ExciView checks that all requested `.cube` files share the same grid and writes
`avg_hole_state_X.cube`, `avg_elec_state_X.cube`, `average_density_state_X.json`, and
`average_density_state_X.npz`.

---

## 3. TDA vs. Full-BSE weights and weight cutoff

![Comparison of TDA and Full-BSE attachment/detachment weights and weight cutoff](../assets/avg-density-weights-light.svg)

| Approximation | Normalization | Transition weight $w_{\mathbf{k}vc}$ | Band weights |
| --- | --- | --- | --- |
| **TDA** (FHI-aims / LibBSE) | $\lVert X \rVert^2 = 1$ | $\lvert X_{\mathbf{k}vc} \rvert^2$ | $w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}$, $w^{(e)}_{\mathbf{k}c} = \sum_v w_{\mathbf{k}vc}$ |
| **Full-BSE** (LibBSE) | $\lVert X \rVert^2 - \lVert Y \rVert^2 = 1$ | $\dfrac{\lvert X_{\mathbf{k}vc} \rvert^2 + \lvert Y_{\mathbf{k}vc} \rvert^2}{N_+}$, $N_+ = \lVert X \rVert^2 + \lVert Y \rVert^2$ | $w^{(h)}_{\mathbf{k}v} = \sum_c w_{\mathbf{k}vc}$, $w^{(e)}_{\mathbf{k}c} = \sum_v w_{\mathbf{k}vc}$ |

**Full-BSE uses unrelaxed (no orbital-relaxation) attachment/detachment densities.** Before dividing
by $N_+ = \lVert X \rVert^2 + \lVert Y \rVert^2$, both the valence detachment and conduction
attachment weights sum to $N_+$. Unlike the spatial integral of a coherent Full-BSE conditional
density—where $Y$ mixes valence and conduction sectors—this definition keeps holes on valence bands
and electrons on conduction bands. (In TDA, $Y = 0$ and both definitions coincide.)

**Weight cutoff and renormalization.** Sorting weights in descending order and keeping the smallest
subset $\mathcal{S}_h$ reaching your chosen cutoff (e.g., 99%) avoids exporting dozens of negligible
cubes:

$$
\bar{\rho}_{h}(\mathbf{r}) = \frac{1}{W_h^{\mathrm{ret}}} \sum_{(\mathbf{k},v) \in \mathcal{S}_h} w^{(h)}_{\mathbf{k}v}\,\rho_{v\mathbf{k}}(\mathbf{r}),
\qquad
W_h^{\mathrm{ret}} + W_h^{\mathrm{omit}} = 1.
$$

ExciView divides by $W^{\mathrm{ret}}$ and records the retained and omitted weights in the JSON
summary. For degenerate multiplets (e.g., LiF $T_{1u}$), inspect all degenerate states with
`exciview-report` before interpreting a single component.

---

## 4. Units (`bohr^-3` vs. `angstrom^-3`) and VESTA visualization

Gaussian `.cube` headers store coordinates in bohr but leave volumetric density units unspecified
($1\ \mathrm{bohr}^{-3} \approx 6.7483\ \mathrm{Å}^{-3}$). Declaring `bohr^-3` or `angstrom^-3`
preserves your exact unit in the output `.cube` files and validates `integrals.{hole,electron}`
($\approx 1.0$).

1. **Open the hole density:** *File → Open* `avg_hole_state_0.cube` (try `/tmp/exciview-mgo-density/`
   first).
2. **Overlay the electron density:** Go to *Edit → Edit Data → Phase*, click **Import...**, and add
   `avg_elec_state_0.cube` as a second **Phase** (optionally hide duplicate atoms under *Objects →
   Phases*; do not use *Volumetric Data → Add*, which merges both densities into one surface).
3. **Configure isosurfaces:** Under *Properties → Isosurfaces*, select each Phase in turn, enable
   **Positive** only, and assign distinct colors (e.g., cobalt/teal for hole, amber/orange for
   electron). Start at **`0.005 bohr⁻³`** (`0.002`–`0.01 bohr⁻³`; multiply by $\sim 6.75$ for
   `angstrom^-3`, i.e., `0.015`–`0.07 Å⁻³`).
4. **Periodic view:** Use *Boundary...* to show a $2\times 2\times 2$ supercell when lobes straddle
   the cell boundary.

---

## 5. Common pitfalls

| Error or symptom | Cause | Fix |
| --- | --- | --- |
| `ImportError: ASE is required for cube operations.` | Installed without optional dependencies | Install `python -m pip install ".[full]"`. |
| `Missing cube for band B, k-point K` | Format placeholders swapped or missing cube | Put `{:05d}` (band) **first** and `{:04d}` (1-based k-point) **second**. |
| `Ambiguous cube mapping` | Glob matched multiple runs in one folder | Tighten directory/prefix or separate old cubes. |
| `grid/atoms differ` | Cubes exported on mismatched grids | Re-export all cubes with one identical grid block. |
| `integrals.hole` is `~6.75` or `~0.148` | Declared `bohr^-3` for `angstrom^-3` (or vice versa) | Match `cube_content_unit` in `control.in` and re-run menu `4`. |
| `Cube requests do not map to the active BSE space` | Stale `cube_snippet.in` from another state/window | Re-run menu `3` on the current state. |

---

**See also:** [Periodic BSE workflow](../periodic-bse-workflow.md) · [Theory & conventions](../theory.md#4-reciprocal-space-weights-mulliken-projections-and-average-densities) · [Data contract (Full-BSE averages)](../data-contract.md#libbse-full-bse-averages) · [DTO tutorial](dto.md)
