# Tutorial: Real-Time Dynamical Transition Orbitals (DTOs)

Dynamical transition orbitals (DTOs) decompose a real-time TDDFT trajectory of occupied Kohn–Sham
orbitals into paired **hole** and **excited-electron** orbitals at every time step—without
computing virtual orbitals and without assuming linear response.

In this tutorial you will:

1. Run the bundled **PySCF benzene** example (weak optical kicks and a passing proton) to track
   real-time excited populations and visualize the leading hole and electron orbitals.
2. Import a plane-wave **QBACH** benzene-plus-proton simulation with `exciview-dto import-qbach`,
   apply the $1/\Omega$ and $\cos^2\theta_p$ density normalizations, and resolve electron capture
   onto the departing proton.
3. Render the resulting hole and electron `.cube` files in **VESTA**.

Background: R. Zhou and Y. Kanai, *J. Chem. Phys.* **154**, 054107 (2021),
[DOI 10.1063/5.0035435](https://doi.org/10.1063/5.0035435) ·
[Conceptual overview (Blog)](https://ruiyiqm.github.io/blog/2026/dynamical-transition-orbitals/).

---

## Prerequisites

Install ExciView from the repository root (no optional dependencies are needed for `exciview-dto`
or the QBACH importer):

```sh
python -m pip install .
```

Running the optional PySCF trajectory generator in Section 2 additionally requires `pyscf` and
`scipy`.

---

## 1. Definitions

At time $t$ and a single $\mathbf{k}$-point, let $R = C_{\mathrm{ref}}$ be the reference occupied
orbitals and $T = C_t$ be the time-evolved occupied orbitals in a common basis with overlap matrix
$S = L L^\dagger$ ($R^\dagger S R = T^\dagger S T = I$). Forming the occupied overlap
$M = R^\dagger S T$ and projecting $T$ twice out of the reference space isolates the orthogonal
excited component directly:

$$
D_1 = T - R M,
\qquad
D = D_1 - R(R^\dagger S D_1),
\qquad
X = L^\dagger D = U\,\operatorname{diag}(\sin\theta_p)\,V^\dagger.
$$

Each DTO pair $p$ decomposes the rotated occupied state into a reference-space hole $h_p$ and a
strictly orthogonal excited electron $e_p$ with excitation weight $w_p = \sin^2\theta_p$:

$$
T V_p = \cos\theta_p\, h_p + \sin\theta_p\, e_p,
\qquad
N_{\mathrm{ex}}(t) = g \sum_{\mathbf{k}, p} a_{\mathbf{k}}\,\sin^2\theta_{\mathbf{k}p}(t),
$$

where $g$ is the spin factor ($2$ for spin-restricted orbitals, $1$ for one explicit spin channel)
and $\sum_{\mathbf{k}} a_{\mathbf{k}} = 1$.

**Numerical note:** When $\theta_p \lesssim 10^{-8}\text{ rad}$, computing $w_p = 1 - \sigma_p(M)^2$
loses significant digits in double precision. Taking the SVD of the orthogonal residual $X$ measures
$\sin\theta_p$ directly and avoids cancellation even for weak linear-response kicks.

---

## 2. Part A: Proton passing benzene in PySCF

### Step 1 — Run the trajectory and weak-kick precision check

Run the RT-PBE/6-31G* benzene example (~20 s):

```sh
OMP_NUM_THREADS=4 PYTHONPATH=. python examples/dto_benzene/run_pyscf_benzene_dto.py --output build/benzene
```

The script runs two weak in-plane optical kicks ($E_0 = 10^{-3}, 10^{-7}\text{ a.u.}$) and a
proton moving along $(2, 0, t - 4)\text{ bohr}$ at $v = 1\text{ a.u.}$ (crossing the ring plane at
frame 20, $t = 4.0\text{ a.u.}$). It writes `proton.npz`, `metrics.json`, and the leading hole and
electron `.cube` files (`hole.cube`, `electron.cube`) at the final step.

Compare `build/benzene/metrics.json` against `validation/dto-benzene.json` (overlap-formula
roundoff varies slightly with BLAS/LAPACK):

| Optical kick $E_0$ (a.u.) | Initial $N_{\mathrm{ex}}$ | Residual SVD rel. error | Overlap SVD ($1 - \cos^2\theta$) rel. error |
| --- | ---: | ---: | ---: |
| $10^{-3}$ | $2.689\times 10^{-5}$ | $2.13\times 10^{-15}$ | $5.57\times 10^{-10}$ |
| $10^{-7}$ | $2.689\times 10^{-13}$ | **$1.77\times 10^{-15}$** | **$1.44\times 10^{-1}$ (14.4%)** |

### Step 2 — Track excited populations and leading DTO modes

Re-analyze the initial ($t = 0$), ring-crossing ($t = 4.0\text{ a.u.}$), and exit
($t = 8.0\text{ a.u.}$) frames with continuous mode tracking:

```sh
exciview-dto run \
  --source build/benzene/proton.npz \
  --frames 0 20 40 \
  --track-modes \
  --output-prefix build/benzene/selected
```

ExciView writes `selected.json` and `selected.npz` (see the [DTO reference](../dto.md) for the
file format). Along the proton path, $N_{\mathrm{ex}}(t)$ rises through `0.98` at ring crossing to
**`1.68`** at $t = 8.0\text{ a.u.}$, with the first three DTO pairs carrying **86.5%** of the
total excitation (`0.87` $\pi$ and `0.81` $\sigma$ holes by reflection symmetry) and both exported
`.cube` densities integrating to unity.

<!-- EXCIVIEW_FIGURE:dto-benzene-population -->

Passing `--track-modes` matches pairs across frames by maximizing squared hole and electron
overlaps (degenerate pairs are defined only up to a subspace rotation).

### Step 3 — Inspect the PySCF hole and excited-electron orbitals

At $t = 8.0\text{ a.u.}$ ($z_{\mathrm{H}^+} = +4.0\text{ bohr}$), `hole.cube` and `electron.cube`
show the leading hole and excited-electron densities side by side:

<!-- EXCIVIEW_FIGURE:dto-benzene-orbitals -->

Here the proton is modeled as a bare point charge with no basis functions on $\mathrm{H}^+$ or in
the surrounding vacuum, so the excited electron polarizes toward the departing proton without
transferring onto it. Resolving charge transfer onto the moving ion requires a basis spanning the
full cell, as in the plane-wave QBACH run below.

---

## 3. Part B: Plane-wave charge transfer with QBACH (`exciview-dto import-qbach`)

For high-velocity ion stopping or extended periodic cells, plane-wave
[QBACH](https://github.com/chrsshpr/QBACH) writes DTO XML logs (`<nto_set>`) and orbital
**modulus** cubes $A(\mathbf{r}) = \sqrt{\Omega}\,\lvert\psi(\mathbf{r})\rvert$ (cell volume
$\Omega = N_{\mathrm{vox}}\Delta V$ in $\mathrm{bohr}^3$).

![QBACH modulus cube to unit-normalized density pipeline](../assets/dto-qbach-pipeline-light.svg)

### Step 1 — Import the log and convert modulus cubes

Place **only** the raw QBACH modulus `.cube` files in a clean folder (e.g., `cubes/`) and run:

```sh
exciview-dto import-qbach \
  --log stage2b.out \
  --cubes-dir cubes \
  --write-density-cubes \
  --output-prefix out/benzene_p
```

*(Pass `--spin-factor 1` for a single explicit spin channel.)* ExciView parses the XML log, writes
`out/benzene_p.json` and `out/benzene_p.npz`, and converts each modulus cube into a probability
density $\rho_{\mathrm{raw}}(\mathbf{r}) = A(\mathbf{r})^2/\Omega$ in $\mathrm{bohr}^{-3}$
(`out/benzene_p.<stem>.density.cube`), preserving QBACH's half-grid shift and cell origin.

> **Precision limit in QBACH logs:** QBACH prints $\cos^2\theta_p$ to 10 decimal places, so
> excitations below $w_p \lesssim 10^{-10}$ cannot be resolved from the text log alone
> (`import-qbach` warns when any $\cos^2\theta_p \ge 1 - 10^{-10}$).

### Step 2 — Renormalize hole cubes

Check `raw_squared_integral` in `out/benzene_p.json`. In QBACH, **electron** (`elec.*.cube`) and
**occupied DTO** (`nto.*.cube`) cubes integrate directly to `1.000000`, whereas **hole**
(`hole.*.cube`) cubes are written *before* dividing by $\cos\theta_p$ and therefore integrate to
**$\cos^2\theta_p$** (the printed occupancy $\lambda_p$):

| Snapshot | Iteration (`count`) | `elec` / `nto` integral | Raw `hole` integral | Printed $\lambda_0 = \cos^2\theta_0$ | Renormalized `hole` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0000100` | 100 | `1.000000` | `0.888841` | `0.888841` | `1.000000` |
| `0000400` | 400 | `1.000000` | `0.405581` | `0.405581` | `1.000000` |

Because QBACH cube filenames do not encode the orbital index or XML `<iteration count>` offset,
match each hole cube to its $\cos^2\theta_p$ entry in `out/benzene_p.json` and write a
unit-normalized cube to a new file:

```python
from exciview.io.qbach import qbach_amplitude_cube_to_density

# Exact renormalization using the matched cos^2(theta_0) from the log:
density, info = qbach_amplitude_cube_to_density(
    "cubes/hole.0000400.cube",
    "out/hole_400_renorm.cube",
    cos2_theta=0.405581,
)
# Or pass normalize=True instead of cos2_theta to divide by the measured integral.
print(info["raw_squared_integral"], "->", info["density_integral"])
```

### Step 3 — Visualize charge transfer onto the departing proton

At step 400 ($t = 20.0\text{ a.u.}$, $z_{\mathrm{H}^+} = +6.5\text{ bohr}$, $N_{\mathrm{ex}} = 1.87$),
plotting the renormalized hole (`out/hole_400_renorm.cube`) beside the excited electron
(`out/benzene_p.elec.0000400.density.cube`) reveals real-time electron capture:

<!-- EXCIVIEW_FIGURE:dto-qbach-orbitals -->

Because plane waves span the full simulation cell ($\Omega = 13{,}824\text{ bohr}^3$), the
leading hole remains on the benzene ring ($< 0.2\%$ within $3\text{ bohr}$ of $\mathrm{H}^+$),
while **41%** of the leading excited-electron DTO rides away bound to the departing proton.

---

## 4. Visualizing DTO densities in VESTA

All output density `.cube` files store **non-negative probability densities** in $\mathrm{bohr}^{-3}$.

1. **Open the hole density:** *File → Open* `hole.cube` (or `out/hole_400_renorm.cube`).
2. **Overlay the electron density with a separate color:** Go to *Edit → Edit Data → Phase*, click
   **Import...**, and load `electron.cube` (or `out/benzene_p.elec.0000400.density.cube`) as a
   second **Phase** (optionally hide duplicate atoms in *Objects → Phases*).
3. **Set isosurfaces:** In *Properties → Isosurfaces*, select each Phase in turn, enable
   **Positive** only ($\rho \ge 0$), and pick contrasting colors (e.g., teal for the hole,
   amber/rust for the excited electron). Start at **`0.005 bohr⁻³`** for compact molecular lobes
   (lower to `0.002 bohr⁻³` for plane-wave QBACH runs).
4. **Optional difference map ($\rho_e - \rho_h$):** Open `electron.cube`, use *Edit → Edit Data →
   Volumetric Data → Import...* on `hole.cube` with **Subtract from current data**, then enable
   **Positive and Negative** isosurfaces.

---

## 5. Common pitfalls

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Expected a QBACH orbital modulus` | `--cubes-dir` contains a converted `*.density.cube` | Keep raw QBACH modulus cubes separate from `--output-prefix`. |
| `Expected integer scalar schema_version=1` | Missing or invalid `schema_version` in a custom NPZ | Pass `schema_version=1` as a scalar integer in `np.savez(...)`. |
| `Reference and trajectory dimensions disagree.` / `Invalid times shape.` | Missing $\mathbf{k}$-point axis in a 3D molecular `C_t` array | Keep shape `(F, 1, B, N)` for multi-frame molecular `C_t`. |
| Open-shell $N_{\mathrm{ex}}$ is doubled | Default `spin_factor=2` assumes spin-restricted orbitals | Set `spin_factor=1` (or `--spin-factor 1`), analyze $\alpha$ and $\beta$ separately, and sum. |
| Git repo bloated by `.cube` files | Volumetric grids are tens of MB each | Write cubes to `/tmp` or a gitignored `build/` folder. |

---

**See also:** [DTO specification](../dto.md) · [CLI reference](../cli-reference.md#8-exciview-dto) · [Data contract](../data-contract.md) · [Average Density tutorial](average-density.md)
