# Tutorial: Real-Time Dynamical Transition Orbitals (DTOs)

Dynamical transition orbitals (DTOs) turn a real-time TDDFT trajectory of occupied Kohn–Sham
orbitals into an interpretable **particle–hole picture** at every time step—showing which
occupied combinations lost population, where that population went, and how many electrons were
excited, without assuming linear response.

In this tutorial you will:

1. Understand why ExciView computes DTOs from the **orthogonal residual** rather than the
   occupied overlap matrix $I - M^\dagger M$.
2. Run a local **PySCF benzene** calculation covering weak optical kicks ($E_0 = 10^{-3}$ and
   $10^{-7}\text{ a.u.}$) and a moving bare proton, then analyze trajectories with `exciview-dto run`.
3. Import a real **plane-wave QBACH** benzene-plus-proton simulation with `exciview-dto import-qbach`,
   applying the $1/\Omega$ volume normalization and $\cos^2\theta_0$ hole renormalization.
4. Visualize the resulting hole and electron `.cube` densities in **VESTA**.

Method reference: R. Zhou and Y. Kanai, *Dynamical transition orbitals: A particle–hole
description in real-time TDDFT dynamics*, *J. Chem. Phys.* **154**, 054107 (2021),
[DOI 10.1063/5.0035435](https://doi.org/10.1063/5.0035435).

---

## Prerequisites

Install ExciView from the repository root:

```sh
python -m pip install .
```

The NumPy-only core already includes the complete `exciview-dto` CLI and QBACH importer.
Running the optional benzene trajectory generator in Section 2 also requires `pyscf` and `scipy`
in your Python environment.

---

## 1. Principal angles and why residual SVD matters

At time $t$ and a single $\mathbf{k}$-point, let $R = C_{\mathrm{ref}}$ be the reference
occupied orbitals and $T = C_t$ be the time-evolved occupied orbitals in a common basis with
metric $S = L L^\dagger$ ($R^\dagger S R = T^\dagger S T = I$). Forming the occupied overlap
$M = R^\dagger S T$ and projecting $T$ out of the reference subspace gives the orthogonal
residual:

$$
D_1 = T - R M,
\qquad
D = D_1 - R(R^\dagger S D_1),
\qquad
X = L^\dagger D = U\,\operatorname{diag}(\sin\theta_p)\,V^\dagger.
$$

Each DTO pair $p$ rotates the occupied state into a hole $h_p$ inside the reference space and an
excited electron $e_p$ strictly orthogonal to it:

$$
T V_p = \cos\theta_p\, h_p + \sin\theta_p\, e_p,
\qquad
w_p = \sin^2\theta_p,
\qquad
N_{\mathrm{ex}}(t) = g \sum_{\mathbf{k}, p} a_{\mathbf{k}}\, w_{\mathbf{k}p}(t),
$$

where $g$ is the spin factor ($2$ for spin-restricted orbitals, $1$ for one explicit spin
channel) and $a_{\mathbf{k}}$ are normalized $\mathbf{k}$-point weights ($\sum_{\mathbf{k}} a_{\mathbf{k}} = 1$).

**Why avoid $1 - \sigma_p(M)^2$?** In exact arithmetic, $D^\dagger S D = I - M^\dagger M$. In
double precision, however, forming $1 - \sigma_p(M)^2$ suffers catastrophic cancellation whenever
the excitation angle $\theta_p$ drops below $\sim 10^{-8}\text{ rad}$ (since $\cos\theta_p \approx 1 - \theta_p^2/2$
hits machine epsilon). Taking the thin SVD of the re-orthogonalized residual $X$ (`residual_exact`
mode) avoids squaring the condition number and resolves weak excitations down to $\sim 10^{-14}\text{ rad}$.

---

## 2. Part A: Real-time benzene in PySCF (optical kicks and moving proton)

### Step 1 — Run the benzene reference script

From the repository root, run the bundled RT-PBE/6-31G* benzene example into a fresh output
directory:

```sh
OMP_NUM_THREADS=4 PYTHONPATH=. python examples/dto_benzene/run_pyscf_benzene_dto.py --output build/benzene
```

This ~20-second script runs a planar benzene ground state ($r_{\mathrm{CC}} = 1.397\text{ Å}$,
$r_{\mathrm{CH}} = 1.084\text{ Å}$, $E_{\mathrm{gs}} = -231.9990\text{ Ha}$) and generates three short
real-time trajectories in the orthonormal ground-state MO basis:

1. **Two weak in-plane optical kicks** $\exp(-i E_0 x)$ at $E_0 = 10^{-3}$ and
   $10^{-7}\text{ a.u.}$ (4 steps of $0.1\text{ a.u.}$).
2. **A bare proton passing near the ring** along $(2, 0, t - 4)\text{ bohr}$ at velocity
   $1\text{ a.u.}$ (40 steps of $0.2\text{ a.u.}$, crossing the molecular plane at frame 20,
   $t = 4.0\text{ a.u.}$).

The script saves `build/benzene/proton.npz` (an ExciView `schema_version=1` DTO archive),
`dto.json`/`dto.npz` (from running `exciview-dto run` internally on all frames), `metrics.json`,
and the final leading pair densities `hole.cube` and `electron.cube`.

### Step 2 — Inspect the precision gain on weak kicks

Open `build/benzene/metrics.json` (or compare against `validation/dto-benzene.json`). Even at
$E_0 = 10^{-7}\text{ a.u.}$, where only $2.69\times 10^{-13}$ electrons are excited, the residual
SVD matches the exact occupied-to-virtual singular values to machine precision while overlap
subtraction breaks down. The table shows the reference run in `validation/dto-benzene.json`.
Roundoff errors, especially for `overlap_only`, vary across runs and numerical libraries.

| Optical kick $E_0$ (a.u.) | Initial $N_{\mathrm{ex}}$ | `residual_exact` rel. error | `overlap_only` rel. error |
| --- | ---: | ---: | ---: |
| $10^{-3}$ | $2.689\times 10^{-5}$ | $2.13\times 10^{-15}$ | $5.57\times 10^{-10}$ |
| $10^{-7}$ | $2.689\times 10^{-13}$ | **$1.77\times 10^{-15}$** | **$1.44\times 10^{-1}$ (14.4%)** |

### Step 3 — Re-analyze selected frames with `exciview-dto run`

Use the CLI directly on `proton.npz` to inspect the initial ($t = 0$), ring-crossing
($t = 4.0\text{ a.u.}$), and final ($t = 8.0\text{ a.u.}$) frames with continuous mode tracking:

```sh
exciview-dto run \
  --source build/benzene/proton.npz \
  --frames 0 20 40 \
  --track-modes \
  --output-prefix build/benzene/selected
```

ExciView writes a hash-linked bundle:

- `build/benzene/selected.json` — metadata (`precision_mode: "residual_exact"`), frame times,
  `excited_electrons`, `participation_ratio` / `participation_ratio_per_k`, and orthogonality
  checks (`max_he_overlap`, `max_ref_ortho_err`, `max_td_ortho_err`, at most a few times $10^{-14}$).
- `build/benzene/selected.npz` — `weights`, `sin_theta`, `cos_theta`, `theta` (radians),
  `active_mask`, and orbital coefficients `hole`, `electron`, `rotated_td` with shape `(F, K, B, N)`.

Along the proton trajectory, $N_{\mathrm{ex}}(t)$ rises smoothly from `0.000` (frame 0) through
`0.980` at ring-plane crossing (frame 20) to **`1.6836`** at frame 40, where reflection symmetry
partitions the hole into **`0.871`** $\pi$ electrons and **`0.813`** $\sigma$ electrons. Both
exported density cubes integrate to unity (`0.99998` for `hole.cube` and `0.99995` for
`electron.cube`).

> **How `--track-modes` works:** By default, pairs are sorted in descending weight order within
> each frame. Passing `--track-modes` permutes pairs between consecutive selected frames to
> maximize the sum of squared hole and electron metric overlaps, without imposing an arbitrary
> global phase convention. At exact degeneracies, only the joint subspace is invariant.

---

## 3. Part B: Importing plane-wave QBACH dynamics (`exciview-dto import-qbach`)

For high-velocity ion stopping or extended periodic systems, plane-wave RT-TDDFT codes such as
[QBACH](https://github.com/chrsshpr/QBACH) compute DTOs directly during propagation and write:

- an XML stdout log containing `<nto_set>`, `<sorted_hole>`, `<hole_projection>`, and
  `<elec_projection>` blocks at each step;
- optional volumetric modulus cubes (`hole.*.cube`, `elec.*.cube`, `nto.*.cube`).

### Step 1 — Import the log and convert modulus cubes to densities

Place **only** the raw QBACH DTO modulus `.cube` files in a clean directory (e.g., `cubes/`) and
run:

```sh
exciview-dto import-qbach \
  --log stage2b.out \
  --cubes-dir cubes \
  --write-density-cubes \
  --output-prefix out/benzene_p
```

*(Pass `--spin-factor 1` if the QBACH run tracks a single explicit spin channel instead of
spin-restricted doubly occupied orbitals.)*

ExciView validates every XML block and writes:

- `out/benzene_p.json` — metadata (`precision_mode: "qbach_cos2"`), `excited_electrons`,
  `participation_ratio`, `participation_ratio_per_k`, `frames` (retaining iteration labels,
  `sorted_hole`, and per-frame `hole_projection`/`elec_projection` tables), and `cubes` metadata;
- `out/benzene_p.npz` — 3D arrays with shape `(F, K, N)` (`cos2_theta`,
  `weights = clip(1 - cos2_theta, 0, 1)`, `sin_theta`, `cos_theta`, `theta`), plus
  `excited_electrons`, `participation_ratio`, `participation_ratio_per_k`, and `source_sha256`;
- one density cube per input modulus cube, named `out/benzene_p.<stem>.density.cube`.

> **Ten-decimal log floor:** QBACH prints `cos2_theta` to 10 decimal places, so weak excitations
> with $w_p \lesssim 10^{-10}$ cannot be resolved from stdout alone; `import-qbach` emits a
> warning whenever any $\cos^2\theta \ge 1 - 10^{-10}$.

### Step 2 — Understanding $1/\Omega$ and $\cos^2\theta$ normalization (real benzene benchmark)

In QBACH (`TDNaturalOrbital.cc` and `SlaterDet.cc`), volumetric DTO cubes store the unnormalized
inverse-FFT **modulus** $A(\mathbf{r}) = \sqrt{\Omega}\,|\psi(\mathbf{r})|$, where
$\Omega = N_{\mathrm{vox}} \Delta V$ is the simulation cell volume in $\mathrm{bohr}^3$.
Passing `--write-density-cubes` computes

$$
\rho_{\mathrm{raw}}(\mathbf{r}) = \frac{A(\mathbf{r})^2}{\Omega} \quad (\text{in }\mathrm{bohr}^{-3}),
$$

preserving QBACH's half-grid shift and cell origin $-(a_0 + a_1 + a_2)/2$.

Crucially, check the `raw_squared_integral` recorded for each cube in `out/benzene_p.json`:

- **Electron (`elec.*.cube`) and rotated NTO (`nto.*.cube`) cubes** are normalized in QBACH, so
  $\rho_{\mathrm{raw}}$ integrates directly to **`1.000000`**.
- **Hole (`hole.*.cube`) cubes** are written *before* dividing by $\cos\theta_p$, so
  $\rho_{\mathrm{raw}}$ integrates to **$\cos^2\theta_p$** (the printed `<nto_set>` occupancy
  $\lambda_p$), not 1!

On a real plane-wave QBACH benzene-plus-proton run ($\Omega = 13{,}823.96\text{ bohr}^3$, 400
steps, $t = 0.05 \to 20.0\text{ a.u.}$, $N_{\mathrm{ex}}$ rising smoothly from `0.000025` through
`1.4166` at ring crossing to `1.8706` with $\mathrm{PR} = 2.30$), `import-qbach` reproduces every
electron/NTO integral to `1.000000` and matches all four hole integrals to the printed leading
occupancy $\lambda_0$ to six decimal places:

| Cube snapshot | Iteration (`count`) | `elec` / `nto` integral | Raw `hole` integral ($\sum A^2\Delta V/\Omega$) | Printed $\lambda_0 = \cos^2\theta_0$ | Renormalized `hole` integral |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0000100` | 100 | `1.000000` | `0.888841` | `0.888841` | `1.000000` |
| `0000200` | 200 | `1.000000` | `0.536812` | `0.536812` | `1.000000` |
| `0000300` | 300 | `1.000000` | `0.424021` | `0.424021` | `1.000000` |
| `0000400` | 400 | `1.000000` | `0.405581` | `0.405581` | `1.000000` |

### Step 3 — Renormalizing a QBACH hole cube to unit density

Because QBACH cube filenames are user-chosen and the MD step counter can differ from the XML
`<iteration count="...">` label (`count = cube_label - mditer0 + 1`), `import-qbach` deliberately
does not guess which cube belongs to which orbital. Once you identify a hole cube and its
corresponding $\cos^2\theta_p$ from `out/benzene_p.json`, write a unit-normalized hole density
cube in Python:

```python
from exciview.io.qbach import qbach_amplitude_cube_to_density

# Exact renormalization using the matched cos^2(theta_0) from the log:
density, info = qbach_amplitude_cube_to_density(
    "cubes/hole.0000400.cube",
    "out/hole_400_renorm.cube",
    cos2_theta=0.405581,
)

# Or divide directly by the measured nonzero integral:
density, info = qbach_amplitude_cube_to_density(
    "cubes/hole.0000400.cube",
    "out/hole_400_unit.cube",
    normalize=True,
)
print(info["raw_squared_integral"], "->", info["density_integral"])
```

Both outputs are written in **bohr⁻³** (using exclusive file creation, so choose a fresh output
path): `normalize=True` yields `density_integral == 1.0`, while supplying the 6-decimal log
`cos2_theta` yields `density_integral ≈ 1.0` within log precision.

---

## 4. Visualizing DTO densities in VESTA

All density `.cube` files from both the PySCF example (`hole.cube`, `electron.cube`) and QBACH
conversion (`*.density.cube`, `hole_400_renorm.cube`) store **nonnegative probability densities**
in $\mathrm{bohr}^{-3}$.

1. **Open the hole density:** *File → Open* and select `hole.cube` (or `hole_400_renorm.cube`).
2. **Overlay the electron density with an independent color in the same window (recommended):**
   - Go to *Edit → Edit Data → Phase*, click **Import...**, and select `electron.cube` (or
     `benzene_p.elec.0000400.density.cube`) as a second **Phase** (optionally hide duplicate atoms
     in Phase 2 under *Objects → Phases*).
   - Open *Properties → Isosurfaces*, select each Phase in turn, choose **Positive** only (since
     $\rho \ge 0$), and assign contrasting colors (e.g., deep blue/teal for the hole and warm
     amber/orange for the excited electron).
   - *(Alternatively, open the hole and electron cubes in two side-by-side VESTA windows.)*
3. **Optional single-panel difference density ($\rho_e - \rho_h$):**
   - Open `electron.cube` first, then go to *Edit → Edit Data → Volumetric Data*, click
     **Import...**, select `hole.cube`, and choose **Subtract from current data** (this computes
     $\rho_e - \rho_h$, so positive lobes = electron and negative lobes = hole).
   - In *Properties → Isosurfaces*, select **Positive and Negative** so both signs are displayed.
4. **Recommended starting isovalues:** Start around **`0.002`–`0.01` bohr⁻³** (for compact benzene
   $\pi/\sigma$ orbitals, `0.005 bohr⁻³` cleanly separates lobes; lower to `0.001 bohr⁻³` for
   diffuse continuum electron tails in QBACH).
5. **Check geometry and cell box:** For periodic QBACH cells, toggle *Properties → General → Show
   unit cell* off when focusing on the isolated molecule at the cell center.

---

## 5. Common pitfalls

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Expected a QBACH orbital modulus` | `--cubes-dir` contains a previously converted `*.density.cube` file | Keep raw QBACH modulus cubes in a dedicated directory separate from `--output-prefix`. |
| `Expected integer scalar schema_version=1` | Custom NPZ missing `schema_version` or storing a non-integer/array | Pass `schema_version=1` as a scalar integer in `np.savez(...)`. |
| `Reference and trajectory dimensions disagree.` / `Invalid times shape.` | Dropped the singleton $k$-point axis in a 3D molecular `C_t` (parsed as 1 frame, $F$ k-points; `--frames` also fails on `>= 1`) | Always keep shape `(F, 1, B, N)` for multi-frame molecular `C_t` (a 3D array is interpreted as `(K, B, N)` for one frame). |
| Open-shell excited count is doubled | Default `spin_factor=2` assumes spin-restricted orbitals | Store `spin_factor=1` in the NPZ (or pass `--spin-factor 1` to `import-qbach`), analyze $\alpha$ and $\beta$ separately, and sum $N_{\mathrm{ex}}$. |
| Repository bloated by `.cube` files | Volumetric grids can be tens of MB each | Write outputs to `/tmp` or a gitignored `build/` directory; commit only compact `.json` manifests or scripts. |

---

**See also:** [DTO technical specification](../dto.md) · [CLI reference](../cli-reference.md#8-exciview-dto) · [Average Density tutorial](average-density.md)
