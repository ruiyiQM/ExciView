# Dynamical transition orbitals (DTOs)

A DTO pair compares an occupied subspace at time $t$ with the initial occupied subspace. It answers which occupied combinations lost population and where that population went. A time series of occupied *ket coefficients* in a common basis suffices. [Linear-response NTOs](nto.md) instead require the transition matrix of a selected excited state.

The physical construction follows Ruiyi Zhou and Yosuke Kanai, *Dynamical transition orbitals: A particle–hole description in real-time TDDFT dynamics*, *J. Chem. Phys.* **154**, 054107 (2021), [DOI 10.1063/5.0035435](https://doi.org/10.1063/5.0035435).

## Principal angles at one k-point

Write $R=C_{\rm ref}$, $T=C_t$ and $M=R^\dagger S T$. Both occupied blocks must be orthonormal in the same positive-definite metric $S$. In `residual_exact` mode a second projection removes roundoff left in the reference space.

$$D_1=T-RM,\quad D=D_1-R(R^\dagger S D_1),\quad
G=D^\dagger S D,\quad GV=V\,{\rm diag}(w_p).$$

Here $w_p=\sin^2\theta_p$. In exact arithmetic $G=I-M^\dagger M$. Forming that difference loses small excitations. ExciView diagonalizes the Hermitian residual Gram matrix and rejects negative eigenvalues beyond roundoff. For mixed scales near a numerical null space it factors the residual directly by SVD (using $L^\dagger D$ for $S=LL^\dagger$). This resolves the same eigenproblem without squaring the condition number.

With $B=MV$, $c_p=\lVert B_p\rVert_2$, the rotated state $T V_p$ decomposes into $c_p h_p+\sqrt{w_p}\,e_p$, with $h_p=R B_p/c_p$ and $e_p=D V_p/\sqrt{w_p}$. The hole overlap with the rotated state is real and nonnegative. For complete promotion the left null space of $M$ supplies orthonormal holes. Near complete promotion the SVD of $M$ can resolve ambiguous large-weight directions while the residual still gives their weights. Below or at the sine threshold electron columns are zero and `active_mask` is false. These weights still contribute to totals.

`overlap_only` takes only $M$ and uses $1-\sigma_p(M)^2$. Expect loss of relative precision around angles of $10^{-8}$ radians in double precision. It cannot recover coefficients or track pairs. The residual method resolves even $10^{-14}$ radians in a two-level test when the input retains that component. Input precision and basis conditioning still matter.

## Input NPZ v1

Use finite numeric arrays without pickle. Supply scalar integer `schema_version=1`. Let $F,K,B,N$ denote frames, k-points, basis functions and occupied orbitals. Choose exactly one of the two input forms.

| Key | Shape | Meaning |
| --- | --- | --- |
| `C_ref` | `(K,B,N)` | Fixed reference, also `(B,N)` at one k |
| `C_t` | `(F,K,B,N)` | Time-dependent occupied orbitals |
| `S` | `(B,B)` or `(K,B,B)` | Optional Hermitian positive-definite metric, identity by default |
| `M` | `(F,K,N,N)` | Alternative to all three orbital keys, reference bras by TD kets |
| `times` | `(F,)` | Optional times in atomic units |
| `kpoints` | `(K,3)` | Optional fractional reciprocal coordinates in producer order |
| `k_weights` | `(K,)` | Optional nonnegative quadrature, normalized to unit sum, uniform by default |
| `spin_factor` | scalar | 2 for restricted orbitals (default), 1 for one explicit spin channel |

For `C_t` and `M` omit the first axis for one frame, or the first two for one frame at one k. A three-dimensional array always has a k axis. Preserve the singleton k axis for molecular trajectories. Analyze each explicit spin separately and sum the resulting electron counts. Fractional occupations and changing basis sets are outside this contract.

For normalized k weights $a_k$, the excited-electron count is $g\sum_{kp}a_k w_{kp}$ with spin factor $g$. Participation is $(\sum x)^2/\sum x^2$, or zero for zero total. Per-k quantities use $x_p=w_{kp}$ and omit quadrature. Frame participation uses $x_{kp}=a_k w_{kp}$.

```python
import numpy as np
from exciview.analysis.dto import analyze

angles = np.array([0., 1e-8, .1])
ref = np.eye(2, 1)
td = np.stack([np.cos(angles), np.sin(angles)], axis=1)[:, None, :, None]
np.savez("kick.npz", schema_version=1, C_ref=ref, C_t=td, times=[0., .1, .2])
print(analyze(ref, td)["excited_electrons"])
```

## Commands and output

```sh
exciview-dto run --source kick.npz --output-prefix out/kick --frames 0 1 2 --track-modes
exciview-dto import-qbach --log qbach.out --cubes-dir amplitudes --write-density-cubes --output-prefix out/qbach
```

`run` selects increasing zero-based frames (default all). `--ortho-tol` defaults to `1e-10` for absolute matrix-entry errors. `--sin-tol` and `--cos-tol` default to `1e-12`. Descending excitation weight is the default. `--track-modes` maximizes the sum of squared metric overlaps of holes and electrons by one-to-one assignment between consecutive selected frames at each k. It permutes pairs without imposing a phase convention across frames. Only the joint subspace is invariant at degeneracy.

Both commands use ExciView's hash-linked JSON and NPZ transaction. Use `--force` to replace regular outputs. The JSON records `precision_mode`, input hashes, spin, normalized k weights, frame indices, supplied times and coordinates, per-frame and per-k counts and participation. Orbital mode reports `max_he_overlap`, `max_ref_ortho_err` and `max_td_ortho_err` per frame and k. NPZ includes these numerical results, `weights`, `sin_theta`, `cos_theta`, `theta` in radians with shape `(F,K,N)`, and SHA-256 bytes in JSON `source_order`. Orbital runs also store `hole`, `electron`, `rotated_td` with shape `(F,K,B,N)`. Missing time and k labels stay absent.

## Read-only QBACH import

The adapter follows [EhrenSampleStepper.cc](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/EhrenSampleStepper.cc) and [TDNaturalOrbital.cc](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/TDNaturalOrbital.cc). Each `nto_set` becomes one frame in stdout order for the producer's single spin/k block. Set `--spin-factor 1` for an explicit spin. `qbach_cos2` preserves printed occupancies as `cos2_theta` and computes `weights = clip(1 - cos2_theta, 0, 1)`. Ten fixed decimals can erase weak excitations. The importer warns at or above $1-10^{-10}$.

JSON `frames` retains iteration labels when present, `sorted_hole` populations and projection indices and rows. QBACH can open `electron_projection` and close `elec_projection`. Tabular headers omit the final quote, angle bracket and closing tag. The parser checks row widths, occupied row counts and consistency of virtual row counts across frames. It requires a following record for open tables. A single electron table gives no independent virtual count, so a missing row before a valid following record can be undetectable.

Use a directory containing **only QBACH DTO modulus cubes**. The electron, hole and rotated-orbital writers store $|\psi|$. `--write-density-cubes` squares each field without normalization and labels the converted output `density`, retaining `modulus` on the source. The producer already shifts indices by half the grid size and sets the origin to $-(a_0+a_1+a_2)/2$. Conversion preserves that grid and uses Bohr voxel volumes. Filename bases are user-defined and the MD counter can differ from the iteration label. No orbital or frame association is inferred.

The raw hole carries a cosine factor. Its squared integral is expected to equal $\cos^2\theta$ for a properly scaled grid. Check `raw_squared_integral` before assuming the producer's FFT scale. For a known hole pass `cos2_theta=...` to `exciview.io.qbach.qbach_amplitude_cube_to_density(path, output, cos2_theta=0.75)`. Alternatively `normalize=True` divides by the measured nonzero integral. The helper returns a density array and metadata. Phases cannot be reconstructed.

## Benzene verification

Follow the [PySCF example](../examples/dto_benzene/README.md) to generate two weak optical kicks, a moving bare-proton trajectory, input and output archives and final hole/electron density cubes. The [local validation record](../validation/dto-benzene.json) gives numerical checks for this short fixed-basis calculation. Plane-wave continuum stopping remains deferred.
