# Dynamical transition orbitals (DTOs)

A DTO pair compares an occupied subspace at time $t$ with the initial occupied subspace. It answers which occupied combinations lost population and where that population went. A time series of occupied *ket coefficients* in a common basis suffices. [Linear-response NTOs](nto.md) instead require the transition matrix of a selected excited state.

The physical construction follows Ruiyi Zhou and Yosuke Kanai, *Dynamical transition orbitals: A particle–hole description in real-time TDDFT dynamics*, *J. Chem. Phys.* **154**, 054107 (2021), [DOI 10.1063/5.0035435](https://doi.org/10.1063/5.0035435).

## Principal angles at one k-point

Write $R=C_{\rm ref}$, $T=C_t$ and $M=R^\dagger S T$. Both occupied blocks must be orthonormal in the same positive-definite metric $S$. In `residual_exact` mode a second projection removes roundoff left in the reference space.

$$D_1=T-RM,\quad D=D_1-R(R^\dagger S D_1),\quad
X=L^\dagger D=U\,{\rm diag}(\sin\theta_p)\,V^\dagger,\qquad S=LL^\dagger.$$

The thin SVD of $X$ gives $w_p=\sin^2\theta_p$. For an orthonormal basis $X=D$. Although $D^\dagger S D=I-M^\dagger M$ in exact arithmetic, forming the Gram matrix squares the condition number and subtracting from the identity loses weak excitations.

With $B=MV$ and $c_p=\lVert B_p\rVert_2$, the rotated state satisfies $T V_p=c_p h_p+\sin\theta_p\,e_p$. The hole $h_p=R B_p/c_p$ has real nonnegative overlap with the rotated state. For nearly complete promotions the code identifies a cluster of weights near unity and extends it across small gaps. An SVD of the projected occupied overlaps rotates only that cluster, keeping the holes and rotated states aligned. At zero cosine the remaining orthogonal complement supplies the missing holes.

Active electrons are obtained from $L^\dagger e_p=U_p$, avoiding division by tiny sines. Only the rotated cluster needs its residual columns recomputed. Two projections against the reference and metric orthonormalization remove numerical leakage. At or below the sine threshold electron columns are zero and `active_mask` is false. Their weights still contribute to totals.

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

Both commands use ExciView's hash-linked JSON and NPZ transaction. Use `--force` to replace regular outputs. The JSON records `precision_mode`, input hashes, spin, normalized k weights, frame indices, supplied times and coordinates, per-frame and per-k counts and participation. Orbital mode reports `max_he_overlap`, `max_ref_ortho_err` and `max_td_ortho_err` per frame and k. NPZ includes these numerical results, `weights`, `sin_theta`, `cos_theta`, `theta` in radians with shape `(F,K,N)`, and SHA-256 bytes in JSON `source_order`. `run` includes the boolean `active_mask` and `import-qbach` includes the printed `cos2_theta`, both with shape `(F,K,N)`. Orbital runs also store `hole`, `electron`, `rotated_td` with shape `(F,K,B,N)`. Missing time and k labels stay absent.

## Read-only QBACH import

The adapter follows [EhrenSampleStepper.cc](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/EhrenSampleStepper.cc) and [TDNaturalOrbital.cc](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/TDNaturalOrbital.cc). Each `nto_set` becomes one frame in stdout order for the producer's single spin/k block. Set `--spin-factor 1` for an explicit spin. `qbach_cos2` preserves printed occupancies as `cos2_theta` and computes `weights = clip(1 - cos2_theta, 0, 1)`. Ten fixed decimals can erase weak excitations. The importer warns at or above $1-10^{-10}$.

JSON `frames` retains iteration labels when present, `sorted_hole` populations and projection indices and rows. QBACH can open `electron_projection` and close `elec_projection`. Tabular headers omit the final quote, angle bracket and closing tag. The parser checks row widths, occupied row counts and consistency of virtual row counts across frames. It requires a following record for open tables. A single electron table gives no independent virtual count, so a missing row before a valid following record can be undetectable.

Use a directory containing **only QBACH DTO modulus cubes**. The electron, hole and rotated-orbital writers in [TDNaturalOrbital.cc, lines 153–184](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/TDNaturalOrbital.cc#L153-L184) store the unnormalized inverse FFT modulus $A(\mathbf r)=\sqrt{\Omega}\,|\psi(\mathbf r)|$. For $N$ voxels of volume $\Delta V$, the cell volume is $\Omega=N\Delta V$ in bohr³. Following [SlaterDet.cc, line 849](https://github.com/chrsshpr/QBACH/blob/6e64062d5128a9891b6fb93a66c9f1a6c09b8b15/src/qball/SlaterDet.cc#L849), `--write-density-cubes` writes $A^2/\Omega$ in bohr⁻³. Metadata records `cell_volume_bohr3`, source `modulus` and output `density`. The grid already has a half-grid index shift and origin $-(a_0+a_1+a_2)/2$. Conversion preserves both. Filename bases are user-defined and the MD counter can differ from the iteration label. No orbital or frame association is inferred.

Before optional renormalization, `raw_squared_integral` is $\sum A^2\Delta V/\Omega=\operatorname{mean}(A^2)$. Expect unity for a normalized electron or rotated orbital, and $\cos^2\theta$ for the unnormalized hole. For a known hole use `exciview.io.qbach.qbach_amplitude_cube_to_density(path, output, cos2_theta=0.75)` with its actual squared cosine. Alternatively `normalize=True` divides by the measured nonzero integral. The helper returns a density array and metadata. Phases cannot be reconstructed.

## Benzene verification

Follow the [PySCF example](../examples/dto_benzene/README.md) to generate two weak optical kicks, a moving bare-proton trajectory, input and output archives and final hole/electron density cubes. The [local validation record](../validation/dto-benzene.json) gives numerical checks for this short fixed-basis calculation. The [DTO tutorial](tutorials/dto.md) covers QBACH benzene-plus-proton log and cube import, including 1/Ω and cos²θ normalization verified against plane-wave runs.
