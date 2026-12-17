"""Dynamical transition orbitals for fixed occupied subspaces."""

import numpy as np


def _numeric(value, name, real=False):
    a = np.asarray(value)
    if not a.size or a.dtype.kind not in ("iuf" if real else "iufc") or not np.isfinite(a).all():
        raise ValueError(f"Expected finite numeric {name}.")
    return a.astype(complex if np.iscomplexobj(a) else float, copy=False)


def _trajectory(value):
    a = _numeric(value, "trajectory")
    if a.ndim not in (2, 3, 4):
        raise ValueError("Expected (frames,k,basis,occupied) with optional leading axes.")
    return a.reshape((1,) * (4 - a.ndim) + a.shape)


def _max(a):
    return np.max(np.abs(a))


def _match(score):
    """Maximum weight square assignment by shortest augmenting paths."""
    n = len(score)
    u, v = np.zeros((2, n + 1))
    row, parent = np.zeros((2, n + 1), dtype=int)
    for i in range(1, n + 1):
        row[0] = i
        j = 0
        used = np.zeros(n + 1, bool)
        cost = np.full(n + 1, np.inf)
        while row[j]:
            used[j] = True
            free = np.flatnonzero(~used)
            reduced = -score[row[j] - 1, free - 1] - u[row[j]] - v[free]
            better = reduced < cost[free]
            cost[free[better]] = reduced[better]
            parent[free[better]] = j
            next_j = free[cost[free].argmin()]
            step = cost[next_j]
            u[row[used]] += step
            v[used] -= step
            cost[free] -= step
            j = next_j
        while j:
            row[j] = row[parent[j]]
            j = parent[j]
    return np.argsort(row[1:])


def _residual_modes(delta, apply, chol):
    gram = delta.conj().T @ apply(delta)
    w, v = np.linalg.eigh((gram + gram.conj().T) / 2)
    noise = 32 * len(w) * np.finfo(float).eps * w[-1]
    if w[0] < -noise:
        raise ValueError("Indefinite residual Gram matrix.")
    # Resolve mixed-scale null spaces without amplifying Gram roundoff
    # into spurious active electrons. This factors the same Gram matrix.
    if w[-1] > 0 and w[0] <= np.sqrt(np.finfo(float).eps) * w[-1]:
        x = delta if chol is None else chol.conj().T @ delta
        _, sine, vh = np.linalg.svd(x, full_matrices=False)
        return sine**2, vh.conj().T
    return np.maximum(w[::-1], 0), v[:, ::-1]


def _pair(ref, td, apply, chol, tol, sin_tol, cos_tol):
    identity = np.eye(td.shape[1])
    ref_err = _max(ref.conj().T @ apply(ref) - identity)
    td_err = _max(td.conj().T @ apply(td) - identity)
    if not (ref_err <= tol and td_err <= tol):
        raise ValueError("Occupied orbitals are not S-orthonormal.")
    m = ref.conj().T @ apply(td)
    delta = td - ref @ m
    delta -= ref @ (ref.conj().T @ apply(delta))
    w, v = _residual_modes(delta, apply, chol)
    if not w[0] <= 1 + tol:
        raise ValueError("Excitation weight exceeds one.")
    w = np.minimum(w, 1)
    b = m @ v
    cosine = np.linalg.norm(b, axis=0)
    regular = cosine > cos_tol
    b[:, regular] /= cosine[regular]
    if not regular.all():
        # Left null space, including the case of a wholly promoted determinant.
        b[:, ~regular] = np.linalg.svd(m)[0][:, regular.sum() :]
    if _max(b.conj().T @ b - identity) > tol:
        # Gram eigenvectors can mix near-complete promotions. Resolve these
        # using M's right singular vectors, still measuring sine by residual.
        # Restrict the repair to large excitations to preserve weak modes.
        strong = w > 0.5
        if not strong.any():
            raise ValueError("Inconsistent occupied subspaces.")
        u, singular, vh = np.linalg.svd(m)
        count = strong.sum()
        b[:, strong] = u[:, ::-1][:, :count]
        cosine[strong] = singular[::-1][:count]
        v[:, strong] = vh.conj().T[:, ::-1][:, :count]
        d = delta @ v[:, strong]
        w[strong] = np.minimum(np.sum(d.conj() * apply(d), axis=0).real, 1)
        if _max(b.conj().T @ b - identity) > tol:
            raise ValueError("Unable to resolve orthonormal holes.")
    hole = ref @ b
    sine = np.sqrt(w)
    active = sine > sin_tol
    electron = np.zeros_like(delta)
    electron[:, active] = (delta @ v[:, active]) / sine[active]
    return dict(
        weights=w,
        cos_theta=cosine,
        hole=hole,
        electron=electron,
        rotated_td=td @ v,
        max_ref_ortho_err=ref_err,
        max_td_ortho_err=td_err,
        max_he_overlap=_max(hole.conj().T @ apply(electron)),
    )


def _overlap(m, tol):
    cosine = np.linalg.svd(m, compute_uv=False)[::-1]
    if cosine[-1] > 1 + tol:
        raise ValueError("Occupied overlap is not a contraction.")
    cosine = np.minimum(cosine, 1)
    return dict(weights=1 - cosine**2, cos_theta=cosine)


def _participation(w, axis):
    total = w.sum(axis=axis)
    denom = (w**2).sum(axis=axis)
    return np.divide(total**2, denom, out=np.zeros_like(total), where=denom > 0)


def metrics(weights, spin_factor=2.0, k_weights=None):
    """Combine (frame,k,channel) weights using normalized k quadrature."""
    spin = _numeric(spin_factor, "spin factor", real=True)
    if spin.ndim or spin not in (1, 2):
        raise ValueError("spin_factor must be 1 or 2.")
    nk = weights.shape[1]
    k = np.ones(nk) if k_weights is None else _numeric(k_weights, "k weights", real=True)
    if k.shape != (nk,) or np.any(k < 0) or not 0 < k.sum() < np.inf:
        raise ValueError("Invalid k weights.")
    k = k / k.sum()
    weighted = weights * k[None, :, None]
    return dict(
        spin_factor=spin,
        k_weights=k,
        sin_theta=np.sqrt(weights),
        excited_electrons_per_k=spin * weights.sum(axis=-1),
        excited_electrons=spin * weighted.sum(axis=(1, 2)),
        participation_ratio_per_k=_participation(weights, -1),
        participation_ratio=_participation(weighted, (1, 2)),
    )


def analyze(
    c_ref=None,
    c_t=None,
    *,
    S=None,
    M=None,
    spin_factor=2.0,
    k_weights=None,
    ortho_tol=1e-10,
    sin_tol=1e-12,
    cos_tol=1e-12,
    track_modes=False,
):
    """Return arrays with explicit frame and k axes. Supply either orbitals or M."""
    for value in (ortho_tol, sin_tol, cos_tol):
        if _numeric(value, "tolerance", real=True).ndim or not 0 <= value < 1:
            raise ValueError("Tolerances must be scalars in [0,1).")
    trajectory = _trajectory(c_t if M is None else M)
    nf, nk, nb, no = trajectory.shape
    if M is not None:
        if any(x is not None for x in (c_ref, c_t, S)) or nb != no or track_modes:
            raise ValueError("Overlap-only mode requires square M alone and cannot track modes.")
    else:
        ref = _numeric(c_ref, "reference")
        if ref.ndim == 2 and nk == 1:
            ref = ref[None]
        if ref.shape != (nk, nb, no) or nb < no:
            raise ValueError("Reference and trajectory dimensions disagree.")
    if S is not None:
        S = _numeric(S, "basis overlap")
        if S.ndim == 2 and S.shape == (nb, nb):
            S = np.broadcast_to(S, (nk, nb, nb))
        if S.shape != (nk, nb, nb) or _max(S - S.conj().swapaxes(-1, -2)) > ortho_tol:
            raise ValueError("Expected Hermitian basis overlap with compatible shape.")
        S = (S + S.conj().swapaxes(-1, -2)) / 2
        try:
            chol = np.linalg.cholesky(S)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Basis overlap must be positive definite.") from exc
    arrays = {}
    for k in range(nk):

        def apply(x):
            return x if S is None else S[k] @ x

        for f in range(nf):
            td = trajectory[f, k]
            if M is not None:
                pair = _overlap(td, ortho_tol)
            else:
                pair = _pair(
                    ref[k], td, apply, None if S is None else chol[k], ortho_tol, sin_tol, cos_tol
                )
            if track_modes and f:
                score = sum(
                    abs(arrays[key][f - 1, k].conj().T @ apply(pair[key])) ** 2
                    for key in ("hole", "electron")
                )
                order = _match(score)
                pair = {
                    key: value[..., order] if np.ndim(value) else value for key, value in pair.items()
                }
            for key, value in pair.items():
                if key not in arrays:
                    arrays[key] = np.empty((nf, nk) + value.shape, dtype=value.dtype)
                arrays[key][f, k] = value
    arrays.update(metrics(arrays["weights"], spin_factor, k_weights))
    arrays["active_mask"] = arrays["sin_theta"] > sin_tol
    arrays["theta"] = np.arctan2(arrays["sin_theta"], arrays["cos_theta"])
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Nonfinite DTO result.")
    return arrays
