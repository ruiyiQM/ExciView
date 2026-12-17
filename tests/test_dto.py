"""Analytic principal angles, gauge freedom and schema checks."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from exciview.analysis.dto import analyze, _match
from exciview.dto_cli import main
from exciview.results import sha256_file


def states(*angles):
    n = len(angles)
    return np.eye(2 * n, n), np.vstack([np.diag(np.cos(angles)), 1j * np.diag(np.sin(angles))])


class DTOTests(unittest.TestCase):
    def test_two_level_precision(self):
        for theta in (1e-8, 1e-14):
            ref, td = states(theta)
            exact = analyze(ref, td, sin_tol=0)
            naive = analyze(M=ref.T @ td)
            self.assertAlmostEqual(exact["weights"].item() / theta**2, 1, places=14)
            self.assertGreater(abs(naive["weights"].item() / theta**2 - 1), 0.5)
            self.assertAlmostEqual(abs(exact["electron"][0, 0, 1, 0]), 1)

    def test_gauge_and_reconstruction(self):
        ref, td = states(0.1, 0.7, 0.4)
        rng = np.random.default_rng(12)

        def rotation():
            return np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))[0]

        res = analyze(ref @ rotation(), td @ rotation())
        w = np.sin([0.7, 0.4, 0.1]) ** 2
        np.testing.assert_allclose(res["weights"][0, 0], w)
        self.assertAlmostEqual(res["participation_ratio"].item(), w.sum() ** 2 / (w @ w))
        h, e, t = [res[key][0, 0] for key in ("hole", "electron", "rotated_td")]
        np.testing.assert_allclose(h.conj().T @ t, np.diag(np.sqrt(1 - w)), atol=1e-14)
        np.testing.assert_allclose(h * np.sqrt(1 - w) + e * np.sqrt(w), t, atol=1e-14)
        np.testing.assert_allclose(e.conj().T @ e, np.eye(3), atol=1e-13)

    def test_full_and_zero(self):
        ref, td = states(np.pi / 2, 0.25, np.pi / 2, 0)
        td[:4, [0, 2]] = 0
        q = np.linalg.qr(np.random.default_rng(8).normal(size=(4, 4)))[0]
        result = analyze(ref @ q, td @ q)
        h = result["hole"][0, 0]
        np.testing.assert_allclose(h.conj().T @ h, np.eye(4), atol=1e-13)
        np.testing.assert_array_equal(result["active_mask"][0, 0], [True, True, True, False])
        zero = analyze(ref, ref)
        for key in ("electron", "active_mask", "participation_ratio", "excited_electrons"):
            self.assertFalse(zero[key].any())

    def test_mixed_scale_promotions(self):
        ref, td = states(np.pi / 2, np.pi / 2 - 1e-7, 1e-8, 0.2)
        q = np.linalg.qr(np.random.default_rng(4).normal(size=(4, 4)))[0]
        result = analyze(ref @ q, td @ q)
        h = result["hole"][0, 0]
        np.testing.assert_allclose(h.conj().T @ h, np.eye(4), atol=1e-13)
        np.testing.assert_allclose(result["cos_theta"][0, 0, 1], 1e-7, rtol=1e-7)
        np.testing.assert_allclose(result["sin_theta"][0, 0, -1], 1e-8, rtol=1e-7)

    def test_metric_k_quadrature(self):
        ref, td = states(0.4)
        transform = np.array([[2, 0.5j], [0, 1]])
        S = transform.conj().T @ transform
        c = np.linalg.inv(transform)
        res = analyze([ref, c @ ref], [ref, c @ td], S=[np.eye(2), S], k_weights=[1, 3], spin_factor=1)
        self.assertAlmostEqual(res["excited_electrons"].item(), 0.75 * np.sin(0.4) ** 2)
        self.assertLess(res["max_he_overlap"].max(), 1e-14)
        np.testing.assert_allclose(res["k_weights"], [0.25, 0.75])
        for key in ("hole", "electron"):
            v = res[key][0, 1]
            np.testing.assert_allclose(v.conj().T @ S @ v, 1)

    def test_tracking(self):
        ref, a = states(0.5, 0.1)
        _, b = states(0.2, 0.6)
        trajectory = np.array([a, b])[:, None]
        np.testing.assert_allclose(analyze(ref, trajectory)["theta"][1, 0], [0.6, 0.2])
        tracked = analyze(ref, trajectory, track_modes=True)
        np.testing.assert_allclose(tracked["theta"][1, 0], [0.2, 0.6])
        np.testing.assert_array_equal(_match(np.array([[0.8, 0.7], [0.6, 0.1]])), [1, 0])

    def test_invalid(self):
        ref, td = states(0.2)
        for kw in (
            dict(S=[[1, 1], [0, 1]]),
            dict(S=np.diag([1, 0])),
            dict(S=np.diag([1, -1])),
            dict(S=np.eye(3)),
            dict(S=[[1, 0], [0, np.inf]]),
            dict(k_weights=[0]),
            dict(spin_factor=0),
            dict(ortho_tol=np.nan),
            dict(sin_tol=-1),
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                analyze(ref, td, **kw)
        for a, b in (
            (ref, td * 2),
            (2 * ref, td),
            (ref, td * np.nan),
            (td.T, ref),
            (ref, td[None, None, None]),
        ):
            with self.assertRaises(ValueError):
                analyze(a, b)
        for m in (np.eye(2) * 2, ref, [[np.nan]]):
            with self.assertRaises(ValueError):
                analyze(M=m)

    def test_cli(self):
        ref, td = states(0.1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.npz"
            prefix = Path(tmp) / "out"
            args = ["run", "--source", str(path), "--output-prefix", str(prefix)]
            np.savez(
                path,
                schema_version=1,
                C_ref=ref,
                C_t=np.array([ref, td])[:, None],
                times=[0, 0.5],
                kpoints=np.zeros((1, 3)),
            )
            main(args + ["--frames", "1", "--track-modes"])
            doc = json.loads(prefix.with_suffix(".json").read_text())
            self.assertEqual(doc["precision_mode"], "residual_exact")
            self.assertEqual(doc["times"], [0.5])
            self.assertEqual(doc["source_sha256"][str(path)], sha256_file(path))
            with np.load(prefix.with_suffix(".npz")) as out:
                self.assertAlmostEqual(out["excited_electrons"].item(), 2 * np.sin(0.1) ** 2)
            np.savez(path, schema_version=1, M=[[0.5]])
            main(args + ["--force"])
            doc = json.loads(prefix.with_suffix(".json").read_text())
            self.assertEqual(doc["precision_mode"], "overlap_only")
            self.assertEqual(doc["excited_electrons"], [1.5])
            for data in (
                dict(schema_version=2, M=[[1]]),
                dict(schema_version=1, M=[[1]], S=[[1]]),
                dict(schema_version=1, M=[[1]], times=[1, 2]),
            ):
                np.savez(path, **data)
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(args + ["--force"])
