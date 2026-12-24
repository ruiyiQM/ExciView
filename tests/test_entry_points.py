"""Compatibility between the package, command dispatcher and console scripts."""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from pathlib import Path

import numpy as np

import exciview
from exciview.main import main
from exciview.results import output_path


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "tests/fixtures/synthetic_periodic"
LIF = ROOT / "examples/conditional_density/input"
ORBITALS = LIF / "aims_export"


class EntryPoints(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_lazy_api(self):
        result = subprocess.run([sys.executable, "-c", """
import sys
import exciview
assert not any(name.startswith("exciview.analysis") for name in sys.modules)
assert not {"numpy", "ase", "scipy"}.intersection(sys.modules)
assert exciview.run.RunMetadata is exciview.RunMetadata
assert exciview.data.KPoint is exciview.KPoint
assert exciview.io.__name__ == "exciview.io"
assert not any(name.startswith("exciview.analysis") for name in sys.modules)
assert callable(exciview.load_states)
assert callable(exciview.load)
"""], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(exciview.__all__), {
            "__version__", "ExcitonState", "KPoint", "RunMetadata", "load",
            "load_states", "reciprocal", "conditional_density", "nto", "dto",
        })
        state = exciview.load(NATIVE, 0)
        self.assertIsInstance(state, exciview.ExcitonState)
        self.assertIsInstance(state.run_metadata, exciview.RunMetadata)
        self.assertIsInstance(state.k_points[0], exciview.KPoint)
        np.testing.assert_allclose(exciview.reciprocal(state)["k_weights"].sum(), 1)
        self.assertAlmostEqual(exciview.nto(state).weights.sum(), 1)
        states = exciview.load_states(LIF, [0, 1, 2])
        density = exciview.conditional_density(states, ORBITALS, atom_index=2, offset=(0.25, 0, 0))
        self.assertEqual(density["document"]["states"], [0, 1, 2])
        np.testing.assert_allclose(exciview.dto(M=[[0.]])["excited_electrons"], [2.])

    def test_help_matches_standalone_commands(self):
        def help_text(entry, args):
            with redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as caught:
                entry([*args, "--help"])
            self.assertEqual(caught.exception.code, 0)
            return out.getvalue()

        overview = help_text(main, [])
        for command, module in (
            ("report", "report_cli"), ("conditional", "conditional_cli"), ("nto", "nto_cli"),
            ("dto", "dto_cli"), ("import", "io.libbse"), ("spectrum", "spectrum_cli"),
            ("validate", "validate"),
        ):
            with self.subTest(command=command):
                self.assertIn(command, overview)
                script = "exciview-import-libbse" if command == "import" else f"exciview-{command}"
                old = help_text(import_module(f"exciview.{module}").main, [])
                new = help_text(main, [command])
                self.assertTrue(old.startswith(f"usage: {script} "))
                self.assertTrue(new.startswith(f"usage: exciview {command} "))
                self.assertEqual(old.replace(script, f"exciview {command}").split(), new.split())

    def test_module_menu_and_exit_status(self):
        shutil.copytree(NATIVE, self.root / "run")

        def invoke(*args, stdin=""):
            return subprocess.run(
                [sys.executable, "-m", "exciview", *args], input=stdin, cwd=self.root,
                env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True, text=True,
            )

        help_result = invoke("nto", "run", "--help")
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertTrue(help_result.stdout.startswith("usage: exciview nto run "))
        for args, stdin in (([], ""), (["run"], "0\n"), (["run", "--orbital-format", "abacus"], "0\n0\n")):
            result = invoke(*args, stdin=stdin)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            if args:
                self.assertIn("--- Menu ---", result.stdout)
        for source, stdin in (("missing", ""), ("run", "bad\n"), ("run", "10000\n")):
            result = invoke(source, stdin=stdin)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("[Error]", result.stderr)
            self.assertNotIn("Traceback", result.stderr)

    def test_report_matches_standalone_with_explicit_mass(self):
        from exciview.report_cli import main as report

        prefix = self.root / "scan_0.5"
        args = [str(NATIVE), "0", str(prefix)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(report([*args, "--retained-mass", "0.99"]), 0)
            expected = {p.name: p.read_bytes() for p in self.root.iterdir()}
            self.assertEqual(main(["report", *args, "--force"]), 0)
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, expected)

    def test_dotted_outputs_and_known_extensions(self):
        for ext in (".npz", ".json", ".cube", ".dat", ".csv", ""):
            self.assertEqual(output_path("scan_0.5" + ext, ".json"), Path("scan_0.5.json"))
        source = self.root / "input.npz"
        np.savez(source, schema_version=1, M=[[0.5]])
        fields = ["run", "--source", str(LIF), "--orbitals", str(ORBITALS)]
        for command, args, cubes in (
            ("report", [str(NATIVE), "0"], []),
            ("nto", ["run", "--source", str(NATIVE), "--state", "0", "--output-prefix"], []),
            ("conditional", [*fields, "--states", "0", "1", "2", "--atom", "2",
                             "--offset", "0.25", "0", "0", "--write-cube", "--output-prefix"],
             [".cube"]),
            ("dto", ["run", "--source", str(source), "--output-prefix"], []),
        ):
            with self.subTest(command=command), redirect_stdout(io.StringIO()):
                folder = self.root / command
                for name in ("scan_0.5", "scan_0.7", "foo.npz"):
                    self.assertEqual(main([command, *args, str(folder / name), "--force"]), 0)
                for stem in ("scan_0.5", "scan_0.7", "foo"):
                    doc = json.loads((folder / (stem + ".json")).read_text())
                    self.assertEqual(doc["arrays"]["file"], stem + ".npz")
                    if command == "report":
                        self.assertEqual(doc["selection"]["target_mass"], 0.99)
                    for ext in [".npz", *cubes]:
                        self.assertTrue((folder / (stem + ext)).is_file(), stem + ext)
                self.assertFalse((folder / "scan_0.json").exists())

    def test_import_warns_and_replaces_archive(self):
        path = self.root / "archive.npz"
        args = ["import", str(LIF), "--v-start", "4", "--c-start", "7", "-o", str(path)]
        for state in (0, 1):
            with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
                main([*args, "--states", str(state)])
            self.assertEqual(json.loads(out.getvalue())["states"], 1)
            if state:
                self.assertIn("overwriting", err.getvalue())
                self.assertIn(path.name, err.getvalue())
            else:
                self.assertEqual(err.getvalue(), "")
            with np.load(path) as archive:
                self.assertEqual(archive["state_ids"].item(), state)
