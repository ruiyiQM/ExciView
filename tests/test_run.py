import hashlib
import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from exciview.analysis.spectrum import (
    gaussian_absorption_spectrum,
    lorentzian_absorption_spectrum,
)
from exciview.main import main
from exciview.run import RunMetadata
from exciview.spectrum_cli import main as spectrum_main, write_spectrum_csv
from exciview.validate import main as validation_main, validate_run


CONTROL = """
xc pbe
k_grid 2 1 1
output bse_eigenvectors
neutral_excitation bse
bse_s_t singlet
state_lower_limit 2
state_upper_limit 3
"""

AIMS_OUTPUT = """
FHI-aims version      : 260824
Commit number         : abc123
Found k-point grid:         2         1         1
BSE eigenvectors will be saved.
calculating BSE singlet states
| Number of spin channels           :        1
The structure contains 2 atoms, and a total of 4.000 electrons.
| Number of k-points                             :       2
K-point: 1 at 0.000000 0.000000 0.000000 (in units of recip. lattice)
K-point: 2 at 0.500000 0.000000 0.000000 (in units of recip. lattice)
Periodic BSE calculation starts...
n_high_state= 3
n_low_state= 2
The volume of the cell is : 10.0
solve BSE matrix, dimension: 2
bse result TDA, lowest 20
Have a nice day.
"""

DIPOLES = """Eigenvalue(eV) Real(S_x) Imag(S_x) Abs(S_x) Real(S_y) Imag(S_y) Abs(S_y) Real(S_z) Imag(S_z) Abs(S_z)
2.0 1.0 0.0 1.0 0.0 0.0 0.0 0.0 0.0 0.0
3.0 0.0 0.0 0.0 1.0 0.0 1.0 0.0 0.0 0.0
"""


def write_run(directory, aims_output=AIMS_OUTPUT):
    directory = Path(directory)
    (directory / "control.in").write_text(CONTROL)
    (directory / "geometry.in").write_text("atom 0 0 0 Si\n")
    (directory / "aims.out").write_text(aims_output)
    (directory / "BSE_transition_dipole.dat").write_text(DIPOLES)
    header = [170915, -910910, 1, 2, 2, 2] + [0] * 10
    (directory / "bse_eigenvector.csc").write_bytes(
        struct.pack("<16q", *header)
        + struct.pack("<2q", 1, 2)
        + struct.pack("<2i", 1, 2)
        + struct.pack("<4d", 1.0, 0.0, 1.0, 0.0)
    )


def write_manifest(directory):
    directory = Path(directory)
    names = (
        "control.in", "geometry.in", "aims.out",
        "bse_eigenvector.csc", "BSE_transition_dipole.dat",
    )
    files = {}
    for name in names:
        data = (directory / name).read_bytes()
        files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {
        "schema_version": 1,
        "name": "synthetic run",
        "metadata": {
            "aims_version": "260824", "k_grid": [2, 1, 1],
            "n_electrons": 4.0, "n_spin": 1,
            "valence_bands": [2], "conduction_bands": [3],
            "bse_channel": "singlet", "tda": True,
            "cell_volume_bohr3": 10.0, "dimension": 2,
        },
        "files": files,
        "eigenvector_norms": {"count": 2, "tolerance": 1e-12},
    }
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


class RunMetadataTests(unittest.TestCase):
    def test_reads_and_cross_checks_completed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            metadata = RunMetadata.from_directory(directory)
            self.assertEqual(metadata.aims_version, "260824")
            self.assertEqual(metadata.aims_commit, "abc123")
            self.assertEqual(metadata.k_grid, (2, 1, 1))
            self.assertEqual(metadata.k_points, ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0)))
            self.assertEqual(metadata.k_weights, (0.5, 0.5))
            self.assertEqual(metadata.valence_bands, (2,))
            self.assertEqual(metadata.conduction_bands, (3,))
            self.assertEqual((metadata.nk, metadata.nv, metadata.nc, metadata.dimension), (2, 1, 1, 2))
            self.assertEqual(metadata.cell_volume_bohr3, 10.0)

    def test_rejects_incomplete_or_shifted_run(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory, AIMS_OUTPUT.replace("Have a nice day.", ""))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                RunMetadata.from_directory(directory)

            write_run(directory, AIMS_OUTPUT.replace("0.500000", "0.250000"))
            with self.assertRaisesRegex(ValueError, "k-point order"):
                RunMetadata.from_directory(directory)

    def test_validates_golden_manifest_and_all_state_norms(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            manifest = write_manifest(directory)
            result = validate_run(directory, manifest)
            self.assertEqual(result["dimension"], 2)
            self.assertEqual(result["max_norm_error"], 0.0)

            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(validation_main([directory, str(manifest)]), 0)
            self.assertIn("PASS: synthetic run", output.getvalue())

            (Path(directory) / "geometry.in").write_text("atom 0 0 0 C \n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_run(directory, manifest)

    def test_golden_validation_checks_every_state_norm(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            path = Path(directory) / "bse_eigenvector.csc"
            data = bytearray(path.read_bytes())
            data[-16:] = struct.pack("<2d", 0.5, 0.0)
            path.write_bytes(data)
            manifest = write_manifest(directory)
            with self.assertRaisesRegex(ValueError, "normalization"):
                validate_run(directory, manifest)

    def test_writes_gaussian_and_lorentzian_spectrum_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            energies = np.array([2.0, 3.0])
            dipoles = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            cases = (
                ("gaussian", "x", gaussian_absorption_spectrum, 0),
                ("lorentzian", "y", lorentzian_absorption_spectrum, 1),
            )
            for broadening, axis, function, axis_index in cases:
                with self.subTest(broadening=broadening, axis=axis):
                    output = Path(directory) / f"{broadening}.csv"
                    result = write_spectrum_csv(
                        directory, output, broadening, 0.2, 1.0, 3.0,
                        step_eV=1.0, axis=axis,
                    )
                    text = output.read_text()
                    rows = text.split("energy_eV,epsilon2\n", 1)[1]
                    data = np.loadtxt(io.StringIO(rows), delimiter=",")
                    np.testing.assert_allclose(data[:, 0], [1.0, 2.0, 3.0])
                    expected = function(
                        energies, dipoles, [1.0, 2.0, 3.0], 0.2,
                        n_kpoints=2, cell_volume_bohr3=10.0, axis=axis_index,
                    )
                    np.testing.assert_allclose(data[:, 1], expected, rtol=1e-13)
                    self.assertEqual(result["point_count"], 3)
                    self.assertIn(f"# broadening={broadening}", text)
                    self.assertIn(f"# axis={axis}", text)
                    self.assertIn("# transition_dipole_sha256=", text)
                    with self.assertRaisesRegex(ValueError, "already exists"):
                        write_spectrum_csv(
                            directory, output, broadening, 0.2, 1.0, 3.0,
                            step_eV=1.0, axis=axis,
                        )

    def test_spectrum_cli_exports_average_axis(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            output_file = Path(directory) / "spectrum.csv"
            output = io.StringIO()
            arguments = [
                directory, str(output_file), "--broadening", "gaussian",
                "--width", "0.2", "--energy-min", "1", "--energy-max", "3",
                "--step", "1", "--axis", "average",
            ]
            with redirect_stdout(output):
                self.assertEqual(spectrum_main(arguments), 0)
            self.assertIn("Wrote 3 points", output.getvalue())
            self.assertIn("# axis=average", output_file.read_text())
            with self.assertRaisesRegex(ValueError, "energy-max"):
                write_spectrum_csv(
                    directory, Path(directory) / "invalid.csv", "gaussian",
                    0.2, 3.0, 3.0, axis="average",
                )
            with self.assertRaisesRegex(ValueError, "axis"):
                write_spectrum_csv(
                    directory, Path(directory) / "invalid.csv", "gaussian",
                    0.2, 1.0, 3.0, axis="diagonal",
                )

    def test_cli_uses_detected_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            write_run(directory)
            output = io.StringIO()
            with patch("builtins.input", side_effect=[directory, "0", "0"]), redirect_stdout(output):
                main()
            self.assertIn("Detected (2, 1, 1) grid, 1 valence × 1 conduction", output.getvalue())


if __name__ == "__main__":
    unittest.main()
