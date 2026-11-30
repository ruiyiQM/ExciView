import unittest
from pathlib import Path

import numpy as np
from ase.units import Bohr

from exciview.io.cube_tools import read_cube_grid


ROOT = Path(__file__).resolve().parents[1]


class ExampleTests(unittest.TestCase):
    def test_average_density_example_has_visible_normalized_fields(self):
        expected = ROOT / "examples" / "average_density" / "expected"
        fields = []
        for name in ("avg_hole_state_0.cube", "avg_elec_state_0.cube"):
            path = expected / name
            self.assertTrue(path.is_file(), f"Missing example output: {path}")
            data, atoms, origin, spacing = read_cube_grid(path)
            self.assertGreaterEqual(min(data.shape), 24)
            self.assertGreater(float(data.max()), 0.0)
            self.assertGreater(float(np.ptp(data)), 0.5 * float(data.max()))
            visible = data > 0.2 * data.max()
            self.assertGreater(int(visible.sum()), 8)
            self.assertLess(int(visible.sum()), data.size // 2)
            integral = float(data.sum() * abs(np.linalg.det(spacing)) / Bohr**3)
            self.assertAlmostEqual(integral, 1.0, places=4)
            atom_grid = np.rint(
                np.linalg.solve(spacing.T, (atoms.positions - origin).T).T
            ).astype(int) % np.array(data.shape)
            atom_values = np.array([data[tuple(index)] for index in atom_grid])
            mg = atom_values[atoms.numbers == 12].mean()
            oxygen = atom_values[atoms.numbers == 8].mean()
            if "hole" in name:
                self.assertGreater(oxygen, 100 * mg)
            else:
                self.assertGreater(mg, 100 * oxygen)
            fields.append(data)
        self.assertFalse(np.allclose(fields[0], fields[1]))

    def test_mulliken_example_is_mgo_and_closes(self):
        expected = ROOT / "examples" / "mulliken" / "expected" / "mulliken.npz"
        self.assertTrue(expected.is_file(), f"Missing example output: {expected}")
        with np.load(expected) as arrays:
            np.testing.assert_array_equal(arrays["atom_ids"], np.arange(1, 9))
            self.assertAlmostEqual(float(arrays["hole_atoms"].sum()), 1.0)
            self.assertAlmostEqual(float(arrays["electron_atoms"].sum()), 1.0)
            self.assertGreater(float(arrays["hole_atoms"][4:].sum()), 0.8)
            self.assertGreater(float(arrays["electron_atoms"][:4].sum()), 0.7)
            np.testing.assert_allclose(
                arrays["hole_orbitals"].sum(axis=1), arrays["hole_atoms"]
            )
            np.testing.assert_allclose(
                arrays["electron_orbitals"].sum(axis=1), arrays["electron_atoms"]
            )


if __name__ == "__main__":
    unittest.main()
