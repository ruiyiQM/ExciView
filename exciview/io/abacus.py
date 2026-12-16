"""Native ABACUS scalar Bloch cubes and the LibRPA v0 structure export."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .._constants import BOHR_TO_ANGSTROM as BOHR, ELEMENTS
from .cube_tools import read_cube_grid_fast


@dataclass(frozen=True)
class Structure:
    cell: np.ndarray  # Bohr, direct vectors as rows
    reciprocal: np.ndarray
    positions: np.ndarray
    types: np.ndarray
    mesh: tuple
    k_cart: np.ndarray
    kpoints: np.ndarray  # fractional, without folding


def read_stru_out(path):
    """Read exactly one full, unshifted v0 mesh, including its identity map."""
    with Path(path).open() as stream:
        def row(size, dtype=float):
            words = stream.readline().split()
            if len(words) != size:
                raise ValueError(f"Expected {size} fields in {path}")
            values = np.array(words, dtype=dtype)
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite structure field in {path}")
            return values

        cell = np.array([row(3) for _ in range(3)])
        reciprocal = np.array([row(3) for _ in range(3)])
        if not np.allclose(cell @ reciprocal.T, 2*np.pi*np.eye(3), rtol=0, atol=1e-7):
            raise ValueError("Inconsistent direct and reciprocal lattices.")
        nat = int(stream.readline())
        if nat < 1:
            raise ValueError("Missing ABACUS atoms.")
        atoms = np.array([row(4) for _ in range(nat)])
        types = atoms[:, 3].astype(int)
        if not np.array_equal(types, atoms[:, 3]) or min(types) < 1:
            raise ValueError("Expected positive integer atom types.")
        mesh = tuple(map(int, row(3, int)))
        if min(mesh) < 1:
            raise ValueError("Invalid mesh.")
        nk = math.prod(mesh)
        cart = np.array([row(3) for _ in range(nk)])
        if any(int(stream.readline()) != k for k in range(1, nk+1)) or stream.read().strip():
            raise ValueError("Expected the v0 identity k map and no trailing records.")
    points = cart @ cell.T / (2*np.pi)
    slots = np.rint(points * mesh).astype(int)
    if (not np.allclose(points, slots / mesh, atol=1e-8, rtol=0)
            or len(np.unique(slots % mesh, axis=0)) != nk):
        raise ValueError("Shifted, duplicate or incomplete ABACUS k mesh.")
    return Structure(cell, reciprocal, atoms[:, :3], types, mesh, cart, slots / mesh)


class AbacusCubeProvider:
    """Read one-based (k, band) pairs, returning complex ψ in Å⁻³ᐟ²."""

    periodic = True
    cube_unit = "bohr^-3/2"

    def __init__(self, directory, stru_out, *, type_to_z=None, binding_manifest=None,
                 cube_unit="bohr^-3/2"):
        if cube_unit != self.cube_unit:
            raise ValueError("ABACUS wavefunctions require bohr^-3/2.")
        self.directory = Path(directory).expanduser().resolve()
        self.geometry = Path(stru_out).expanduser().resolve()
        self.structure = read_stru_out(self.geometry)
        self.used_files = {self.geometry}
        self.manifest = None
        if binding_manifest is not None:
            self.manifest = Path(binding_manifest).expanduser().resolve()
            self.used_files.add(self.manifest)
            data = json.loads(self.manifest.read_text())
            if not isinstance(data, dict):
                raise ValueError("Expected a binding manifest object.")
            mapping = data.get("type_to_z")
            if mapping is not None:
                if type_to_z is not None:
                    raise ValueError("Specify only one ABACUS type map.")
                type_to_z = mapping
        self.type_to_z = {}
        if type_to_z is not None:
            if not isinstance(type_to_z, dict):
                raise ValueError("Expected one-based type IDs mapped to elements.")
            for key, value in type_to_z.items():
                z = ELEMENTS.index(value) if isinstance(value, str) else value
                if type(z) is not int or not 1 <= z <= 118 or int(key) in self.type_to_z:
                    raise ValueError("Invalid element or duplicate ABACUS type.")
                self.type_to_z[int(key)] = z
            if set(self.type_to_z) != set(self.structure.types):
                raise ValueError("Incomplete ABACUS type map.")
        self.files = {}
        for path in self.directory.glob("wfi*.cube"):
            match = re.fullmatch(r"wfi(\d+)s1k(\d+)(re|im)\.cube", path.name)
            if not match:
                if re.fullmatch(r"wfi\d+s\d+k\d+(re|im)\.cube", path.name):
                    raise ValueError("Mixed spin channels in ABACUS cube directory.")
                continue
            band, k, part = match.groups()
            key = int(k), int(band), part
            if (key in self.files or not 1 <= int(k) <= len(self.structure.kpoints)
                    or int(band) < 1 or not path.is_file()):
                raise ValueError(f"Invalid or duplicate orbital {path}")
            self.files[key] = (path,)
        if not self.files:
            raise ValueError("No native ABACUS orbitals.")
        self.select_grid({(k, b) for k, b, part in self.files})
        self.atoms = None
        self._read(next(iter(self.files)))
        self.geometry_atoms = self.atoms

    def select_grid(self, pairs):
        for k, band in pairs:
            if any((k, band, part) not in self.files for part in ("re", "im")):
                raise ValueError(f"Missing complex pair at k={k}, band={band}.")

    def _read(self, key):
        path, = self.files[key]
        grid, header = read_cube_grid_fast(path)
        s = self.structure
        shape = np.array(header.shape)
        numbers, positions = header.atom_numbers, header.atom_positions_angstrom
        if (header.n_atoms != len(s.types) or np.any(numbers <= 0)
                or np.any(header.origin_angstrom != 0)
                or np.any(abs(header.cell_angstrom/BOHR - s.cell) > shape[:, None]*5e-7 + 1e-8)):
            raise ValueError(f"Invalid ABACUS atoms, origin or cell in {path}")
        for comment in header.comments:
            if "OUTER LOOP" in comment.upper() and re.findall(
                    r"LOOP:\s*([XYZ])", comment.upper()) != list("XYZ"):
                raise ValueError("Expected z-fastest cube ordering.")
        delta = positions/BOHR - s.positions
        delta -= np.rint(delta @ np.linalg.inv(s.cell)) @ s.cell
        if np.max(abs(delta)) > 2e-6:
            raise ValueError(f"ABACUS atom coordinates disagree in {path}")
        if self.atoms is None:
            species = self.type_to_z.copy()
            for t, z in zip(s.types, numbers):
                if species.setdefault(t, z) != z:
                    raise ValueError(f"ABACUS atom types disagree in {path}")
            self.atoms = numbers, positions
            self.origin = header.origin_angstrom
            self.shape = header.shape
            self.cell = s.cell * BOHR
            self.spacing = self.cell / shape[:, None]
            self.voxel_volume = float(abs(np.linalg.det(self.spacing)))
            self._printed_spacing = header.voxel_vectors_angstrom
        elif (self.shape != header.shape
              or not np.array_equal(self._printed_spacing, header.voxel_vectors_angstrom)
              or not np.array_equal(numbers, self.atoms[0])
              or not np.array_equal(positions, self.atoms[1])):
            raise ValueError(f"Inconsistent cube grid or atoms in {path}")
        self.used_files.add(path)
        return grid

    def read_orbital(self, k, band):
        self.select_grid([(k, band)])
        grid = self._read((k, band, "re")).astype(complex)
        grid.imag = self._read((k, band, "im"))
        grid *= BOHR**-1.5
        return grid, float(np.vdot(grid, grid).real * self.voxel_volume)
