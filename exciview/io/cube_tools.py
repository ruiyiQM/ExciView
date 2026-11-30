"""Helpers for reading, combining, sampling, and writing Gaussian cube data."""

import numpy as np
try:
    from ase.io.cube import read_cube as ase_read
    from ase.io.cube import write_cube
    ASE_AVAILABLE = True
except ImportError:
    # Keep imports usable when ASE is absent; callers receive a focused error later.
    ASE_AVAILABLE = False
    write_cube = None

def read_cube_grid(filename):
    """Read cube data, atoms, origin, and voxel vectors."""
    if not ASE_AVAILABLE:
        raise ImportError("ASE not installed")

    with open(filename, "r") as f:
        content = ase_read(f, read_data=True)

    required = {"data", "atoms", "origin", "spacing"}
    if not isinstance(content, dict) or not required.issubset(content):
        raise ValueError(f"Cube reader did not provide a complete grid: {filename}")
    data = content["data"]
    atoms = content["atoms"]
    origin = content["origin"]
    spacing = content["spacing"]
    data = np.asarray(data)
    origin = np.asarray(origin, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    cell = np.asarray(atoms.cell, dtype=float)
    if (
        data.ndim != 3
        or not np.isrealobj(data)
        or not np.all(np.isfinite(data))
        or origin.shape != (3,)
        or spacing.shape != (3, 3)
        or cell.shape != (3, 3)
        or not np.all(np.isfinite(origin))
        or not np.all(np.isfinite(spacing))
        or not np.all(np.isfinite(cell))
        or not np.all(np.isfinite(atoms.positions))
    ):
        raise ValueError(f"Invalid cube grid or data: {filename}")
    return data, atoms, origin, spacing


def safe_read_cube(filename):
    """Read cube data and atoms while validating the volumetric array."""
    data, atoms, _, _ = read_cube_grid(filename)
    return data, atoms
