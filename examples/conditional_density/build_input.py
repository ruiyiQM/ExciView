"""Regenerate the independently authored BSD-3-Clause synthetic LiF inputs."""

import struct
import sys
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from exciview.io.cube_tools import BOHR_TO_ANGSTROM


def write_cube(path, values, origin, voxel, atoms):
    def row(values):
        return " ".join(f"{value:.12e}" for value in values / BOHR_TO_ANGSTROM)

    lines = ["Synthetic LiF orbital, BSD-3-Clause", "OUTER LOOP: X, MIDDLE LOOP: Y, INNER LOOP: Z",
             f"2 {row(origin)}"]
    lines.extend(f"{n} {row(vector)}" for n, vector in zip(values.shape, voxel))
    lines.extend(f"{z} 0 {row(position)}" for z, position in zip((3, 9), atoms))
    flattened = values.ravel()
    lines.extend(" ".join(f"{value:.8e}" for value in flattened[start:start + 6])
                 for start in range(0, flattened.size, 6))
    path.write_text("\n".join(lines) + "\n")


def main():
    root = HERE / "input"
    data, output, orbitals = (root / name for name in ("producer", "libbse.d", "orbitals"))
    for directory in (data, output, orbitals):
        directory.mkdir(parents=True, exist_ok=True)
    cell = (4.03 / 2) * (np.ones((3, 3)) - np.eye(3))
    frac = np.array([[0, 0.75, 0.75], [0.5, 0.25, 0.25]])
    atoms = frac @ cell
    geometry = ["lattice_vector " + " ".join(str(value) for value in vector) for vector in cell]
    geometry += ["atom_frac " + " ".join(str(value) for value in point) + " " + symbol
                 for point, symbol in zip(frac, ("Li", "F"))]
    (root / "geometry.in").write_text("\n".join(geometry) + "\n")
    (root / "libbse.in").write_text(
        "input_dir producer\noutput_dir libbse.d\ninput_format auto\n"
        "wavefunction_gauge native\nnocc 1\nnvirt 1\nbse_use_fine_kgrid 0\n"
    )
    (data / "basis_out").write_text("2 7 7 aims\n")
    points = np.array(list(product((0, 0.5), (0, 0.5), (0,))))
    (data / "bz_sampling_out").write_text("2 2 1\n4\n" + "".join(
        f"{k} 0.25 " + " ".join(map(str, point)) + "\n"
        for k, point in enumerate(points, 1)
    ))
    (data / "band_out").write_text("4\n1\n7\n7\n0.0\n" + "".join(
        f"{k} 1\n" + "".join(f"{band} {2 if band <= 6 else 0} {band-7} {27.2114*(band-7)}\n"
                              for band in range(1, 8)) for k in range(1, 5)
    ))
    # A synthetic LibRPA v1 rank file gives the validator a portable binary hash.
    basis = np.eye(7, dtype="<c16").tobytes()
    (data / "KS_eigenvector_0.dat").write_bytes(
        struct.pack("<6i", -12345679, 28, 4, 1, 7, 7)
        + b"".join(struct.pack("<iq", k, 72 + (k-1)*len(basis)) for k in range(1, 5))
        + basis * 4
    )
    (output / "Excitation_Energy_singlet.dat").write_text("0.90000000\n")
    (output / "Excitation_Amplitude_singlet_0.dat").write_text(
        " ".join(["(0.50000000,0.00000000)"] * 4) + "\n"
    )
    n = 8
    voxel = cell / n
    coordinates = np.moveaxis(np.indices((n, n, n)), 0, -1) @ voxel
    shifts = np.array(list(product(range(-2, 3), repeat=3)))
    for k, point in enumerate(points, 1):
        phase = np.exp(2j * np.pi * (shifts @ point))
        for band, atom, width in ((6, atoms[1], 0.43), (7, atoms[0], 0.53)):
            displacement = coordinates - atom - (shifts @ cell)[:, None, None, None, :]
            localized = np.exp(-np.sum(displacement**2, axis=-1) / (2 * width**2))
            if band == 6:
                localized *= displacement[..., 0]
            gauge = np.exp(0.29j * (band + k))
            orbital = np.einsum("t,txyz->xyz", phase, localized) * gauge
            orbital /= np.sqrt(np.sum(np.abs(orbital)**2) * abs(np.linalg.det(voxel)))
            label = f"{band:05d}_spin_1_k_point_{k:04d}.cube"
            for part, values in (("", orbital.real), ("_imag", orbital.imag)):
                write_cube(orbitals / f"cube_eigenstate{part}_{label}", values, np.zeros(3), voxel, atoms)
            if band == 6 and k in (2, 3):
                write_cube(orbitals / f"cube_eigenstate_density_{label}", np.abs(orbital)**2,
                           np.zeros(3), voxel, atoms)
                axis = 0 if k == 3 else 1
                shifted = orbital * np.exp(2j * np.pi * point[axis])
                for part, values in (("", shifted.real), ("_imag", shifted.imag)):
                    write_cube(orbitals / f"translated_eigenstate{part}_{label}", values,
                               cell[axis], voxel, atoms)


if __name__ == "__main__":
    main()
