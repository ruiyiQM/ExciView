"""Parsers for FHI-aims Mulliken output and generated input snippets."""

import numpy as np
import re

def parse_bse_transition_dipoles(filename):
    """Return excitation energies in eV and complex Cartesian dipoles."""
    with open(filename, "r") as f:
        first_line = f.readline()
        rows = [line for line in f if line.strip()]

    if first_line.strip() and ("Eigenvalue" not in first_line or "Real(S_x)" not in first_line):
        rows.insert(0, first_line)
    if not rows:
        raise ValueError("BSE transition-dipole file contains no states.")

    data = np.loadtxt(rows, ndmin=2)
    if data.shape[1] != 10 or not np.all(np.isfinite(data)):
        raise ValueError("Invalid BSE transition-dipole data.")

    energies_eV = data[:, 0]
    dipoles = data[:, [1, 4, 7]] + 1j * data[:, [2, 5, 8]]
    if not np.allclose(np.abs(dipoles), data[:, [3, 6, 9]], rtol=0, atol=2e-6):
        raise ValueError("Inconsistent BSE transition-dipole magnitudes.")
    return energies_eV, dipoles


def parse_mulliken_file(filename):
    """Parse band_mulliken output into ``band -> atom -> values`` mappings."""
    mulliken_data = {} 
    current_band = None
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
        # The output is line-oriented, so identify state headers before atom rows.
        for line in lines:
            parts = line.split()
            if not parts: continue
            if parts[0] == "State" and len(parts) == 2 and parts[1].isdigit():
                current_band = int(parts[1])
                mulliken_data[current_band] = {}
                continue
            if current_band is not None and parts[0].isdigit() and int(parts[0]) == current_band:
                try:
                    atom_id = int(parts[3])
                    total_val = float(parts[4])
                    orb_vals = np.array([float(x) for x in parts[5:]])
                    mulliken_data[current_band][atom_id] = {'total': total_val, 'orbitals': orb_vals}
                except: continue
    except FileNotFoundError: return None
    return mulliken_data

def parse_control_for_cubes(control_file="cube_snippet.in"):
    """Return unique ``(k-point, band)`` density requests from a snippet."""
    requests = set()
    pending_band = None
    with open(control_file, "r") as f:
        for line_number, line in enumerate(f, 1):
            parts = line.split("#", 1)[0].split()
            if not parts:
                continue
            if parts[:3] == ["output", "cube", "eigenstate_density"]:
                if pending_band is not None or len(parts) != 4:
                    raise ValueError(f"Invalid cube request at line {line_number}.")
                try:
                    pending_band = int(parts[3])
                except ValueError as error:
                    raise ValueError(f"Invalid cube band at line {line_number}.") from error
                if pending_band <= 0:
                    raise ValueError(f"Invalid cube band at line {line_number}.")
            elif parts[:2] == ["cube", "kpoint"]:
                if pending_band is None or len(parts) != 3:
                    raise ValueError(f"Orphan cube k-point at line {line_number}.")
                try:
                    kpoint = int(parts[2])
                except ValueError as error:
                    raise ValueError(f"Invalid cube k-point at line {line_number}.") from error
                request = (kpoint, pending_band)
                if kpoint <= 0 or request in requests:
                    raise ValueError(f"Invalid or duplicate cube request at line {line_number}.")
                requests.add(request)
                pending_band = None
    if pending_band is not None:
        raise ValueError("Cube request is missing its k-point modifier.")
    if not requests:
        raise ValueError("Cube snippet contains no eigenstate-density requests.")
    return requests

def parse_snippet_for_mapping(filename):
    """Extract k-point labels from the generated Mulliken snippet."""
    k_indices = []
    try:
        with open(filename, 'r') as f:
            for line in f:
                if line.strip().startswith("output band_mulliken"):
                    match = re.search(r"K_(\d+)", line)
                    if match: k_indices.append(int(match.group(1)))
    except: return None
    return k_indices
