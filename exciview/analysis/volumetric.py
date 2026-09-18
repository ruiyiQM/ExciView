"""Generate cube requests and form weighted average electron/hole densities."""

import glob
from pathlib import Path

import numpy as np

from exciview.io.aims_parser import parse_control_for_cubes
from exciview.io.cube_tools import ASE_AVAILABLE, read_cube_grid, write_cube


def _marginal_weights(exciton):
    weights = np.asarray(exciton.weights)
    expected_shape = (exciton.nk, exciton.nv, exciton.nc)
    if (not np.isrealobj(weights) or weights.shape != expected_shape or
            not np.all(np.isfinite(weights)) or
            np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, rtol=1e-8, atol=1e-10)):
        raise ValueError("Exciton weights must be real, finite, nonnegative, and normalized to one.")
    return weights.sum(axis=2), weights.sum(axis=1)


def generate_cube_inputs(exciton, threshold=0.01, filename="cube_snippet.in"):
    """Generate eigenstate-density requests for significant hole/electron bands."""
    if not np.isfinite(threshold) or threshold < 0 or threshold > 1:
        raise ValueError("threshold must be between zero and one.")
    hole_weights, electron_weights = _marginal_weights(exciton)
    hole_bands = set(range(exciton.v_start, exciton.v_start + exciton.nv))
    electron_bands = set(range(exciton.c_start, exciton.c_start + exciton.nc))
    if hole_bands & electron_bands:
        raise ValueError("Hole and electron active band ranges overlap.")
    selected_hole = hole_weights >= threshold
    selected_electron = electron_weights >= threshold
    selected_hole &= hole_weights > 0
    selected_electron &= electron_weights > 0
    hole_full = float(hole_weights.sum())
    electron_full = float(electron_weights.sum())
    hole_mass = float(hole_weights[selected_hole].sum())
    electron_mass = float(electron_weights[selected_electron].sum())
    hole_omitted = hole_full - hole_mass
    electron_omitted = electron_full - electron_mass
    if hole_mass <= 0 or electron_mass <= 0:
        raise ValueError("threshold selects no positive hole or electron weight.")

    with open(filename, "w") as f:
        f.write(f"# ExciView average-density cube requests | state {exciton.id}\n")
        f.write(f"# threshold={threshold:.15g}\n")
        f.write(f"# hole_full_weight={hole_full:.15g}\n")
        f.write(f"# hole_retained_weight={hole_mass:.15g}\n")
        f.write(f"# hole_omitted_weight={hole_omitted:.15g}\n")
        f.write(f"# electron_full_weight={electron_full:.15g}\n")
        f.write(f"# electron_retained_weight={electron_mass:.15g}\n")
        f.write(f"# electron_omitted_weight={electron_omitted:.15g}\n")
        f.write("\n# Hole\n")
        for k, v in zip(*np.nonzero(selected_hole)):
            f.write(f"output cube eigenstate_density {exciton.v_start + v}\n")
            f.write(f"   cube kpoint {k + 1}\n")

        f.write("\n# Electron\n")
        for k, c in zip(*np.nonzero(selected_electron)):
            f.write(f"output cube eigenstate_density {exciton.c_start + c}\n")
            f.write(f"   cube kpoint {k + 1}\n")
    print(
        f"Requests written to {filename} "
        f"(retained/omitted hole={hole_mass:.6g}/{hole_omitted:.6g}, "
        f"electron={electron_mass:.6g}/{electron_omitted:.6g})"
    )
    return {
        "hole_full_weight": hole_full,
        "hole_retained_weight": hole_mass,
        "hole_omitted_weight": hole_omitted,
        "electron_full_weight": electron_full,
        "electron_retained_weight": electron_mass,
        "electron_omitted_weight": electron_omitted,
    }


def _same_grid(reference, candidate):
    ref_data, ref_atoms, ref_origin, ref_spacing = reference
    data, atoms, origin, spacing = candidate
    return (
        data.shape == ref_data.shape
        and np.allclose(origin, ref_origin, rtol=0, atol=1e-8)
        and np.allclose(spacing, ref_spacing, rtol=1e-10, atol=1e-8)
        and np.allclose(atoms.cell, ref_atoms.cell, rtol=1e-10, atol=1e-8)
        and np.array_equal(atoms.pbc, ref_atoms.pbc)
        and np.array_equal(atoms.numbers, ref_atoms.numbers)
        and np.allclose(atoms.positions, ref_atoms.positions, rtol=1e-10, atol=1e-8)
    )


def sum_average_density(
    exciton, pattern, control_file="cube_snippet.in", output_directory="."
):
    """Validate requested cubes and write retained-weight-normalized averages."""
    if not ASE_AVAILABLE:
        raise ImportError("ASE is required for cube operations.")

    requests = parse_control_for_cubes(control_file)
    hole_weights, electron_weights = _marginal_weights(exciton)
    hole_map = {
        (k + 1, exciton.v_start + v): float(hole_weights[k, v])
        for k in range(exciton.nk) for v in range(exciton.nv)
    }
    electron_map = {
        (k + 1, exciton.c_start + c): float(electron_weights[k, c])
        for k in range(exciton.nk) for c in range(exciton.nc)
    }
    if set(hole_map) & set(electron_map):
        raise ValueError("Hole and electron cube mappings overlap.")
    unknown = requests - set(hole_map) - set(electron_map)
    if unknown:
        raise ValueError(f"Cube requests do not map to the active BSE space: {sorted(unknown)}")

    selected_hole = {key: hole_map[key] for key in requests & set(hole_map)}
    selected_electron = {key: electron_map[key] for key in requests & set(electron_map)}
    if (not selected_hole or not selected_electron or
            any(weight <= 0 for weight in (*selected_hole.values(), *selected_electron.values()))):
        raise ValueError("Cube snippet must select positive hole and electron weights.")

    used_files = {}
    reference = None
    reference_name = None
    hole_sum = None
    electron_sum = None
    for kpoint, band in sorted(requests):
        matches = sorted(set(glob.glob(pattern.format(band, kpoint))))
        if not matches:
            raise FileNotFoundError(
                f"Missing cube for band {band}, k-point {kpoint}: "
                f"{pattern.format(band, kpoint)}"
            )
        if len(matches) != 1:
            raise ValueError(f"Ambiguous cube mapping for band {band}, k-point {kpoint}: {matches}")
        path = Path(matches[0]).resolve()
        if path in used_files:
            raise ValueError(f"Cube file {path} maps to both {used_files[path]} and {(kpoint, band)}.")
        used_files[path] = (kpoint, band)
        cube = read_cube_grid(path)
        if not np.any(cube[0]):
            raise ValueError(f"Cube density is identically zero: {path}.")
        if reference is None:
            reference = cube
            reference_name = path
            hole_sum = np.zeros(cube[0].shape, dtype=float)
            electron_sum = np.zeros(cube[0].shape, dtype=float)
        elif not _same_grid(reference, cube):
            raise ValueError(f"Cube grid/atoms differ between {reference_name} and {path}.")
        key = (kpoint, band)
        if key in selected_hole:
            hole_sum += selected_hole[key] * cube[0]
        else:
            electron_sum += selected_electron[key] * cube[0]

    _, ref_atoms, ref_origin, _ = reference

    def write_average(total, selected, full_weight, label, output_stem):
        retained_weight = float(sum(selected.values()))
        omitted_weight = full_weight - retained_weight
        if (retained_weight <= 0 or retained_weight > full_weight + 1e-10 or
                omitted_weight < -1e-10):
            raise ValueError(f"Invalid retained {label} weight: {retained_weight}.")
        average = total / retained_weight
        output = Path(output_directory) / f"avg_{output_stem}_state_{exciton.id}.cube"
        comment = (
            f"ExciView average {label} density; state={exciton.id}; "
            f"retained_weight={retained_weight:.15g}; "
            f"omitted_weight={omitted_weight:.15g}"
        )
        with output.open("w") as f:
            write_cube(f, ref_atoms, data=average, origin=ref_origin, comment=comment)
        return {
            "output": output,
            "full_weight": full_weight,
            "retained_weight": retained_weight,
            "omitted_weight": omitted_weight,
            "request_count": len(selected),
        }

    report = {
        "source_files": tuple(sorted(used_files)),
        "hole": write_average(
            hole_sum, selected_hole, float(hole_weights.sum()), "hole", "hole"
        ),
        "electron": write_average(
            electron_sum, selected_electron, float(electron_weights.sum()),
            "electron", "elec"
        ),
    }
    print(
        f"Saved {report['hole']['output']} and {report['electron']['output']} "
        f"(retained/omitted hole={report['hole']['retained_weight']:.6g}/"
        f"{report['hole']['omitted_weight']:.6g}, "
        f"electron={report['electron']['retained_weight']:.6g}/"
        f"{report['electron']['omitted_weight']:.6g})"
    )
    return report
