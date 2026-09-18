"""Golden-artifact validation for periodic FHI-aims BSE runs."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from .io.elsi import read_elsi_state_norms
from .run import RunMetadata


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_run(directory, manifest_file):
    """Validate a run directory against one versioned golden manifest."""
    directory = Path(directory).expanduser().resolve()
    manifest = json.loads(Path(manifest_file).read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported validation manifest schema.")

    metadata = RunMetadata.from_directory(directory)
    expected = manifest["metadata"]
    actual = {
        "aims_version": metadata.aims_version,
        "k_grid": list(metadata.k_grid),
        "n_electrons": metadata.n_electrons,
        "n_spin": metadata.n_spin,
        "valence_bands": list(metadata.valence_bands),
        "conduction_bands": list(metadata.conduction_bands),
        "bse_channel": metadata.bse_channel,
        "tda": metadata.tda,
        "cell_volume_bohr3": metadata.cell_volume_bohr3,
        "dimension": metadata.dimension,
    }
    for key, expected_value in expected.items():
        if key not in actual:
            raise ValueError(f"Unsupported manifest metadata field: {key!r}.")
        actual_value = actual[key]
        if isinstance(expected_value, float):
            matches = math.isclose(actual_value, expected_value, rel_tol=0, abs_tol=1e-10)
        else:
            matches = actual_value == expected_value
        if not matches:
            raise ValueError(
                f"Metadata mismatch for {key}: expected {expected_value!r}, got {actual_value!r}."
            )

    for name, expected_file in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError(f"Manifest file name must be a basename: {name!r}.")
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(path)
        size = path.stat().st_size
        if size != expected_file["bytes"]:
            raise ValueError(f"File-size mismatch for {name}: expected {expected_file['bytes']}, got {size}.")
        digest = _sha256(path)
        if digest != expected_file["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}.")

    norms = read_elsi_state_norms(metadata.eigenvector_file)
    expected_norms = manifest["eigenvector_norms"]
    if norms.size != expected_norms["count"]:
        raise ValueError("Eigenvector norm count does not match the manifest.")
    max_norm_error = float(np.max(np.abs(norms - 1.0)))
    if max_norm_error > expected_norms["tolerance"]:
        raise ValueError(
            f"Eigenvector normalization error {max_norm_error:.3e} exceeds "
            f"{expected_norms['tolerance']:.3e}."
        )
    return {
        "name": manifest["name"],
        "dimension": metadata.dimension,
        "max_norm_error": max_norm_error,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory")
    parser.add_argument("manifest")
    args = parser.parse_args(argv)
    try:
        result = validate_run(args.run_directory, args.manifest)
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(
        f"PASS: {result['name']} — {result['dimension']} states, "
        f"max norm error {result['max_norm_error']:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
