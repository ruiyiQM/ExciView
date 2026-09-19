"""Validated data structures for periodic BSE exciton states."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .io.elsi import read_elsi_state


@dataclass(frozen=True)
class KPoint:
    """One zero-based full-grid k-point and its FHI-aims integration weight."""

    index: int
    fractional_coordinates: Tuple[float, float, float]
    weight: float

    def __post_init__(self):
        if (
            isinstance(self.index, bool)
            or not isinstance(self.index, (int, np.integer))
            or self.index < 0
            or len(self.fractional_coordinates) != 3
            or not np.all(np.isfinite(self.fractional_coordinates))
            or not np.isfinite(self.weight)
            or self.weight <= 0
        ):
            raise ValueError("Invalid k-point metadata.")

    @property
    def aims_index(self):
        """Return the corresponding one-based FHI-aims k-point index."""
        return self.index + 1


class ExcitonState:
    """One zero-based BSE state reshaped in C order as ``(k, valence, conduction)``."""

    def __init__(self, state_idx, nk, nv, nc, nk_grid=(1, 1, 1), k_points=None):
        integer_types = (int, np.integer)
        if any(
            isinstance(value, bool) or not isinstance(value, integer_types) or value <= 0
            for value in (nk, nv, nc)
        ):
            raise ValueError("Exciton dimensions must be positive integers.")
        if (
            len(nk_grid) != 3
            or any(
                isinstance(value, bool)
                or not isinstance(value, integer_types)
                or value <= 0
                for value in nk_grid
            )
            or np.prod(nk_grid) != nk
        ):
            raise ValueError("k-grid dimensions do not match the k-point count.")
        if (
            isinstance(state_idx, bool)
            or not isinstance(state_idx, integer_types)
            or state_idx < 0
        ):
            raise ValueError("State index must be zero-based and nonnegative.")
        if k_points is not None:
            if (
                len(k_points) != nk
                or any(not isinstance(point, KPoint) for point in k_points)
                or any(point.index != index for index, point in enumerate(k_points))
                or not np.isclose(sum(point.weight for point in k_points), 1.0,
                                  rtol=1e-10, atol=1e-12)
            ):
                raise ValueError("k-point metadata does not match the k-point count.")

        self.id = int(state_idx)
        self.nk = int(nk)
        self.nv = int(nv)
        self.nc = int(nc)
        self.nk_grid = tuple(int(value) for value in nk_grid)
        self.k_points = tuple(k_points) if k_points is not None else None
        self.run_metadata = None
        self.coefficients = None
        self.weights = None
        self.v_start = 0
        self.c_start = 0

    @classmethod
    def from_run(cls, metadata, state_idx):
        """Load one state using only validated :class:`RunMetadata`."""
        state = cls(
            state_idx,
            metadata.nk,
            metadata.nv,
            metadata.nc,
            metadata.k_grid,
            metadata.kpoint_records,
        )
        state.v_start = metadata.valence_bands[0]
        state.c_start = metadata.conduction_bands[0]
        state.run_metadata = metadata
        state.load_from_aims(metadata.eigenvector_file)
        return state

    def load_from_aims(self, filename):
        """Load one ELSI CSC column and validate its dimensions and unit norm."""
        dense_vec = read_elsi_state(filename, self.id).toarray().ravel()
        expected = self.nk * self.nv * self.nc
        if dense_vec.size != expected:
            raise ValueError(f"Dimension mismatch: expected {expected}, got {dense_vec.size}.")

        coefficients = dense_vec.reshape((self.nk, self.nv, self.nc))
        weights = np.abs(coefficients) ** 2
        norm = weights.sum()
        if not np.isfinite(norm) or not np.isclose(norm, 1.0, rtol=1e-8, atol=1e-10):
            raise ValueError(f"Invalid exciton normalization: {norm:.16g} (expected 1).")
        self.coefficients = coefficients
        self.weights = weights
        return self

    def get_hole_weights(self):
        """Return weights summed over conduction bands: ``W(k, v)``."""
        return np.sum(self.weights, axis=2)

    def get_electron_weights(self):
        """Return weights summed over valence bands: ``W(k, c)``."""
        return np.sum(self.weights, axis=1)

    def get_k_coords(self, k_linear_idx):
        """Return fractional coordinates for one zero-based k-point index."""
        if not 0 <= k_linear_idx < self.nk:
            raise ValueError(f"k-point index {k_linear_idx} is outside [0, {self.nk}).")
        if self.k_points is not None:
            return self.k_points[k_linear_idx].fractional_coordinates
        nkx, nky, nkz = self.nk_grid
        iz = k_linear_idx % nkz
        iy = (k_linear_idx // nkz) % nky
        ix = k_linear_idx // (nkz * nky)
        return (ix / nkx, iy / nky, iz / nkz)


# Backward-compatible name retained for existing callers.
Exciton = ExcitonState
