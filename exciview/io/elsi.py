"""Memory-efficient reader for sparse ELSI binary eigenvector files."""

import os
import struct

import numpy as np
import scipy.sparse as sp


def read_elsi_state(filename, state_index):
    """Read one zero-based state column from an ELSI CSC file."""
    with open(filename, "rb") as f:
        header_bytes = f.read(128)
        if len(header_bytes) != 128:
            raise ValueError("Invalid ELSI file: truncated 128-byte header.")

        for endian in ("<", ">"):
            header = struct.unpack(f"{endian}16q", header_bytes)
            if header[0] == 170915 and header[2] in (0, 1):
                break
        else:
            raise ValueError("Invalid or unsupported ELSI header.")

        is_complex = bool(header[2])
        n_basis = header[3]
        nnz_total = header[5]
        if n_basis <= 0 or nnz_total < 0:
            raise ValueError("Invalid ELSI dimensions.")
        if state_index < 0 or state_index >= n_basis:
            raise ValueError(f"State index {state_index} out of bounds [0, {n_basis}).")

        value_size = 16 if is_complex else 8
        offset_row_idx = 128 + n_basis * 8
        offset_values = offset_row_idx + nnz_total * 4
        expected_size = offset_values + nnz_total * value_size
        if os.fstat(f.fileno()).st_size != expected_size:
            raise ValueError("Invalid ELSI file size.")

        f.seek(128)
        col_ptr = np.frombuffer(f.read(n_basis * 8), dtype=f"{endian}i8")
        if (col_ptr.size != n_basis or col_ptr[0] != 1 or
                np.any(col_ptr < 1) or np.any(col_ptr > nnz_total + 1) or
                np.any(col_ptr[1:] < col_ptr[:-1])):
            raise ValueError("Invalid ELSI column pointers.")

        ptr_start = int(col_ptr[state_index])
        ptr_end = int(col_ptr[state_index + 1]) if state_index + 1 < n_basis else nnz_total + 1
        n_elements = ptr_end - ptr_start
        if n_elements == 0:
            return sp.csc_matrix((n_basis, 1), dtype=complex if is_complex else float)

        data_offset = ptr_start - 1
        f.seek(offset_row_idx + data_offset * 4)
        row_indices = np.frombuffer(
            f.read(n_elements * 4), dtype=f"{endian}i4"
        ).astype(np.int64) - 1
        if (row_indices.size != n_elements or np.any(row_indices < 0) or
                np.any(row_indices >= n_basis) or
                np.unique(row_indices).size != n_elements):
            raise ValueError("Invalid or duplicate ELSI row indices.")

        f.seek(offset_values + data_offset * value_size)
        raw = np.frombuffer(
            f.read(n_elements * value_size), dtype=f"{endian}f8"
        )
        values = raw.copy() if not is_complex else raw[0::2] + 1j * raw[1::2]
        if raw.size != n_elements * (2 if is_complex else 1) or not np.all(np.isfinite(values)):
            raise ValueError("Invalid ELSI values.")

    return sp.csc_matrix(
        (values, row_indices, np.array([0, n_elements])), shape=(n_basis, 1)
    )
