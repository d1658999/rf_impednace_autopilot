from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import skrf as rf
from numpy.typing import NDArray


ComplexArray = NDArray[np.complex128]
FloatArray = NDArray[np.float64]


class TouchstoneData:
    """Typed wrapper around Touchstone S-parameter data."""

    def __init__(self, path: str | Path) -> None:
        file_path = Path(path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Touchstone file not found: {file_path}")

        filename = file_path.name.lower()
        if re.fullmatch(r".*\.s\d+p", filename) is None and not filename.endswith(".snp"):
            raise ValueError(
                "Unsupported Touchstone file type. Expected .sNp or .snp."
            )

        try:
            network = rf.Network(str(file_path))
        except Exception as exc:  # pragma: no cover - explicit wrap for caller
            raise ValueError(f"Malformed Touchstone file: {file_path}") from exc

        freq = np.asarray(network.f, dtype=np.float64)
        s_matrix = np.asarray(network.s, dtype=np.complex128)
        if freq.ndim != 1 or freq.size == 0:
            raise ValueError("Touchstone frequency axis is missing or empty.")
        if not np.all(np.isfinite(freq)):
            raise ValueError("Touchstone frequency axis contains non-finite values.")
        if s_matrix.ndim != 3 or s_matrix.shape[1] != s_matrix.shape[2]:
            raise ValueError("Invalid S-parameter shape in Touchstone data.")
        if not np.all(np.isfinite(s_matrix.real)) or not np.all(np.isfinite(s_matrix.imag)):
            raise ValueError("Touchstone S-parameters contain non-finite values.")

        port_count = s_matrix.shape[1]
        if port_count not in {1, 2, 3, 4}:
            raise ValueError(f"Unsupported port count: {port_count}. Expected 1-4.")

        self._frequency_hz: FloatArray = freq
        self._s: ComplexArray = s_matrix
        self._port_count = port_count

    @property
    def frequency_hz(self) -> FloatArray:
        return self._frequency_hz

    @property
    def s(self) -> ComplexArray:
        return self._s

    @property
    def s11(self) -> ComplexArray:
        return self.sij(1, 1)

    @property
    def s22(self) -> ComplexArray:
        return self.sij(2, 2)

    def sij(self, i: int, j: int) -> ComplexArray:
        if i < 1 or j < 1:
            raise ValueError("Port indices are 1-based and must be >= 1.")
        if i > self._port_count or j > self._port_count:
            raise ValueError(
                f"Port index out of range for {self._port_count}-port network: ({i}, {j})"
            )
        return self._s[:, i - 1, j - 1]

