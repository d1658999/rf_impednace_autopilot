from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
SweepType = Literal["linear", "log"]
PortPair = tuple[int, int]


@dataclass(frozen=True)
class SimulationSettings:
    sweep_type: SweepType
    start_hz: float
    stop_hz: float
    points: int


@dataclass(frozen=True)
class SimulationResult:
    frequency_hz: FloatArray
    sii_by_port: dict[int, ComplexArray]
    sij_selected: dict[PortPair, ComplexArray] = field(default_factory=dict)


def validate_simulation_settings(
    settings: SimulationSettings,
    loaded_frequency_hz: FloatArray,
) -> None:
    if loaded_frequency_hz.ndim != 1 or loaded_frequency_hz.size == 0:
        raise ValueError("loaded_frequency_hz must be a non-empty 1-D array.")
    if not np.all(np.isfinite(loaded_frequency_hz)):
        raise ValueError("loaded_frequency_hz must contain only finite values.")
    if not np.all(np.diff(loaded_frequency_hz) > 0.0):
        raise ValueError("loaded_frequency_hz must be strictly increasing.")

    if not np.isfinite(settings.start_hz) or not np.isfinite(settings.stop_hz):
        raise ValueError("start_hz and stop_hz must be finite.")
    if settings.start_hz <= 0.0 or settings.stop_hz <= 0.0:
        raise ValueError("start_hz and stop_hz must be > 0.")
    if settings.points < 2:
        raise ValueError("points must be >= 2.")
    if settings.start_hz > settings.stop_hz:
        raise ValueError("start_hz must be <= stop_hz.")
    if settings.sweep_type == "log" and settings.start_hz <= 0.0:
        raise ValueError("Log sweep requires start_hz > 0.")

    minimum = float(loaded_frequency_hz[0])
    maximum = float(loaded_frequency_hz[-1])
    if settings.start_hz < minimum or settings.stop_hz > maximum:
        raise ValueError(
            f"Sweep range [{settings.start_hz:.6e}, {settings.stop_hz:.6e}] Hz is outside "
            f"loaded range [{minimum:.6e}, {maximum:.6e}] Hz."
        )


def build_sweep_frequency_vector(settings: SimulationSettings) -> FloatArray:
    if settings.sweep_type == "linear":
        return np.asarray(
            np.linspace(settings.start_hz, settings.stop_hz, settings.points),
            dtype=np.float64,
        )
    if settings.sweep_type == "log":
        return np.asarray(
            np.logspace(
                np.log10(settings.start_hz),
                np.log10(settings.stop_hz),
                settings.points,
            ),
            dtype=np.float64,
        )
    raise ValueError(f"Unsupported sweep_type: {settings.sweep_type}")


def interpolate_complex_sparameters(
    source_frequency_hz: FloatArray,
    source_sparameters: ComplexArray,
    sweep_frequency_hz: FloatArray,
) -> ComplexArray:
    if source_frequency_hz.ndim != 1 or sweep_frequency_hz.ndim != 1:
        raise ValueError("source_frequency_hz and sweep_frequency_hz must be 1-D arrays.")
    if source_frequency_hz.size == 0 or sweep_frequency_hz.size == 0:
        raise ValueError("Frequency arrays must be non-empty.")
    if source_sparameters.ndim != 3:
        raise ValueError("source_sparameters must be a 3-D array [freq, port, port].")
    if source_sparameters.shape[0] != source_frequency_hz.size:
        raise ValueError("source_sparameters frequency axis does not match source_frequency_hz.")
    if source_sparameters.shape[1] != source_sparameters.shape[2]:
        raise ValueError("source_sparameters must have square port dimensions.")
    if not np.all(np.isfinite(source_frequency_hz)) or not np.all(np.isfinite(sweep_frequency_hz)):
        raise ValueError("Frequency arrays must contain only finite values.")
    if not np.all(np.diff(source_frequency_hz) > 0.0):
        raise ValueError("source_frequency_hz must be strictly increasing.")
    if not np.all(np.isfinite(source_sparameters.real)) or not np.all(
        np.isfinite(source_sparameters.imag)
    ):
        raise ValueError("source_sparameters must contain only finite complex values.")

    source_min = float(source_frequency_hz[0])
    source_max = float(source_frequency_hz[-1])
    target_min = float(np.min(sweep_frequency_hz))
    target_max = float(np.max(sweep_frequency_hz))
    if target_min < source_min or target_max > source_max:
        raise ValueError("sweep_frequency_hz must stay within source_frequency_hz range.")

    port_count = source_sparameters.shape[1]
    interpolated = np.empty((sweep_frequency_hz.size, port_count, port_count), dtype=np.complex128)
    for row in range(port_count):
        for col in range(port_count):
            trace = source_sparameters[:, row, col]
            real_interp = np.interp(sweep_frequency_hz, source_frequency_hz, trace.real)
            imag_interp = np.interp(sweep_frequency_hz, source_frequency_hz, trace.imag)
            interpolated[:, row, col] = real_interp + 1j * imag_interp
    return interpolated


def extract_traces_for_plotting(
    frequency_hz: FloatArray,
    sparameters: ComplexArray,
    selected_pairs: Iterable[PortPair] = (),
) -> SimulationResult:
    if frequency_hz.ndim != 1:
        raise ValueError("frequency_hz must be 1-D.")
    if sparameters.ndim != 3:
        raise ValueError("sparameters must be a 3-D array [freq, port, port].")
    if sparameters.shape[0] != frequency_hz.size:
        raise ValueError("sparameters frequency axis length must match frequency_hz.")
    if sparameters.shape[1] != sparameters.shape[2]:
        raise ValueError("sparameters must have square port dimensions.")

    port_count = sparameters.shape[1]
    sii_by_port: dict[int, ComplexArray] = {}
    for port in range(port_count):
        sii_by_port[port + 1] = np.asarray(sparameters[:, port, port], dtype=np.complex128)

    sij_selected: dict[PortPair, ComplexArray] = {}
    for i, j in selected_pairs:
        if i < 1 or j < 1 or i > port_count or j > port_count:
            raise ValueError(f"Selected pair ({i}, {j}) out of range for {port_count}-port data.")
        sij_selected[(i, j)] = np.asarray(sparameters[:, i - 1, j - 1], dtype=np.complex128)

    return SimulationResult(
        frequency_hz=np.asarray(frequency_hz, dtype=np.float64),
        sii_by_port=sii_by_port,
        sij_selected=sij_selected,
    )

