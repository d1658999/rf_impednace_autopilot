from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import differential_evolution

from . import network_model

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
Topology = Literal["L", "Pi", "T"]
ComponentKind = Literal["C", "L"]
Placement = Literal[
    "series",
    "shunt",
    "shunt_left",
    "series_center",
    "shunt_right",
    "series_left",
    "shunt_center",
    "series_right",
]

C_BOUNDS_F = (0.1e-12, 1000.0e-12)
L_BOUNDS_H = (0.1e-9, 1000.0e-9)


@dataclass(frozen=True)
class OptimizedComponent:
    placement: Placement
    kind: ComponentKind
    value: float
    unit: Literal["pF", "nH"]


@dataclass(frozen=True)
class OptimizationResult:
    topology: Topology
    target_frequency_hz: float
    selected_frequency_hz: float
    s11_magnitude: float
    vswr: float
    components: tuple[OptimizedComponent, ...]


def optimize_matching_network(
    *,
    frequency_hz: FloatArray,
    load_s11: ComplexArray,
    target_frequency_hz: float,
    topology: Topology,
    z0: float = 50.0,
    maxiter: int = 200,
    popsize: int = 15,
    seed: int | None = None,
) -> OptimizationResult:
    if frequency_hz.ndim != 1 or load_s11.ndim != 1:
        raise ValueError("frequency_hz and load_s11 must be 1-D arrays.")
    if frequency_hz.size == 0 or load_s11.size == 0:
        raise ValueError("frequency_hz and load_s11 must be non-empty.")
    if frequency_hz.size != load_s11.size:
        raise ValueError("frequency_hz and load_s11 must have the same length.")
    if z0 <= 0.0:
        raise ValueError("z0 must be > 0.")
    if not np.all(np.isfinite(frequency_hz)):
        raise ValueError("frequency_hz must contain only finite values.")
    if not np.all(np.isfinite(load_s11.real)) or not np.all(np.isfinite(load_s11.imag)):
        raise ValueError("load_s11 must contain only finite complex values.")
    if not np.isfinite(target_frequency_hz):
        raise ValueError("target_frequency_hz must be finite.")

    idx = int(np.argmin(np.abs(frequency_hz - target_frequency_hz)))
    selected_frequency_hz = float(frequency_hz[idx])
    if selected_frequency_hz <= 0.0:
        raise ValueError("Selected frequency must be > 0 Hz for reactive matching.")
    omega = 2.0 * np.pi * selected_frequency_hz
    load_impedance = _s11_to_impedance(load_s11[idx], z0)
    placements = _topology_placements(topology)

    best_cost = float("inf")
    best_kinds: tuple[ComponentKind, ...] | None = None
    best_values_si: NDArray[np.float64] | None = None

    for kinds in product(("C", "L"), repeat=len(placements)):
        kind_tuple = tuple(kinds)
        bounds = [C_BOUNDS_F if kind == "C" else L_BOUNDS_H for kind in kind_tuple]

        def cost(values: NDArray[np.float64]) -> float:
            abcd = _build_topology(
                topology=topology,
                placements=placements,
                kinds=kind_tuple,
                values_si=values,
                omega=omega,
            )
            gamma = _input_reflection(abcd, load_impedance, z0)
            magnitude = abs(gamma)
            if not np.isfinite(magnitude):
                return 1.0
            return float(min(1.0, magnitude))

        result = differential_evolution(
            cost,
            bounds=bounds,
            seed=seed,
            maxiter=maxiter,
            popsize=popsize,
            polish=True,
        )

        if result.fun < best_cost:
            best_cost = float(result.fun)
            best_kinds = kind_tuple
            best_values_si = np.asarray(result.x, dtype=np.float64)

    if best_kinds is None or best_values_si is None:
        raise RuntimeError("Optimization failed to find a valid solution.")

    s11_magnitude = float(best_cost)
    vswr = _vswr_from_gamma(s11_magnitude)
    components = _to_components(placements, best_kinds, best_values_si)

    return OptimizationResult(
        topology=topology,
        target_frequency_hz=float(target_frequency_hz),
        selected_frequency_hz=selected_frequency_hz,
        s11_magnitude=s11_magnitude,
        vswr=vswr,
        components=components,
    )


def _s11_to_impedance(s11: complex, z0: float) -> complex:
    if not np.isfinite(s11.real) or not np.isfinite(s11.imag):
        raise ValueError("s11 must be finite.")
    denominator = 1.0 - s11
    if abs(denominator) < 1e-15:
        return complex(np.inf, 0.0)
    return z0 * (1.0 + s11) / denominator


def _vswr_from_gamma(gamma_mag: float) -> float:
    if gamma_mag < 0.0:
        raise ValueError("gamma_mag must be >= 0.")
    if not np.isfinite(gamma_mag):
        return float("inf")
    if gamma_mag >= 1.0:
        return float("inf")
    return (1.0 + gamma_mag) / (1.0 - gamma_mag)


def _topology_placements(topology: Topology) -> tuple[Placement, ...]:
    if topology == "L":
        return ("series", "shunt")
    if topology == "Pi":
        return ("shunt_left", "series_center", "shunt_right")
    if topology == "T":
        return ("series_left", "shunt_center", "series_right")
    raise ValueError(f"Unsupported topology: {topology}")


def _build_topology(
    *,
    topology: Topology,
    placements: tuple[Placement, ...],
    kinds: tuple[ComponentKind, ...],
    values_si: NDArray[np.float64],
    omega: float,
) -> network_model.ABCDMatrix:
    elements = tuple(
        _element_matrix(placement, kind, float(value_si), omega)
        for placement, kind, value_si in zip(placements, kinds, values_si, strict=True)
    )
    if topology == "L":
        return network_model.l_topology(elements[0], elements[1], series_first=True)
    if topology == "Pi":
        return network_model.pi_topology(elements[0], elements[1], elements[2])
    return network_model.t_topology(elements[0], elements[1], elements[2])


def _element_matrix(
    placement: Placement,
    kind: ComponentKind,
    value_si: float,
    omega: float,
) -> network_model.ABCDMatrix:
    is_series = placement.startswith("series")
    if kind == "C":
        if is_series:
            return network_model.series_capacitor(value_si, omega)
        return network_model.shunt_capacitor(value_si, omega)
    if is_series:
        return network_model.series_inductor(value_si, omega)
    return network_model.shunt_inductor(value_si, omega)


def _input_reflection(
    abcd: network_model.ABCDMatrix,
    load_impedance: complex,
    z0: float,
) -> complex:
    if not np.isfinite(load_impedance.real) or not np.isfinite(load_impedance.imag):
        return complex(1.0, 0.0)
    a, b = abcd[0]
    c, d = abcd[1]
    denominator = c * load_impedance + d
    if abs(denominator) < 1e-15:
        return complex(1.0, 0.0)
    zin = (a * load_impedance + b) / denominator
    if not np.isfinite(zin.real) or not np.isfinite(zin.imag):
        return complex(1.0, 0.0)
    zin_denominator = zin + z0
    if abs(zin_denominator) < 1e-15:
        return complex(1.0, 0.0)
    return (zin - z0) / zin_denominator


def _to_components(
    placements: tuple[Placement, ...],
    kinds: tuple[ComponentKind, ...],
    values_si: NDArray[np.float64],
) -> tuple[OptimizedComponent, ...]:
    output: list[OptimizedComponent] = []
    for placement, kind, value_si in zip(placements, kinds, values_si, strict=True):
        if kind == "C":
            output.append(
                OptimizedComponent(
                    placement=placement,
                    kind=kind,
                    value=float(value_si * 1e12),
                    unit="pF",
                )
            )
            continue
        output.append(
            OptimizedComponent(
                placement=placement,
                kind=kind,
                value=float(value_si * 1e9),
                unit="nH",
            )
        )
    return tuple(output)
