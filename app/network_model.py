from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, TypeAlias

import numpy as np


ABCDMatrix: TypeAlias = tuple[tuple[complex, complex], tuple[complex, complex]]


@dataclass(frozen=True)
class SParameters:
    s11: complex
    s21: complex
    s12: complex
    s22: complex


def matrix(a: complex, b: complex, c: complex, d: complex) -> ABCDMatrix:
    return ((a, b), (c, d))


def identity() -> ABCDMatrix:
    return matrix(1.0 + 0.0j, 0.0j, 0.0j, 1.0 + 0.0j)


def multiply(left: ABCDMatrix, right: ABCDMatrix) -> ABCDMatrix:
    a1, b1 = left[0]
    c1, d1 = left[1]
    a2, b2 = right[0]
    c2, d2 = right[1]
    return matrix(
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
    )


def cascade(networks: Iterable[ABCDMatrix]) -> ABCDMatrix:
    result = identity()
    for network in networks:
        result = multiply(result, network)
    return result


def compose(*networks: ABCDMatrix) -> ABCDMatrix:
    return cascade(networks)


def series_impedance(z: complex) -> ABCDMatrix:
    return matrix(1.0 + 0.0j, z, 0.0j, 1.0 + 0.0j)


def shunt_admittance(y: complex) -> ABCDMatrix:
    return matrix(1.0 + 0.0j, 0.0j, y, 1.0 + 0.0j)


def series_inductor(inductance_h: float, omega_rad_s: float) -> ABCDMatrix:
    if not np.isfinite(inductance_h) or inductance_h <= 0.0:
        msg = "inductance_h must be finite and > 0"
        raise ValueError(msg)
    if not np.isfinite(omega_rad_s):
        msg = "omega_rad_s must be finite"
        raise ValueError(msg)
    z = 1j * omega_rad_s * inductance_h
    return series_impedance(z)


def series_capacitor(capacitance_f: float, omega_rad_s: float) -> ABCDMatrix:
    if not np.isfinite(capacitance_f) or capacitance_f <= 0.0:
        msg = "capacitance_f must be finite and > 0"
        raise ValueError(msg)
    if not np.isfinite(omega_rad_s) or omega_rad_s == 0.0:
        msg = "omega_rad_s must be finite and non-zero"
        raise ValueError(msg)
    z = 1.0 / (1j * omega_rad_s * capacitance_f)
    return series_impedance(z)


def shunt_inductor(inductance_h: float, omega_rad_s: float) -> ABCDMatrix:
    if not np.isfinite(inductance_h) or inductance_h <= 0.0:
        msg = "inductance_h must be finite and > 0"
        raise ValueError(msg)
    if not np.isfinite(omega_rad_s) or omega_rad_s == 0.0:
        msg = "omega_rad_s must be finite and non-zero"
        raise ValueError(msg)
    y = 1.0 / (1j * omega_rad_s * inductance_h)
    return shunt_admittance(y)


def shunt_capacitor(capacitance_f: float, omega_rad_s: float) -> ABCDMatrix:
    if not np.isfinite(capacitance_f) or capacitance_f <= 0.0:
        msg = "capacitance_f must be finite and > 0"
        raise ValueError(msg)
    if not np.isfinite(omega_rad_s):
        msg = "omega_rad_s must be finite"
        raise ValueError(msg)
    y = 1j * omega_rad_s * capacitance_f
    return shunt_admittance(y)


def l_topology(
    series_element: ABCDMatrix,
    shunt_element: ABCDMatrix,
    *,
    series_first: bool = True,
) -> ABCDMatrix:
    if series_first:
        return compose(series_element, shunt_element)
    return compose(shunt_element, series_element)


def pi_topology(
    shunt_left: ABCDMatrix,
    series_center: ABCDMatrix,
    shunt_right: ABCDMatrix,
) -> ABCDMatrix:
    return compose(shunt_left, series_center, shunt_right)


def t_topology(
    series_left: ABCDMatrix,
    shunt_center: ABCDMatrix,
    series_right: ABCDMatrix,
) -> ABCDMatrix:
    return compose(series_left, shunt_center, series_right)


def abcd_to_s(abcd: ABCDMatrix, z0: float) -> SParameters:
    if z0 <= 0.0:
        msg = "z0 must be > 0"
        raise ValueError(msg)

    a, b = abcd[0]
    c, d = abcd[1]
    z0c = complex(z0, 0.0)
    denominator = a + (b / z0c) + (c * z0c) + d
    if not np.isfinite(denominator.real) or not np.isfinite(denominator.imag):
        msg = "ABCD to S conversion produced non-finite denominator"
        raise ValueError(msg)
    if abs(denominator) < 1e-15:
        msg = "ABCD to S conversion is singular for the given z0"
        raise ValueError(msg)

    return SParameters(
        s11=(a + (b / z0c) - (c * z0c) - d) / denominator,
        s21=2.0 / denominator,
        s12=(2.0 * (a * d - b * c)) / denominator,
        s22=(-a + (b / z0c) - (c * z0c) + d) / denominator,
    )
