from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from numpy.typing import NDArray
from PyQt6.QtWidgets import QWidget


ComplexArray = NDArray[np.complex128]


class SmithChartWidget(FigureCanvasQTAgg):
    """Minimal PyQt6-compatible Smith chart widget."""

    def __init__(self, parent: QWidget | None = None) -> None:
        figure = Figure(figsize=(5.0, 5.0), tight_layout=True)
        self._axes = figure.add_subplot(111)
        super().__init__(figure)
        if parent is not None:
            self.setParent(parent)

        self._original_line = None
        self._matched_line = None

        self._configure_axes()
        self._draw_background_grid()
        self._draw_center_marker()
        self.draw_idle()

    def clear_traces(self) -> None:
        if self._original_line is not None:
            self._original_line.remove()
            self._original_line = None
        if self._matched_line is not None:
            self._matched_line.remove()
            self._matched_line = None
        legend = self._axes.get_legend()
        if legend is not None:
            legend.remove()
        self.draw_idle()

    def plot_original_trace(self, gamma: Iterable[complex], *, label: str = "Original") -> None:
        points = self._as_complex_array(gamma)
        if self._original_line is not None:
            self._original_line.remove()
        (self._original_line,) = self._axes.plot(
            points.real,
            points.imag,
            color="#1f77b4",
            linewidth=1.8,
            label=label,
        )
        self._update_legend()
        self.draw_idle()

    def plot_matched_trace(self, gamma: Iterable[complex], *, label: str = "Matched") -> None:
        points = self._as_complex_array(gamma)
        if self._matched_line is not None:
            self._matched_line.remove()
        (self._matched_line,) = self._axes.plot(
            points.real,
            points.imag,
            color="#d62728",
            linewidth=1.8,
            label=label,
        )
        self._update_legend()
        self.draw_idle()

    def _configure_axes(self) -> None:
        self._axes.set_aspect("equal", adjustable="box")
        self._axes.set_xlim(-1.05, 1.05)
        self._axes.set_ylim(-1.05, 1.05)
        self._axes.set_xticks([])
        self._axes.set_yticks([])
        for spine in self._axes.spines.values():
            spine.set_visible(False)
        self._axes.set_facecolor("white")

    def _draw_background_grid(self) -> None:
        self._axes.add_patch(
            Circle((0.0, 0.0), radius=1.0, fill=False, linewidth=1.6, color="black")
        )
        self._axes.axhline(0.0, color="#bbbbbb", linewidth=0.9)

        for resistance in (0.0, 0.2, 0.5, 1.0, 2.0, 5.0):
            center_x = resistance / (1.0 + resistance)
            radius = 1.0 / (1.0 + resistance)
            self._axes.add_patch(
                Circle(
                    (center_x, 0.0),
                    radius=radius,
                    fill=False,
                    linewidth=0.7,
                    color="#d0d0d0",
                )
            )

        for reactance in (-5.0, -2.0, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 2.0, 5.0):
            self._draw_reactance_arc(reactance)

    def _draw_reactance_arc(self, reactance: float) -> None:
        theta = np.linspace(0.0, 2.0 * np.pi, 2048, dtype=np.float64)
        center = 1.0 + 1j * (1.0 / reactance)
        radius = 1.0 / abs(reactance)
        gamma = center + radius * np.exp(1j * theta)
        mask = np.abs(gamma) <= 1.0005
        clipped = gamma[mask]
        if clipped.size < 2:
            return
        self._axes.plot(
            clipped.real,
            clipped.imag,
            color="#d0d0d0",
            linewidth=0.7,
        )

    def _draw_center_marker(self) -> None:
        self._axes.plot(
            [0.0],
            [0.0],
            marker="o",
            markersize=5.5,
            color="#2ca02c",
            markeredgecolor="black",
            markeredgewidth=0.8,
            zorder=5,
        )
        self._axes.text(
            0.03,
            0.03,
            r"$\Gamma=0,\ Z=50\Omega$",
            fontsize=9,
            color="#2ca02c",
        )

    def _update_legend(self) -> None:
        handles = []
        labels = []
        if self._original_line is not None:
            handles.append(self._original_line)
            labels.append(self._original_line.get_label())
        if self._matched_line is not None:
            handles.append(self._matched_line)
            labels.append(self._matched_line.get_label())
        if handles:
            self._axes.legend(handles, labels, loc="lower left", fontsize=8, frameon=False)
            return
        legend = self._axes.get_legend()
        if legend is not None:
            legend.remove()

    @staticmethod
    def _as_complex_array(values: Iterable[complex]) -> ComplexArray:
        array = np.asarray(list(values), dtype=np.complex128)
        if array.ndim != 1:
            msg = "Trace data must be a 1D complex sequence."
            raise ValueError(msg)
        return array
